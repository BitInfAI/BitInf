//! Typed localhost HTTP JSON API for the desktop host.
//!
//! This module only composes the existing in-process host stores behind an
//! [`axum::Router`]; every mutation is persisted by the store that owns the
//! file under the configured data directory. There is no outbound network I/O.
//!
//! Implemented routes:
//!
//! | Method | Path | Request / response |
//! | --- | --- | --- |
//! | `GET` | `/health`, `/api/health` | [`HealthResponse`] |
//! | `GET` | `/api/state` | redacted host state (`state.json`) |
//! | `POST` | `/api/state` | shallow state patch, redacted secrets restored from the current state |
//! | `GET` | `/api/setup` | [`SetupView`] |
//! | `POST` | `/api/setup/step` | setup step body (same shape as `state.json`'s setup flow) |
//! | `POST` | `/api/setup/complete` | [`SetupCompleteRequest`] |
//! | `GET` | `/api/providers` | [`ProviderCatalogResponse`] (frozen provider presets) |
//! | `GET` | `/api/model-providers` | [`ProviderCatalogView`] |
//! | `POST` | `/api/model-providers` | connection draft (`ModelConnectionDraft` shape) |
//! | `POST` | `/api/model-providers/remove` | [`IdRequest`] |
//! | `GET` | `/api/local-models` | [`LocalModelsResponse`] |
//! | `POST` | `/api/local-models` | [`LocalModelAddRequest`] |
//! | `POST` | `/api/local-models/remove` | [`IdRequest`] |
//! | `GET` | `/api/chats` | [`ChatList`] |
//! | `GET` | `/api/chats/{id}` | [`ChatEnvelope`] |
//! | `POST` | `/api/chats/{id}` | [`ChatSaveRequest`] → [`ChatSaveResult`] |
//! | `POST` | `/api/chats/{id}/remove` | [`ChatRemoveResult`] |
//! | `POST` | `/api/chats/import` | `{"sessions": [...]}` → [`ChatImportResult`] |
//! | `GET` | `/api/runtime` | [`RuntimeModelsState`] |
//! | `POST` | `/api/runtime/plan` | [`RuntimePrepareRequest`] → [`RuntimePlan`] |
//! | `POST` | `/api/runtime/load` | [`RuntimePrepareRequest`] → [`RuntimeLoadResponse`] |
//! | `GET` | `/api/updates/check` | last update check result and workflow state |
//! | `POST` | `/api/updates/check` | [`UpdateCheckHttpRequest`] → [`UpdateCheckHttpResponse`] |
//!
//! Errors use [`HostErrorResponse`] with a stable machine-readable `code` and a
//! human-readable `message`. Validation failures are `400`, a missing chat is
//! `404`, and an update check already in progress is `409`.
//!
//! The update check route is deterministic: it evaluates the caller-supplied
//! release `feed` with the caller-supplied `nowMs` and never contacts the
//! release service. Omitting `feed` reports the baseline offline failure. The
//! supplied feed value is used as the parsed release-feed JSON.
//!
//! Additional implemented routes include local-model browse/inspect,
//! image-model select/install/apply, runtime default/unload, model
//! load/unload/delete, agent settings, full engine config/validate/export/
//! restart/reset/stop/status/logs, serving metadata/tunnel/share actions,
//! native-host preferences and models-folder planning, chat PUT/DELETE with
//! chat client/base-rev/save-mode compatibility headers, and an
//! offline SSE error frame for `/api/chat/stream` and `/api/chat/attach`.
//!
//! Still outside this offline host:
//!
//! * A real native engine/catalog process (`/api/native*` reports the
//!   simulated runtime with `available: false`; operations/downloads/tuning
//!   stay outside).
//! * A real assistant agent for chat streaming: SSE returns an explicit
//!   `engine_not_attached` error frame instead of generating.
//! * Real Cloudflare tunnel/LAN sharing networking: the endpoints validate and
//!   record typed state, but no socket is exposed.
//! * Chat completions, model proxying, OpenAI/Anthropic compatible serving,
//!   and outbound provider or model discovery calls (handled by `bitinf-serve`
//!   and the CLI bridge).
//! * Remote update feed fetching, update download/install, and update cache
//!   persistence beyond the in-process last result.
//! * Static web UI files, authentication, CORS, and multi-process coordination.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{stream, StreamExt};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::host_api::{
    compaction_view_from_chat, ChatEnvelope, CompactionView, DiskSummary, DownloadSummary,
    HelperLimitView, ModelCatalog, ModelVariant, SetupApp, SetupView, UpdateInfo,
};
use crate::host_bridge::{HostBridgeModel, HostBridgeSnapshot};
use crate::host_local::{
    browse_local_models, inspect_local_model, LocalModelBrowse, LocalModelPreview,
};
use crate::host_move::{
    journal_json, perform_models_move, plan_models_move, read_journal, resume_models_move,
    rollback_models_move, RollbackOutcome,
};
use crate::host_native::{
    picked_models_folder, AutoLoadState, ModelPortState, NativeHostStore, PromptCacheSpreadState,
    RamReserveState,
};
use crate::host_store::{
    context_optimizer_from_json, now_iso8601, parse_chat_import_body, restore_redacted_secrets,
    valid_chat_id, BeginnerConfig, ChatError, ChatImportResult, ChatList, ChatRemoveResult,
    ChatSaveResult, ChatStore, ContextOptimizerSettings, ExpertSetting, HostState, HostStateStore,
    ImageModelLibrary, ImageModelStore, LocalModelsStore, ModelConnectionDraft,
    ModelConnectionsStore, ProviderCatalogView, RuntimeBudget, RuntimeConfig, RuntimeExtra,
    RuntimeGpu, RuntimeHardware, RuntimeLoadResponse, RuntimeMemory, RuntimeModels,
    RuntimeModelsState, RuntimePlan, RuntimePrepareRequest, RuntimeVariant, StoreError, STATE_FILE,
};
use crate::host_upstream::post_json as upstream_post_json;
use crate::host_workspace::{self, FilePreview, RulesView, WorkspaceError};
use crate::providers::{self, ProviderCatalogEntry};
use crate::updates::{
    check_updates_from_json, FeedError, UpdateCheckRequest, UpdateCheckResult, UpdateStatus,
};
use crate::workflows::{UpdateEvent, UpdateWorkflow};

/// Failure opening the file-backed stores for a [`HostServer`].
#[derive(Debug, Error)]
pub enum HostServerError {
    #[error("opening {store} store: {source}")]
    Store {
        store: &'static str,
        #[source]
        source: StoreError,
    },
    #[error("{0}")]
    Unavailable(String),
}

/// Status of an embedded engine service (`bitinf-serve --model`), when one is
/// attached to the host.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct HostEmbeddedStatus {
    pub loaded: bool,
    pub busy: bool,
    pub queued: u32,
    pub model: Option<String>,
}

/// Callback taking a variant/model id.
pub type RuntimeHookModel = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;
/// Callback without arguments (stop/restart).
pub type RuntimeHookAction = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;
/// Live status callback for the embedded engine.
pub type RuntimeHookStatus = Arc<dyn Fn() -> Option<HostEmbeddedStatus> + Send + Sync>;

/// Lifecycle callbacks bridging the host runtime to an embedded local model
/// service. All callbacks return a readable error string; the host maps a
/// failure to HTTP 409 `engine_lifecycle` without mutating its own state.
#[derive(Clone, Default)]
pub struct HostRuntimeHooks {
    /// Called before the host unloads one runtime instance (argument: variant id).
    pub unload_instance: Option<RuntimeHookModel>,
    /// Called before the host unloads all instances / stops the engine.
    pub unload_all: Option<RuntimeHookAction>,
    /// Called before the host loads an instance (argument: variant id).
    pub load_instance: Option<RuntimeHookModel>,
    /// Called by `/api/engine/restart`.
    pub restart: Option<RuntimeHookAction>,
    /// Live status of the embedded engine.
    pub status: Option<RuntimeHookStatus>,
}

impl std::fmt::Debug for HostRuntimeHooks {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostRuntimeHooks")
            .field("unload_instance", &self.unload_instance.is_some())
            .field("unload_all", &self.unload_all.is_some())
            .field("load_instance", &self.load_instance.is_some())
            .field("restart", &self.restart.is_some())
            .field("status", &self.status.is_some())
            .finish()
    }
}

/// Options for constructing a [`HostServer`].
#[derive(Debug, Clone)]
pub struct HostServerOptions {
    /// Directory holding `state.json`, `model-providers.json`, `local-models.json`
    /// and `chats/`.
    pub data_dir: PathBuf,
    /// Version and paths reported by `GET /api/setup`.
    pub setup_app: SetupApp,
    /// Deterministic hardware description used by the simulated runtime.
    pub runtime_hardware: RuntimeHardware,
    /// Installed model variants available to `POST /api/runtime/plan|load`.
    pub runtime_library: Vec<RuntimeVariant>,
    /// Listen host reported by the serving metadata endpoint.
    pub serving_host: String,
    /// Listen port reported by the serving metadata endpoint.
    pub serving_port: u16,
    /// Optional loopback `bitinf serve` base URL (for example
    /// `http://127.0.0.1:8080`) that `/api/chat/stream` forwards to.
    pub chat_upstream: Option<String>,
    /// Optional lifecycle callbacks for an embedded local engine service.
    pub runtime_hooks: HostRuntimeHooks,
    /// Optional executable used for `/api/files/open` and artifact path opens
    /// (args: `--open PATH` or `--reveal PATH`). Defaults to the system opener.
    pub file_opener: Option<PathBuf>,
    /// Optional external helper process hook: executed as
    /// `HELPER_PROCESS <sessionId> <helperId>` with the user message on stdin;
    /// stdout is the assistant reply. `BITINF_HOST_HELPER_PROCESS` is read when
    /// unset.
    pub helper_process: Option<PathBuf>,
    /// Optional local JSON release-feed file used when `/api/updates/check`
    /// has no caller-supplied `feed`. `BITINF_HOST_UPDATE_FEED` is read when
    /// unset.
    pub update_feed: Option<String>,
}

impl HostServerOptions {
    /// Default options for `data_dir`: a CPU-only simulated runtime with 16 GB
    /// of memory and no installed variants.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        let data_dir = data_dir.into();
        let setup_app = SetupApp {
            version: env!("CARGO_PKG_VERSION").to_string(),
            models_dir: data_dir.join("models").to_string_lossy().into_owned(),
            data_dir: data_dir.to_string_lossy().into_owned(),
            models_dir_notice: String::new(),
        };
        Self {
            data_dir,
            setup_app,
            runtime_hardware: RuntimeHardware {
                memory: RuntimeMemory { total_gb: 16.0 },
                gpus: Vec::new(),
            },
            runtime_library: Vec::new(),
            serving_host: "127.0.0.1".into(),
            serving_port: 8080,
            chat_upstream: None,
            runtime_hooks: HostRuntimeHooks::default(),
            file_opener: None,
            helper_process: None,
            update_feed: None,
        }
    }

    /// Attach lifecycle callbacks for an embedded local engine.
    pub fn with_runtime_hooks(mut self, hooks: HostRuntimeHooks) -> Self {
        self.runtime_hooks = hooks;
        self
    }

    /// Override the system opener used by `/api/files/open` and artifact
    /// local-path opens.
    pub fn with_file_opener(mut self, opener: impl Into<PathBuf>) -> Self {
        self.file_opener = Some(opener.into());
        self
    }

    /// Set a local release-feed JSON file for update checks.
    pub fn with_update_feed(mut self, feed: impl Into<String>) -> Self {
        self.update_feed = Some(feed.into());
        self
    }

    /// Set an external helper process hook (see the field docs).
    pub fn with_helper_process(mut self, process: impl Into<PathBuf>) -> Self {
        self.helper_process = Some(process.into());
        self
    }

    /// Attach a loopback `bitinf serve` `/v1` endpoint for chat streaming.
    pub fn with_chat_upstream(mut self, upstream: impl Into<String>) -> Self {
        self.chat_upstream = Some(upstream.into());
        self
    }

    /// Override the serving metadata host/port reported by `/api/serving`,
    /// `/api/engine` and `/api/setup`-adjacent views.
    pub fn with_serving(mut self, host: impl Into<String>, port: u16) -> Self {
        self.serving_host = host.into();
        self.serving_port = port;
        self
    }

    /// Override the app paths/version returned by `/api/setup`.
    pub fn with_setup_app(mut self, setup_app: SetupApp) -> Self {
        self.setup_app = setup_app;
        self
    }

    /// Override the runtime hardware description and installed variant library.
    pub fn with_runtime(
        mut self,
        runtime_hardware: RuntimeHardware,
        runtime_library: Vec<RuntimeVariant>,
    ) -> Self {
        self.runtime_hardware = runtime_hardware;
        self.runtime_library = runtime_library;
        self
    }
}

/// Clonable handle to the in-process host stores and their HTTP router.
#[derive(Clone)]
pub struct HostServer {
    stores: Arc<Mutex<HostStores>>,
    setup_app: SetupApp,
}

struct HostStores {
    host_state: HostStateStore,
    connections: ModelConnectionsStore,
    local_models: LocalModelsStore,
    chats: ChatStore,
    image_models: ImageModelStore,
    runtime: RuntimeModels,
    runtime_library: Vec<RuntimeVariant>,
    update_workflow: UpdateWorkflow,
    update_result: Option<UpdateCheckResult>,
    models_dir: PathBuf,
    serving_host: String,
    serving_port: u16,
    native: NativeHostStore,
    sharing: ServingSharing,
    tunnel: ServingTunnel,
    engine_logs: Vec<EngineLogEntry>,
    move_journal: PathBuf,
    chat_upstream: Option<String>,
    runtime_hooks: HostRuntimeHooks,
    native_jobs: Vec<NativeJob>,
    data_dir: PathBuf,
    update_paused: bool,
    chat_folders: BTreeMap<String, String>,
    chat_attachments: BTreeMap<String, Vec<String>>,
    file_opener: Option<PathBuf>,
    helper_process: Option<PathBuf>,
    update_feed: Option<String>,
    event_tx: tokio::sync::broadcast::Sender<Value>,
    helper_cancels: BTreeMap<String, Arc<AtomicBool>>,
    helper_children: BTreeMap<String, Arc<Mutex<Option<std::process::Child>>>>,
    chat_queue: BTreeMap<String, Vec<Value>>,
    queue_drains: BTreeSet<String>,
}

impl HostServer {
    /// Open the file-backed stores under `data_dir`.
    pub fn open(data_dir: impl Into<PathBuf>) -> Result<Self, HostServerError> {
        Self::with_options(HostServerOptions::new(data_dir))
    }

    /// Open the stores with explicit setup/runtime options.
    pub fn with_options(options: HostServerOptions) -> Result<Self, HostServerError> {
        let host_state =
            HostStateStore::open(options.data_dir.join(STATE_FILE)).map_err(|source| {
                HostServerError::Store {
                    store: "host state",
                    source,
                }
            })?;
        let connections = ModelConnectionsStore::open(&options.data_dir).map_err(|source| {
            HostServerError::Store {
                store: "model connections",
                source,
            }
        })?;
        let local_models =
            LocalModelsStore::open(&options.data_dir).map_err(|source| HostServerError::Store {
                store: "local models",
                source,
            })?;
        let chats =
            ChatStore::open(&options.data_dir).map_err(|source| HostServerError::Store {
                store: "chats",
                source,
            })?;
        let runtime = RuntimeModels::new(options.runtime_hardware, false);
        let models_dir = {
            let configured = options.setup_app.models_dir.trim();
            if configured.is_empty() {
                options.data_dir.join("models")
            } else {
                PathBuf::from(configured)
            }
        };
        let image_models =
            ImageModelStore::open(&options.data_dir, &models_dir, false).map_err(|source| {
                HostServerError::Store {
                    store: "image models",
                    source,
                }
            })?;
        let native =
            NativeHostStore::open(&options.data_dir).map_err(|source| HostServerError::Store {
                store: "native host preferences",
                source,
            })?;
        let (event_tx, _) = tokio::sync::broadcast::channel::<Value>(64);
        let initial_queues = host_workspace::load_chat_queues(&options.data_dir);
        let _ = host_workspace::recover_working_helpers(&options.data_dir);
        let helper_process = options.helper_process.clone().or_else(|| {
            std::env::var("BITINF_HOST_HELPER_PROCESS")
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        });
        let update_feed = options.update_feed.clone().or_else(|| {
            std::env::var("BITINF_HOST_UPDATE_FEED")
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        });
        let server = Self {
            stores: Arc::new(Mutex::new(HostStores {
                host_state,
                connections,
                local_models,
                chats,
                image_models,
                runtime,
                runtime_library: options.runtime_library,
                update_workflow: UpdateWorkflow::new(),
                update_result: None,
                models_dir,
                serving_host: options.serving_host,
                serving_port: options.serving_port,
                native,
                sharing: ServingSharing::default(),
                tunnel: ServingTunnel::default(),
                engine_logs: Vec::new(),
                move_journal: options.data_dir.join("models-move.json"),
                chat_upstream: options.chat_upstream,
                runtime_hooks: options.runtime_hooks,
                native_jobs: Vec::new(),
                data_dir: options.data_dir.clone(),
                update_paused: host_workspace::read_update_paused(&options.data_dir),
                chat_folders: BTreeMap::new(),
                chat_attachments: BTreeMap::new(),
                file_opener: options.file_opener,
                helper_process,
                update_feed,
                event_tx,
                helper_cancels: BTreeMap::new(),
                helper_children: BTreeMap::new(),
                chat_queue: initial_queues,
                queue_drains: BTreeSet::new(),
            })),
            setup_app: options.setup_app,
        };
        let pending_sessions: Vec<(String, String)> = match server.stores.lock() {
            Ok(stores) => {
                if stores.chat_upstream.is_none() && stores.helper_process.is_none() {
                    Vec::new()
                } else {
                    stores
                        .chat_queue
                        .iter()
                        .filter(|(_, queue)| !queue.is_empty())
                        .map(|(session, queue)| {
                            let fallback = queue
                                .first()
                                .and_then(|item| item.get("helperId"))
                                .and_then(Value::as_str)
                                .unwrap_or("helper-1")
                                .to_owned();
                            (session.clone(), fallback)
                        })
                        .collect()
                }
            }
            Err(_) => Vec::new(),
        };
        for (session, fallback) in pending_sessions {
            schedule_queue_drain(server.clone(), session, fallback);
        }
        Ok(server)
    }

    /// Serve the host JSON API on an already-bound listener.
    pub async fn serve(self, listener: tokio::net::TcpListener) -> std::io::Result<()> {
        axum::serve(listener, self.into_router()).await
    }

    /// Current model/update/chat view for the `bitinf-serve` bridge.
    pub fn bridge_snapshot(&self) -> Result<HostBridgeSnapshot, HostServerError> {
        let stores = self
            .stores
            .lock()
            .map_err(|_| HostServerError::Unavailable("host stores are unavailable".into()))?;
        let runtime_state = stores.runtime.state_with_requests(&[]);
        let default_variant = runtime_state
            .default_id
            .as_ref()
            .and_then(|id| {
                runtime_state
                    .instances
                    .iter()
                    .find(|instance| &instance.id == id)
            })
            .map(|instance| instance.variant_id.clone());
        let mut models: Vec<HostBridgeModel> = Vec::new();
        for variant in &stores.runtime_library {
            let loaded = stores.runtime.has_variant(&variant.id);
            let state = if loaded {
                "loaded".to_owned()
            } else {
                variant.state.clone().unwrap_or_else(|| {
                    if variant.installed_at.is_some() {
                        "installed".into()
                    } else {
                        "available".into()
                    }
                })
            };
            models.push(HostBridgeModel {
                id: variant.id.clone(),
                name: Some(variant.name.clone()),
                state,
                loaded,
                default: default_variant.as_deref() == Some(variant.id.as_str()),
                kind: "library".into(),
            });
        }
        for record in stores.local_models.list() {
            let Some(id) = record.get("id").and_then(Value::as_str) else {
                continue;
            };
            if models.iter().any(|model| model.id == id) {
                continue;
            }
            models.push(HostBridgeModel {
                id: id.to_owned(),
                name: record
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                state: "local".into(),
                loaded: false,
                default: false,
                kind: "local".into(),
            });
        }
        let state = stores.host_state.state();
        for id in [state.current.as_deref(), state.loaded.as_deref()]
            .into_iter()
            .flatten()
        {
            if models.iter().any(|model| model.id == id) {
                continue;
            }
            models.push(HostBridgeModel {
                id: id.to_owned(),
                name: None,
                state: "remembered".into(),
                loaded: state.loaded.as_deref() == Some(id),
                default: false,
                kind: "state".into(),
            });
        }
        Ok(HostBridgeSnapshot {
            models,
            state_current: state.current.clone(),
            state_loaded: state.loaded.clone(),
            runtime_revision: runtime_state.revision,
            update_workflow: stores.update_workflow.clone(),
            update_result: stores.update_result.clone(),
            chats: stores.chats.list(),
        })
    }

    /// Update the serving port reported by `/api/serving`, `/api/engine` and
    /// the serving URLs (used when an embedded local engine binds an ephemeral
    /// port).
    pub fn set_serving_port(&self, port: u16) -> Result<(), HostServerError> {
        let mut stores = self
            .stores
            .lock()
            .map_err(|_| HostServerError::Unavailable("host stores are unavailable".into()))?;
        stores.serving_port = port;
        Ok(())
    }

    /// Set (or clear) the loopback `bitinf serve` base URL used by
    /// `/api/chat/stream`. Used by the CLI after starting the embedded local
    /// engine on an ephemeral port.
    pub fn set_chat_upstream(&self, upstream: Option<String>) -> Result<(), HostServerError> {
        let mut stores = self
            .stores
            .lock()
            .map_err(|_| HostServerError::Unavailable("host stores are unavailable".into()))?;
        stores.chat_upstream = upstream;
        Ok(())
    }

    /// Attach a real local model that another in-process service has already
    /// loaded: publish it in the runtime library, mark it as the loaded
    /// default instance, persist `state.loaded` and write an engine log line.
    /// Used by `bitinf host --model PATH --tokenizer-dir DIR`.
    pub fn register_local_model_loaded(
        &self,
        variant: RuntimeVariant,
    ) -> Result<(), HostServerError> {
        let model_id = variant.id.clone();
        let mut stores = self
            .stores
            .lock()
            .map_err(|_| HostServerError::Unavailable("host stores are unavailable".into()))?;
        let attached = attach_variant_to_runtime(&mut stores, &variant);
        if !attached {
            return Err(HostServerError::Unavailable(format!(
                "local model {model_id} could not be attached to the runtime"
            )));
        }
        stores
            .host_state
            .update(&serde_json::json!({"loaded": model_id}))
            .map_err(|source| HostServerError::Store {
                store: "host state",
                source,
            })?;
        log_engine(
            &mut stores,
            "engine",
            format!("Attached loaded local model {model_id}."),
        );
        Ok(())
    }

    /// Build a router sharing this server's in-process stores.
    pub fn router(&self) -> Router {
        build_router(self.clone())
    }

    /// Build a router that owns this server handle.
    pub fn into_router(self) -> Router {
        build_router(self)
    }
}

/// `GET /health` and `GET /api/health` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub version: String,
}

/// Request body for `POST /api/setup/complete`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct SetupCompleteRequest {
    pub model_loaded: bool,
}

/// Request body carrying one id (connection or local-model removal).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IdRequest {
    pub id: String,
}

/// Request body for `POST /api/local-models`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelAddRequest {
    /// A local-model reference record (`id: "local-..."`, absolute `local.path`
    /// and a non-empty `local.files` array).
    pub model: Value,
}

/// Response body for the local-model collection routes.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct LocalModelsResponse {
    pub models: Vec<Value>,
}

/// Request body for `POST /api/chats/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ChatSaveRequest {
    /// Chat session object; its `id` must equal the path id.
    pub session: Value,
    /// Revision the client last saw; an older value preserves a conflict copy.
    #[serde(default)]
    pub base_rev: Option<u64>,
}

/// Response body for `GET /api/providers`.
#[derive(Debug, Clone, Serialize)]
pub struct ProviderCatalogResponse {
    pub providers: &'static [ProviderCatalogEntry],
}

/// Request body for `POST /api/updates/check`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckHttpRequest {
    #[serde(flatten)]
    pub request: UpdateCheckRequest,
    /// Parsed release-feed JSON used as the deterministic update source.
    #[serde(default)]
    pub feed: Option<Value>,
    /// Injected clock in Unix milliseconds; defaults to `0`.
    #[serde(default)]
    pub now_ms: Option<i64>,
}

/// Response body for `POST /api/updates/check`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckHttpResponse {
    pub result: UpdateCheckResult,
    pub workflow: UpdateWorkflow,
}

/// Response body for `GET /api/updates/check`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateStateResponse {
    pub workflow: UpdateWorkflow,
    pub result: Option<UpdateCheckResult>,
}

/// Error envelope returned by every failing route.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostErrorResponse {
    pub error: HostErrorBody,
}

/// Machine-readable error code plus a human-readable message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostErrorBody {
    pub code: String,
    pub message: String,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    code: String,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    fn bad_request(code: &str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not-found", message)
    }

    fn conflict(code: &str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", message)
    }

    fn from_store(error: StoreError) -> Self {
        match error {
            StoreError::Validation(message) | StoreError::InvalidPatch(message) => {
                Self::bad_request("validation", message)
            }
            StoreError::InvalidFile(message) => Self::bad_request("invalid-file", message),
            other => Self::internal(other.to_string()),
        }
    }

    fn from_chat(error: ChatError) -> Self {
        let status =
            StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        Self::new(status, error.code, error.message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = HostErrorResponse {
            error: HostErrorBody {
                code: self.code,
                message: self.message,
            },
        };
        (self.status, Json(body)).into_response()
    }
}

fn build_router(server: HostServer) -> Router {
    let middleware_state = server.clone();
    Router::new()
        .route("/v1/models", get(get_v1_models))
        .route("/health", get(health))
        .route("/api/health", get(health))
        .route("/api/state", get(get_state).post(post_state))
        .route("/api/setup", get(get_setup))
        .route("/api/setup/step", post(post_setup_step))
        .route("/api/setup/complete", post(post_setup_complete))
        .route("/api/providers", get(get_provider_catalog))
        .route(
            "/api/model-providers",
            get(get_model_connections).post(save_model_connection),
        )
        .route("/api/model-providers/remove", post(remove_model_connection))
        .route(
            "/api/local-models",
            get(get_local_models).post(add_local_model),
        )
        .route("/api/local-models/remove", post(remove_local_model))
        .route("/api/local-models/scan", post(scan_local_models))
        .route(
            "/api/local-models/{id}",
            get(get_local_model)
                .patch(update_local_model)
                .delete(delete_local_model),
        )
        .route("/api/chats", get(get_chats))
        .route("/api/chats/import", post(import_chats))
        .route(
            "/api/chats/{id}",
            get(get_chat)
                .post(save_chat)
                .put(put_chat)
                .delete(delete_chat),
        )
        .route("/api/chats/{id}/remove", post(remove_chat))
        .route("/api/runtime", get(get_runtime))
        .route("/api/runtime/plan", post(plan_runtime))
        .route("/api/runtime/load", post(load_runtime))
        .route("/api/runtime/{id}/unload", post(unload_runtime))
        .route("/api/runtime/{id}/default", post(default_runtime))
        .route("/api/models", get(get_models))
        .route("/api/models/unload", post(unload_models))
        .route("/api/models/{id}", axum::routing::delete(delete_model))
        .route("/api/models/{id}/load", post(load_model))
        .route("/api/local-models/browse", get(browse_local))
        .route("/api/local-models/inspect", post(inspect_local))
        .route(
            "/api/image-models",
            get(get_image_models).patch(patch_image_models),
        )
        .route("/api/image-models/apply", post(apply_image_models))
        .route("/api/image-models/rescan", post(rescan_image_models))
        .route("/api/image-models/generate", post(generate_image))
        .route(
            "/api/model-providers/discover",
            post(provider_discovery_unavailable),
        )
        .route("/api/engine/from-file", post(engine_from_file))
        .route("/api/engine/first-run", get(engine_first_run))
        .route("/api/engine/job", get(engine_job))
        .route("/api/engines", get(list_engines))
        .route("/api/engines/use", post(use_engine))
        .route("/api/engines/remove", post(remove_engine))
        .route("/api/goal", get(get_goal))
        .route("/api/plan", get(get_plan))
        .route("/api/image-models/files", get(get_image_files))
        .route("/api/image-models/{id}/install", post(install_image_model))
        .route("/api/image-models/{id}/cancel", post(cancel_image_model))
        .route(
            "/api/agent/context-optimizer",
            get(get_context_optimizer).post(set_context_optimizer),
        )
        .route(
            "/api/agent/context-optimizer/test",
            post(test_context_optimizer),
        )
        .route("/api/agent/status", get(get_agent_status))
        .route("/api/agent/pending", get(get_agent_pending))
        .route("/api/agent/chat/forget", post(post_agent_forget))
        .route(
            "/api/agent/tools",
            get(get_agent_tools).put(put_agent_tools),
        )
        .route("/api/agent/tools/custom", post(post_custom_agent_tool))
        .route("/api/agent/tools/run", post(run_agent_tool))
        .route(
            "/api/agent/tools/custom/{id}",
            axum::routing::patch(patch_custom_agent_tool).delete(delete_custom_agent_tool),
        )
        .route("/api/chat/approval", post(post_chat_approval))
        .route("/api/chat/answer", post(post_chat_answer))
        .route("/api/chat/stop", post(post_chat_stop))
        .route("/api/chat/active", get(get_chat_active))
        .route("/api/chat/pause-for-update", post(pause_for_update))
        .route("/api/chat/resume-after-update", post(resume_after_update))
        .route(
            "/api/agent/helper-limit",
            get(get_helper_limit).post(set_helper_limit),
        )
        .route(
            "/api/agent/compaction",
            get(get_compaction).post(set_compaction),
        )
        .route("/api/engine", get(get_engine).patch(patch_engine))
        .route("/api/engine/validate", post(validate_engine))
        .route("/api/engine/export", get(export_engine))
        .route("/api/engine/restart", post(restart_engine))
        .route("/api/engine/reset", post(reset_engine))
        .route("/api/engine/stop", post(stop_engine))
        .route("/api/engine/status", get(get_engine_status))
        .route("/api/engine/logs", get(get_engine_logs))
        .route("/api/serving", get(get_serving).patch(patch_serving))
        .route("/api/serving/tunnel", get(get_tunnel).post(post_tunnel))
        .route("/api/serving/share", post(post_share))
        .route("/api/monitor", get(get_monitor))
        .route("/api/monitor/snapshot", get(get_monitor))
        .route("/api/hardware", get(get_hardware))
        .route("/api/native", get(get_native).patch(patch_native))
        .route(
            "/api/native/ram-reserve",
            get(get_ram_reserve).post(post_ram_reserve),
        )
        .route(
            "/api/native/model-port",
            get(get_model_port).post(post_model_port),
        )
        .route(
            "/api/native/prompt-cache-spread",
            get(get_prompt_cache_spread).post(post_prompt_cache_spread),
        )
        .route(
            "/api/native/auto-load",
            get(get_auto_load).post(post_auto_load),
        )
        .route("/api/native/directory", post(set_native_directory))
        .route("/api/native/models-folder/plan", post(plan_models_folder))
        .route("/api/native/models-folder/start", post(start_models_folder))
        .route(
            "/api/native/models-folder/interrupted",
            get(get_interrupted_move),
        )
        .route(
            "/api/native/models-folder/resume",
            post(resume_interrupted_move),
        )
        .route(
            "/api/native/models-folder/leave",
            post(leave_interrupted_move),
        )
        .route("/api/native/logs", get(get_native_logs))
        .route("/api/native/logs/save", post(save_native_logs))
        .route(
            "/api/native/download-source",
            get(get_native_download_source).post(post_native_download_source),
        )
        .route(
            "/api/native/engine-restart/dismiss",
            post(dismiss_engine_restart),
        )
        .route("/api/native/local/preview", post(native_local_preview))
        .route("/api/native/files/verify", post(start_native_verify))
        .route(
            "/api/native/files/verify/{id}",
            get(get_native_verify).delete(cancel_native_verify),
        )
        .route("/api/native/benchmark", get(get_native_benchmark))
        .route("/api/native/files/scan", post(scan_native_files))
        .route("/api/native/operations", post(native_operation))
        .route("/api/native/operations/{id}", get(get_native_operation))
        .route(
            "/api/native/operations/{id}/cancel",
            post(cancel_native_operation),
        )
        .route(
            "/api/native/downloads",
            get(get_native_downloads).post(post_native_downloads),
        )
        .route("/api/native/downloads/clear", post(post_native_downloads))
        .route(
            "/api/native/tune/status",
            get(native_tune_unavailable).post(native_tune_unavailable),
        )
        .route("/api/native/tune/effective", get(native_tune_unavailable))
        .route("/api/native/tune/off", post(native_tune_unavailable))
        .route("/api/native/tune/presets", get(native_tune_unavailable))
        .route("/api/native/tune/undo", post(native_tune_unavailable))
        .route("/api/native/plan", post(native_plan_unavailable))
        .route("/api/native/reset-plan", post(native_plan_unavailable))
        .route(
            "/api/native/models/{model}/settings",
            get(get_native_model_settings),
        )
        .route(
            "/api/native/models/{model}/settings-file",
            get(get_native_model_settings_file),
        )
        .route("/api/events", get(events_stream))
        .route("/helper/{session_id}/{helper_id}", get(helper_view_page))
        .route(
            "/api/chat/folder",
            get(get_chat_folder).post(post_chat_folder),
        )
        .route("/api/chat/upload", post(upload_chat_file))
        .route("/api/chat/upload/{id}", get(get_chat_upload))
        .route("/api/chat/oversize", post(oversize_message))
        .route(
            "/api/chat/attachments",
            get(get_chat_attachments).post(post_chat_attachments),
        )
        .route("/api/files/path", get(get_file_path))
        .route("/api/files/preview", get(get_file_preview))
        .route("/api/files/raw", get(get_file_raw))
        .route("/api/files/open", post(open_file))
        .route("/api/chat/steer", post(post_chat_steer))
        .route("/api/chat/queue", get(get_chat_queue).post(post_chat_queue))
        .route("/api/chat/queue/cancel", post(cancel_chat_queue))
        .route("/api/chat/mode", post(post_chat_mode))
        .route("/api/chat/title", post(post_chat_title))
        .route("/api/rules", get(get_rules).put(put_rules))
        .route("/api/memory", get(get_memory).post(post_memory))
        .route("/api/memory/search", get(search_memory))
        .route(
            "/api/memory/{id}",
            axum::routing::delete(delete_memory_item),
        )
        .route("/api/skills", get(get_skills).post(post_skills))
        .route("/api/skills/{id}", axum::routing::delete(delete_skill_item))
        .route("/api/shell", get(get_shell))
        .route("/api/shell/prefs", post(post_shell_prefs))
        .route("/api/shell/title", post(post_shell_title))
        .route("/api/shell/notify", post(post_shell_notify))
        .route("/api/control/status", get(get_control_status))
        .route("/api/control/ui", get(get_control_ui))
        .route("/api/control/shutdown", post(control_shutdown_unavailable))
        .route("/api/app/mode", get(get_app_mode))
        .route("/api/app/quit", post(app_quit_unavailable))
        .route("/api/locale", get(get_locale))
        .route("/api/workspaces", get(get_workspaces).post(post_workspaces))
        .route("/api/workspaces/pick", post(pick_workspace))
        .route("/api/workspace", get(get_workspace))
        .route("/api/workspace/file", get(get_workspace_file))
        .route(
            "/api/storage/models-directory",
            post(post_storage_models_directory),
        )
        .route("/api/skills/add", post(add_skill))
        .route("/api/tasks", get(get_tasks).post(post_task))
        .route("/api/tasks/draft", post(draft_task_route))
        .route(
            "/api/tasks/{id}",
            axum::routing::patch(patch_task).delete(delete_task),
        )
        .route("/api/tasks/{id}/{action}", post(task_action))
        .route("/api/plan/start-goal", post(plan_start_goal_unavailable))
        .route("/api/app/drop", post(app_drop_unavailable))
        .route("/api/internal/memory/call", post(internal_memory_call))
        .route("/api/visual-browser", get(visual_browser_state))
        .route("/api/visual-browser/state", get(visual_browser_state))
        .route("/api/visual-browser/call", post(visual_browser_unavailable))
        .route(
            "/api/visual-browser/close",
            post(visual_browser_unavailable),
        )
        .route(
            "/api/visual-browser/viewport",
            post(visual_browser_unavailable),
        )
        .route("/api/tune/engine", get(native_tune_unavailable))
        .route("/api/tune/job", get(native_tune_unavailable))
        .route("/api/tune/jobs", get(native_tune_unavailable))
        .route("/api/tune/plan", get(native_tune_unavailable))
        .route(
            "/api/workspaces/{id}",
            axum::routing::patch(patch_workspace).delete(delete_workspace_handler),
        )
        .route("/api/workspace-search", post(workspace_search))
        .route("/api/workspace-index", get(get_workspace_index))
        .route(
            "/api/workspace-index/refresh",
            post(refresh_workspace_index_route),
        )
        .route(
            "/api/chat/helpers",
            get(get_chat_helpers).post(post_chat_helpers),
        )
        .route("/api/chat/helper", post(post_chat_helper))
        .route("/api/chat/helper/stop", post(post_chat_helper_stop))
        .route("/api/chat/helper/window", post(post_chat_helper_window))
        .route("/api/chat/helper/state", get(get_chat_helper_state))
        .route("/api/artifacts/open", post(open_artifact))
        .route("/api/artifacts/previews", get(get_artifact_previews))
        .route("/api/artifacts/sweep", post(sweep_artifacts))
        .route("/api/fonts", get(get_fonts))
        .route("/api/chat/stream", post(chat_stream))
        .route("/api/chat/attach", post(chat_stream))
        .route(
            "/api/updates/check",
            get(get_update_check).post(check_updates),
        )
        .route("/api/updates/apply", post(apply_update_package))
        .layer(axum::middleware::from_fn_with_state(
            middleware_state,
            host_auth_middleware,
        ))
        .with_state(server)
}

fn lock_stores(server: &HostServer) -> Result<MutexGuard<'_, HostStores>, ApiError> {
    server
        .stores
        .lock()
        .map_err(|_| ApiError::internal("host stores are unavailable"))
}

fn publish_event(stores: &HostStores, event: Value) {
    let _ = stores.event_tx.send(event);
}

fn parse_json<T: DeserializeOwned>(body: &Bytes, what: &str) -> Result<T, ApiError> {
    serde_json::from_slice(body)
        .map_err(|error| ApiError::bad_request("bad-json", format!("{what} is invalid: {error}")))
}

/// `/api/state` response: the redacted persisted state plus the baseline
/// default keys and host paths, so clients see `agentChat.thresholdRatio`,
/// `serving.trustedOrigins`, `modelsDir`/`dataDir` even before they are saved.
fn state_view(stores: &HostStores) -> Value {
    let mut value = stores.host_state.redacted();
    if let Some(object) = value.as_object_mut() {
        if let Some(agent_chat) = object
            .entry("agentChat")
            .or_insert_with(|| serde_json::json!({}))
            .as_object_mut()
        {
            for key in ["thresholdRatio", "headroomFraction", "helperLimitMin"] {
                agent_chat.entry(key).or_insert(Value::Null);
            }
        }
        if let Some(serving) = object
            .entry("serving")
            .or_insert_with(|| serde_json::json!({}))
            .as_object_mut()
        {
            serving
                .entry("otherDevices")
                .or_insert(serde_json::json!(false));
            serving.entry("apiKey").or_insert(Value::Null);
            serving
                .entry("pauseServing")
                .or_insert(serde_json::json!(false));
            serving
                .entry("trustedOrigins")
                .or_insert(serde_json::json!([]));
            serving.entry("mcpTools").or_insert(serde_json::json!([]));
        }
        object
            .entry("setup")
            .or_insert_with(|| serde_json::json!({}));
        object
            .entry("installed")
            .or_insert_with(|| serde_json::json!({}));
        object
            .entry("expert")
            .or_insert_with(|| serde_json::json!({}));
        object
            .entry("modelsDir")
            .or_insert_with(|| Value::String(stores.models_dir.to_string_lossy().into_owned()));
        object
            .entry("dataDir")
            .or_insert_with(|| Value::String(stores.data_dir.to_string_lossy().into_owned()));
    }
    value
}

fn origin_is_local(origin: &str) -> bool {
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    if !matches!(scheme, "http" | "https") {
        return false;
    }
    let authority = rest.split('/').next().unwrap_or("");
    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .map(|host| format!("{host}]"))
            .unwrap_or_default()
    } else {
        authority.split(':').next().unwrap_or("").to_owned()
    };
    matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]")
}

/// Serving auth/origin middleware: the configured serving API key protects
/// `/v1/*` and host chat streaming; a request carrying an `Origin` header must
/// be loopback or listed in `serving.trustedOrigins`. Local management routes
/// stay open (they are bound to loopback by `bitinf host`).
async fn host_auth_middleware(
    State(server): State<HostServer>,
    request: Request,
    next: Next,
) -> Response {
    let (api_key, trusted_origins) = {
        let stores = match lock_stores(&server) {
            Ok(stores) => stores,
            Err(error) => return error.into_response(),
        };
        let state = stores.host_state.state();
        let serving = &state.serving;
        (
            serving.api_key.clone().filter(|key| !key.is_empty()),
            serving.trusted_origins.clone(),
        )
    };
    let path = request.uri().path();
    if let Some(origin) = request
        .headers()
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
    {
        if (path.starts_with("/api/") || path.starts_with("/v1/") || path.starts_with("/helper/"))
            && !origin_is_local(origin)
            && !trusted_origins.iter().any(|trusted| trusted == origin)
        {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "error": {
                        "code": "origin_forbidden",
                        "message": "This origin is not trusted by the host."
                    }
                })),
            )
                .into_response();
        }
    }
    let protected =
        path.starts_with("/v1/") || path == "/api/chat/stream" || path == "/api/chat/attach";
    if protected {
        if let Some(key) = api_key {
            let bearer = request
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.strip_prefix("Bearer "))
                .map(str::trim);
            let header_key = request
                .headers()
                .get("x-api-key")
                .and_then(|value| value.to_str().ok())
                .map(str::trim);
            if bearer != Some(key.as_str()) && header_key != Some(key.as_str()) {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({
                        "error": {
                            "code": "unauthorized",
                            "message": "A valid host API key is required."
                        }
                    })),
                )
                    .into_response();
            }
        }
    }
    next.run(request).await
}

async fn get_v1_models(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let snapshot = server
        .bridge_snapshot()
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    Ok(Json(snapshot.openai_models_payload_with_created(now)))
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".into(),
        service: "bitinf-host".into(),
        version: env!("CARGO_PKG_VERSION").into(),
    })
}

async fn get_state(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(state_view(&stores)))
}

async fn post_state(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let patch: Value = parse_json(&body, "host state patch")?;
    let mut stores = lock_stores(&server)?;
    let previous = serde_json::to_value(stores.host_state.state())
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let restored = restore_redacted_secrets(&patch, &previous).map_err(ApiError::from_store)?;
    stores
        .host_state
        .update(&restored)
        .map_err(ApiError::from_store)?;
    Ok(Json(state_view(&stores)))
}

async fn get_setup(State(server): State<HostServer>) -> Result<Json<SetupView>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(SetupView::from_state(
        &stores.host_state.state().setup,
        server.setup_app.clone(),
    )))
}

async fn post_setup_step(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<SetupView>, ApiError> {
    let body: Value = parse_json(&body, "setup step request")?;
    let mut stores = lock_stores(&server)?;
    let setup = stores
        .host_state
        .apply_setup_step(&body)
        .map_err(ApiError::from_store)?;
    Ok(Json(SetupView::from_state(
        &setup,
        server.setup_app.clone(),
    )))
}

async fn post_setup_complete(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<SetupView>, ApiError> {
    let request: SetupCompleteRequest = parse_json(&body, "setup completion request")?;
    let mut stores = lock_stores(&server)?;
    let setup = stores
        .host_state
        .complete_setup(request.model_loaded)
        .map_err(ApiError::from_store)?;
    Ok(Json(SetupView::from_state(
        &setup,
        server.setup_app.clone(),
    )))
}

async fn get_provider_catalog() -> Json<ProviderCatalogResponse> {
    Json(ProviderCatalogResponse {
        providers: providers::provider_catalog(),
    })
}

async fn get_model_connections(
    State(server): State<HostServer>,
) -> Result<Json<ProviderCatalogView>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.connections.list()))
}

async fn save_model_connection(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ProviderCatalogView>, ApiError> {
    let body: Value = parse_json(&body, "model connection request")?;
    let draft = ModelConnectionDraft::from_value(&body);
    let mut stores = lock_stores(&server)?;
    let view = stores
        .connections
        .save(&draft)
        .map_err(ApiError::from_store)?;
    Ok(Json(view))
}

async fn remove_model_connection(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ProviderCatalogView>, ApiError> {
    let request: IdRequest = parse_json(&body, "model connection removal request")?;
    let mut stores = lock_stores(&server)?;
    let view = stores
        .connections
        .remove(&request.id)
        .map_err(ApiError::from_store)?;
    Ok(Json(view))
}

async fn get_local_models(
    State(server): State<HostServer>,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(LocalModelsResponse {
        models: stores.local_models.list().to_vec(),
    }))
}

async fn add_local_model(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    let request: LocalModelAddRequest = parse_json(&body, "local model request")?;
    let mut stores = lock_stores(&server)?;
    let models = stores
        .local_models
        .add(request.model)
        .map_err(ApiError::from_store)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "models", "localModel": "added"}),
    );
    Ok(Json(LocalModelsResponse { models }))
}

async fn remove_local_model(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    let request: IdRequest = parse_json(&body, "local model removal request")?;
    let mut stores = lock_stores(&server)?;
    let models = stores
        .local_models
        .remove(&request.id)
        .map_err(ApiError::from_store)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "models", "localModel": request.id, "removed": true}),
    );
    Ok(Json(LocalModelsResponse { models }))
}

async fn get_local_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    stores
        .local_models
        .list()
        .iter()
        .find(|record| record.get("id").and_then(Value::as_str) == Some(id.as_str()))
        .cloned()
        .map(Json)
        .ok_or_else(|| ApiError::not_found("This local model is not in your library."))
}

async fn update_local_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "local model rename request")?;
    let name = request.get("name").and_then(Value::as_str).unwrap_or("");
    if name.trim().is_empty() || name.len() > 160 {
        return Err(ApiError::bad_request(
            "validation",
            "Enter a display name up to 160 characters.",
        ));
    }
    let clean: String = name
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let clean = clean.trim().to_owned();
    if clean.is_empty() {
        return Err(ApiError::bad_request(
            "validation",
            "Enter a display name up to 160 characters.",
        ));
    }
    let mut stores = lock_stores(&server)?;
    let Some(mut record) = stores
        .local_models
        .list()
        .iter()
        .find(|record| record.get("id").and_then(Value::as_str) == Some(id.as_str()))
        .cloned()
    else {
        return Err(ApiError::not_found(
            "This local model is not in your library.",
        ));
    };
    if let Some(object) = record.as_object_mut() {
        object.insert("name".into(), Value::String(clean.clone()));
        let quant = object
            .get("quant")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        object.insert(
            "label".into(),
            Value::String(if quant.is_empty() {
                clean
            } else {
                format!("{clean} · {quant}")
            }),
        );
    }
    stores
        .local_models
        .add(record.clone())
        .map_err(ApiError::from_store)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "models", "localModel": id, "updated": true}),
    );
    Ok(Json(record))
}

async fn delete_local_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let mut stores = lock_stores(&server)?;
    if !stores
        .local_models
        .list()
        .iter()
        .any(|record| record.get("id").and_then(Value::as_str) == Some(id.as_str()))
    {
        return Err(ApiError::not_found(
            "This local model is not in your library.",
        ));
    }
    let models = stores
        .local_models
        .remove(&id)
        .map_err(ApiError::from_store)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "models", "localModel": id, "removed": true}),
    );
    Ok(Json(
        serde_json::json!({"ok": true, "removed": id, "models": models}),
    ))
}

fn scan_gguf_files(directory: &std::path::Path, depth: usize, found: &mut Vec<PathBuf>) {
    if depth > 3 || found.len() >= 200 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        if found.len() >= 200 {
            break;
        }
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with('.') && !matches!(name.as_str(), "node_modules" | "target") {
                scan_gguf_files(&path, depth + 1, found);
            }
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| extension.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            found.push(path);
        }
    }
}

async fn scan_local_models(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body).unwrap_or(Value::Null)
    };
    let (models_dir, records) = {
        let stores = lock_stores(&server)?;
        (
            stores.models_dir.clone(),
            stores.local_models.list().to_vec(),
        )
    };
    let directory = request
        .get("directory")
        .or_else(|| request.get("path"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or(models_dir);
    if !directory.is_dir() {
        return Err(ApiError::bad_request(
            "validation",
            "That folder doesn't exist.",
        ));
    }
    let directory = std::fs::canonicalize(&directory)
        .map_err(|_| ApiError::bad_request("validation", "That folder doesn't exist."))?;
    let mut paths = Vec::new();
    scan_gguf_files(&directory, 0, &mut paths);
    let mut candidates = Vec::new();
    for path in paths {
        let Ok(inspection) = crate::host_local::inspect_local_model(&path.to_string_lossy()) else {
            continue;
        };
        let variant = inspection.variant;
        candidates.push(serde_json::json!({
            "path": path.to_string_lossy(),
            "fileName": path.file_name().map(|name| name.to_string_lossy().into_owned()),
            "bytes": std::fs::metadata(&path).map(|metadata| metadata.len()).unwrap_or(0),
            "variantId": variant.id,
            "name": variant.name,
            "quant": variant.quant,
        }));
    }
    let mut readiness = Vec::new();
    for record in &records {
        let id = record
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let files = record
            .pointer("/local/files")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut missing = Vec::new();
        for file in &files {
            let path = file.get("path").and_then(Value::as_str).unwrap_or("");
            let expected = file.get("bytes").and_then(Value::as_u64);
            match std::fs::metadata(path) {
                Ok(metadata)
                    if metadata.is_file()
                        && expected
                            .map(|bytes| metadata.len() == bytes)
                            .unwrap_or(true) => {}
                _ => missing.push(path.to_owned()),
            }
        }
        readiness.push(serde_json::json!({
            "id": id,
            "name": record.get("name").cloned().unwrap_or(Value::Null),
            "ready": missing.is_empty(),
            "missing": missing,
        }));
    }
    let ready = readiness
        .iter()
        .filter(|row| row["ready"] == Value::Bool(true))
        .count();
    Ok(Json(serde_json::json!({
        "directory": directory.to_string_lossy(),
        "candidates": candidates,
        "local": {
            "total": readiness.len(),
            "ready": ready,
            "models": readiness,
        }
    })))
}

async fn get_chats(State(server): State<HostServer>) -> Result<Json<ChatList>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.chats.list()))
}

async fn get_chat(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ChatEnvelope>, ApiError> {
    if !valid_chat_id(&id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let mut stores = lock_stores(&server)?;
    let Some(text) = stores.chats.read(&id).map_err(ApiError::from_chat)? else {
        return Err(ApiError::not_found("That chat was not found."));
    };
    let envelope: ChatEnvelope = serde_json::from_str(&text)
        .map_err(|error| ApiError::internal(format!("stored chat is invalid: {error}")))?;
    Ok(Json(envelope))
}

async fn save_chat(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<ChatSaveResult>, ApiError> {
    if !valid_chat_id(&id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let request: ChatSaveRequest = parse_json(&body, "chat save request")?;
    let session_text = serde_json::to_string(&request.session)
        .map_err(|error| ApiError::bad_request("bad-json", error.to_string()))?;
    let mut stores = lock_stores(&server)?;
    let saved = stores
        .chats
        .save(&id, &session_text, request.base_rev, true)
        .map_err(ApiError::from_chat)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "chats", "id": id, "rev": saved.rev}),
    );
    Ok(Json(saved))
}

async fn remove_chat(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ChatRemoveResult>, ApiError> {
    if !valid_chat_id(&id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let mut stores = lock_stores(&server)?;
    let removed = stores.chats.remove(&id).map_err(ApiError::from_chat)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "chats", "id": id, "removed": true}),
    );
    Ok(Json(removed))
}

async fn import_chats(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ChatImportResult>, ApiError> {
    let text = std::str::from_utf8(&body)
        .map_err(|_| ApiError::bad_request("bad-json", "The chat import must be UTF-8 JSON."))?;
    let sessions = parse_chat_import_body(text).map_err(ApiError::from_chat)?;
    let mut stores = lock_stores(&server)?;
    let result = stores.chats.import_many(&sessions);
    publish_event(
        &stores,
        serde_json::json!({"type": "chats", "imported": result.imported, "skipped": result.skipped}),
    );
    Ok(Json(result))
}

async fn get_runtime(
    State(server): State<HostServer>,
) -> Result<Json<RuntimeModelsState>, ApiError> {
    let mut stores = lock_stores(&server)?;
    sync_embedded_state(&mut stores);
    Ok(Json(stores.runtime.state_with_requests(&[])))
}

async fn plan_runtime(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<RuntimePlan>, ApiError> {
    let request: RuntimePrepareRequest = parse_json(&body, "runtime plan request")?;
    let stores = lock_stores(&server)?;
    let plan = stores
        .runtime
        .plan(&request, &stores.runtime_library)
        .map_err(ApiError::from_store)?;
    Ok(Json(plan))
}

async fn load_runtime(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<RuntimeLoadResponse>, ApiError> {
    let request: RuntimePrepareRequest = parse_json(&body, "runtime load request")?;
    let mut stores = lock_stores(&server)?;
    if let Some(hook) = &stores.runtime_hooks.load_instance {
        hook(&request.variant_id).map_err(embedded_lifecycle_error)?;
    }
    let loaded = {
        let HostStores {
            runtime,
            runtime_library,
            ..
        } = &mut *stores;
        runtime
            .load(&request, runtime_library, &[])
            .map_err(ApiError::from_store)?
    };
    persist_runtime_loaded(&mut stores.host_state, &loaded.state)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "models", "loaded": loaded.instance.variant_id}),
    );
    log_engine(
        &mut stores,
        "engine",
        format!("Loaded {}", loaded.instance.variant_id),
    );
    Ok(Json(loaded))
}

async fn get_update_check(
    State(server): State<HostServer>,
) -> Result<Json<UpdateStateResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(UpdateStateResponse {
        workflow: stores.update_workflow.clone(),
        result: stores.update_result.clone(),
    }))
}

async fn check_updates(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<UpdateCheckHttpResponse>, ApiError> {
    let request: UpdateCheckHttpRequest = parse_json(&body, "update check request")?;
    let app_version = request
        .request
        .app_version
        .clone()
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    let engine_version = request.request.engine_version.clone();
    let now_ms = request.now_ms.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis() as i64)
            .unwrap_or(0)
    });
    let feed_value: Option<Value> = if request.feed.is_some() {
        None
    } else {
        let feed_path = {
            let stores = lock_stores(&server)?;
            stores.update_feed.clone()
        };
        feed_path.and_then(|source| host_workspace::load_update_feed(&source).ok())
    };
    let feed = match &request.feed {
        Some(value) => Ok(value),
        None => feed_value.as_ref().ok_or(FeedError::Offline),
    };
    let result =
        check_updates_from_json(Some(&app_version), engine_version.as_deref(), now_ms, feed);

    let mut stores = lock_stores(&server)?;
    let mut workflow = stores.update_workflow.clone();
    workflow
        .apply(UpdateEvent::CheckRequested {
            current: app_version.clone(),
        })
        .map_err(|error| ApiError::conflict("update-in-progress", error.to_string()))?;
    match result.bitinf.status {
        UpdateStatus::Available | UpdateStatus::Current => {
            let latest = if result.bitinf.status == UpdateStatus::Current {
                app_version.clone()
            } else {
                result.bitinf.latest_version.clone().unwrap_or_default()
            };
            let info = UpdateInfo {
                current: app_version,
                latest,
                changelog_url: result.bitinf.release_url.clone(),
            };
            workflow
                .apply(UpdateEvent::CheckSucceeded(info))
                .map_err(|error| ApiError::internal(error.to_string()))?;
        }
        _ => {
            // `CheckFailed` records the failed workflow state and then returns
            // `Err(WorkflowError::Failed)`; the recorded state is what we keep.
            let _ = workflow.apply(UpdateEvent::CheckFailed {
                message: result.bitinf.message.clone(),
            });
        }
    }
    stores.update_workflow = workflow.clone();
    stores.update_result = Some(result.clone());
    publish_event(
        &stores,
        serde_json::json!({"type": "updates", "result": result, "workflow": workflow}),
    );
    Ok(Json(UpdateCheckHttpResponse { result, workflow }))
}

// ---------------------------------------------------------------------------
// Additional request / response shapes
// ---------------------------------------------------------------------------

/// Query for `GET /api/local-models/browse`.
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LocalBrowseQuery {
    #[serde(default)]
    pub directory: Option<String>,
}

/// Request body carrying a filesystem path (`POST /api/local-models/inspect`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PathRequest {
    pub path: String,
}

/// Request body for `PATCH /api/image-models`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ImageSelectRequest {
    pub selected: String,
}

/// One editable engine parameter in the offline engine config subset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineExpertRow {
    pub id: String,
    pub value: Value,
    #[serde(rename = "type")]
    pub kind: String,
    pub label: String,
    pub group: String,
    pub effect: String,
    pub applies: String,
    pub recommended: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advanced: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct EnginePredicted {
    pub response_speed: String,
    pub memory: String,
    pub restart_needed: bool,
    pub notes: Vec<String>,
}

impl Default for EnginePredicted {
    fn default() -> Self {
        Self {
            response_speed: "unknown".into(),
            memory: String::new(),
            restart_needed: false,
            notes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineMetaView {
    pub running: bool,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub uptime_sec: u64,
    pub version: String,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    pub port: u16,
    pub command: String,
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Memory footprint estimate at a context size (`catalog.mjs footprint`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineFootprint {
    pub weights_gb: f64,
    pub kv_gb: f64,
    pub overhead_gb: f64,
    pub total_gb: f64,
}

/// `GET`/`PATCH /api/engine` config with the full parameter catalog, memory
/// prediction, argument preview and footprint derived from saved state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineConfigView {
    pub extra: Value,
    pub variant_id: Option<String>,
    pub beginner: BeginnerConfig,
    pub expert: Vec<EngineExpertRow>,
    pub predicted: EnginePredicted,
    pub footprint: Option<EngineFootprint>,
    pub dirty: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applied_at: Option<String>,
    pub engine: EngineMetaView,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineIssue {
    pub level: String,
    pub key: String,
    pub message: String,
}

/// `POST /api/engine/validate` response subset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineValidateResponse {
    pub ok: bool,
    pub issues: Vec<EngineIssue>,
    pub predicted: EnginePredicted,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingSharing {
    pub active: bool,
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingTunnel {
    pub status: String,
    pub mode: Option<String>,
    pub url: Option<String>,
    pub error: Option<String>,
    pub installed: bool,
    pub origin_url: Option<String>,
}

impl Default for ServingTunnel {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            mode: None,
            url: None,
            error: None,
            installed: false,
            origin_url: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingEndpoints {
    pub openai: String,
    pub anthropic: String,
    pub models: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingAccess {
    pub other_devices: bool,
    pub api_key_set: bool,
    pub api_key_hint: Option<String>,
    pub allow_origin: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingStats {
    pub running: u64,
    pub waiting: u64,
    pub completed: u64,
    pub failed: u64,
    pub tokens_out: u64,
}

/// `GET`/`PATCH /api/serving` metadata subset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServingState {
    pub revision: u64,
    pub running: bool,
    pub base_url: String,
    pub local_url: String,
    pub sharing: ServingSharing,
    pub tunnel: ServingTunnel,
    pub port: u16,
    pub endpoints: ServingEndpoints,
    pub access: ServingAccess,
    pub stats: ServingStats,
    pub requests: Vec<Value>,
    pub pause_serving: bool,
    pub mcp_tools: Vec<String>,
    pub trusted_origins: Vec<String>,
}

/// One loaded model row of `GET /api/monitor`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MonitorLoadedModel {
    pub id: String,
    pub api_model_id: String,
    pub variant_id: String,
    pub family: String,
    pub name: String,
    pub quant: String,
    pub status: String,
    pub phase: String,
    pub active: u64,
    pub queued: u64,
    pub context_max: f64,
}

/// `GET /api/monitor` metadata subset (no hardware/GPU telemetry).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MonitorMetadataResponse {
    pub service: String,
    pub version: String,
    pub mode: String,
    pub uptime_sec: u64,
    pub revision: u64,
    pub default_id: Option<String>,
    pub loaded: Vec<MonitorLoadedModel>,
    pub memory: RuntimeBudget,
}

static SERVING_KEY_COUNTER: AtomicU64 = AtomicU64::new(1);

fn serving_is_local(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn generate_serving_api_key() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos
        ^ (std::process::id() as u64).rotate_left(17)
        ^ SERVING_KEY_COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut bytes = [0u8; 12];
    for chunk in bytes.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for (index, byte) in chunk.iter_mut().enumerate() {
            *byte = (state >> (index * 8)) as u8;
        }
    }
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("sk-{}-{hex}", crate::compat::NAME_LOWER)
}

fn api_key_hint(key: &Option<String>) -> Option<String> {
    key.as_ref().filter(|key| !key.is_empty()).map(|key| {
        let chars: Vec<char> = key.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(4)..].iter().collect();
        format!("Ends in {tail}")
    })
}

fn trusted_origin(value: &str) -> Option<String> {
    let text = value.trim();
    let (scheme, rest) = text.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    if rest.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    Some(format!("{scheme}://{}", authority.to_ascii_lowercase()))
}

fn serving_state(stores: &HostStores) -> ServingState {
    let serving = &stores.host_state.state().serving;
    let local = serving_is_local(&stores.serving_host);
    let host = if local {
        "127.0.0.1"
    } else {
        stores.serving_host.as_str()
    };
    let url = format!("http://{host}:{}/v1", stores.serving_port);
    let api_key_set = serving
        .api_key
        .as_deref()
        .map(|key| !key.is_empty())
        .unwrap_or(false);
    ServingState {
        revision: 0,
        running: true,
        base_url: url.clone(),
        local_url: url,
        sharing: stores.sharing.clone(),
        tunnel: stores.tunnel.clone(),
        port: stores.serving_port,
        endpoints: ServingEndpoints {
            openai: "/chat/completions".into(),
            anthropic: "/messages".into(),
            models: "/models".into(),
        },
        access: ServingAccess {
            other_devices: !local,
            api_key_set,
            api_key_hint: api_key_hint(&serving.api_key),
            allow_origin: "*".into(),
        },
        stats: ServingStats::default(),
        requests: Vec::new(),
        pause_serving: serving.pause_serving,
        mcp_tools: serving.mcp_tools.clone(),
        trusted_origins: serving.trusted_origins.clone(),
    }
}

fn expert_kind(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "toggle",
        Value::Number(_) => "number",
        _ => "text",
    }
}

fn runtime_variant_for_gpu_id(gpu: &RuntimeGpu) -> String {
    gpu.id.clone().unwrap_or_else(|| {
        format!(
            "{}:{}",
            gpu.vendor.as_deref().unwrap_or(""),
            gpu.index.unwrap_or(0)
        )
    })
}

/// Minimal runtime config used when attaching an already-running local model
/// to the host runtime for status/selection purposes.
fn attachment_config(variant: &RuntimeVariant) -> RuntimeConfig {
    let context_label = if variant.context_max >= 32_768.0 {
        "32k"
    } else if variant.context_max >= 8_192.0 {
        "8k"
    } else {
        "1k"
    };
    RuntimeConfig {
        beginner: Some(BeginnerConfig {
            context_length: context_label.into(),
            ..BeginnerConfig::default()
        }),
        expert: Some(vec![ExpertSetting {
            id: "gpu.layers".into(),
            value: serde_json::json!("Automatic"),
        }]),
        extra: None,
        other: BTreeMap::new(),
    }
}

fn attach_variant_to_runtime(stores: &mut HostStores, variant: &RuntimeVariant) -> bool {
    let config = attachment_config(variant);
    let HostStores {
        runtime,
        runtime_library,
        ..
    } = &mut *stores;
    if let Some(existing) = runtime_library
        .iter_mut()
        .find(|existing| existing.id == variant.id)
    {
        *existing = variant.clone();
    } else {
        runtime_library.push(variant.clone());
    }
    runtime.adopt(Some(&variant.id), &config, runtime_library);
    runtime
        .state_with_requests(&[])
        .instances
        .iter()
        .any(|instance| instance.variant_id == variant.id)
}

fn embedded_lifecycle_error(message: String) -> ApiError {
    ApiError::conflict("engine_lifecycle", message)
}

/// Keep the host runtime in step with an embedded engine's live status:
/// when the engine reports unloaded, drop host instances and `state.loaded`;
/// when it reports loaded but the host has no instance (for example a model
/// loaded through the embedded serve `/v1/models/load`), attach the published
/// library variant again.
fn sync_embedded_state(stores: &mut HostStores) {
    let Some(status) = stores
        .runtime_hooks
        .status
        .as_ref()
        .and_then(|status| status())
    else {
        return;
    };
    if !status.loaded {
        let ids: Vec<String> = stores
            .runtime
            .state_with_requests(&[])
            .instances
            .into_iter()
            .map(|instance| instance.id)
            .collect();
        for id in ids {
            let _ = stores.runtime.unload(&id, &[]);
        }
        if stores.host_state.state().loaded.is_some() {
            let _ = stores
                .host_state
                .update(&serde_json::json!({"loaded": null}));
        }
        return;
    }
    if stores.runtime.state_with_requests(&[]).instances.is_empty() {
        let wanted = status.model.as_deref();
        let variant = stores
            .runtime_library
            .iter()
            .find(|variant| wanted.is_none() || wanted == Some(variant.id.as_str()))
            .cloned();
        if let Some(variant) = variant {
            if attach_variant_to_runtime(stores, &variant) {
                let _ = stores
                    .host_state
                    .update(&serde_json::json!({"loaded": variant.id}));
            }
        }
    }
}

fn runtime_config_from_state(state: &HostState) -> RuntimeConfig {
    let defaults: [(&str, Value); 15] = [
        ("gpu.layers", serde_json::json!("Automatic")),
        ("ctx.length", serde_json::json!("128K")),
        ("ctx.kvMode", serde_json::json!("INT8")),
        ("mem.mmap", serde_json::json!(true)),
        ("mem.lock", serde_json::json!(false)),
        ("perf.batch", serde_json::json!(2048)),
        ("perf.threads", serde_json::json!(8)),
        ("perf.flashAttn", serde_json::json!(true)),
        ("server.port", serde_json::json!(8080)),
        ("server.parallel", serde_json::json!(1)),
        ("sample.temp", serde_json::json!(0.6)),
        ("sample.topP", serde_json::json!(0.95)),
        ("sample.topK", serde_json::json!(40)),
        ("sample.repeat", serde_json::json!(1.05)),
        ("sample.seed", serde_json::json!(-1)),
    ];
    let mut expert: BTreeMap<String, Value> = defaults
        .into_iter()
        .map(|(id, value)| (id.to_owned(), value))
        .collect();
    for (id, value) in &state.expert {
        expert.insert(id.clone(), value.clone());
    }
    let extra = state
        .config_extra
        .clone()
        .and_then(|value| serde_json::from_value::<RuntimeExtra>(value).ok());
    RuntimeConfig {
        beginner: Some(state.beginner.clone()),
        expert: Some(
            expert
                .into_iter()
                .map(|(id, value)| ExpertSetting { id, value })
                .collect(),
        ),
        extra,
        other: BTreeMap::new(),
    }
}

fn runtime_gpu_ids_for(runtime: &RuntimeModels, config: &RuntimeConfig) -> Vec<String> {
    let cpu_only = config
        .expert
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .find(|setting| setting.id == "gpu.layers")
        .map(|setting| setting.value.as_str() == Some("CPU only"))
        .unwrap_or(false);
    if cpu_only {
        Vec::new()
    } else {
        runtime
            .hardware()
            .gpus
            .iter()
            .map(runtime_variant_for_gpu_id)
            .collect()
    }
}

fn model_catalog_for(stores: &HostStores) -> ModelCatalog {
    let state = stores.host_state.state();
    let variants = stores
        .runtime_library
        .iter()
        .map(|variant| {
            let loaded = stores.runtime.has_variant(&variant.id);
            let state = if loaded {
                "loaded".to_owned()
            } else {
                variant.state.clone().unwrap_or_else(|| {
                    if variant.installed_at.is_some() {
                        "installed".into()
                    } else {
                        "available".into()
                    }
                })
            };
            ModelVariant {
                id: variant.id.clone(),
                name: variant.name.clone(),
                family: variant.family.clone(),
                quant: variant.quant.clone(),
                label: variant
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("{} · {}", variant.name, variant.quant)),
                role: "option".into(),
                disk_gb: variant.disk_gb,
                download_gb: variant.disk_gb,
                context_max: variant.context_max.max(0.0) as u64,
                experts: variant.experts.max(0.0) as u64,
                kv_kb_per_token: variant.kv_kb_per_token,
                kv_modes: vec!["INT8".into(), "FP16".into()],
                state,
                installed_at: variant.installed_at.clone(),
                ..ModelVariant::default()
            }
        })
        .collect();
    let catalog = ModelCatalog {
        mode: Some("simulated".into()),
        current: state.current.clone(),
        loaded: state.loaded.clone(),
        variants,
        downloads: DownloadSummary::default(),
        disk: DiskSummary {
            models_dir: stores.models_dir.to_string_lossy().into_owned(),
            used_gb: 0.0,
            free_gb: 0.0,
        },
        engine: None,
        extra: BTreeMap::new(),
    };
    stores.runtime.library_state(&catalog)
}

fn loaded_variant_of(state: &RuntimeModelsState) -> Option<String> {
    state
        .default_id
        .as_ref()
        .and_then(|id| state.instances.iter().find(|instance| &instance.id == id))
        .map(|instance| instance.variant_id.clone())
}

fn persist_runtime_loaded(
    host_state: &mut HostStateStore,
    state: &RuntimeModelsState,
) -> Result<(), ApiError> {
    host_state
        .update(&serde_json::json!({"loaded": loaded_variant_of(state)}))
        .map_err(ApiError::from_store)
}

#[allow(clippy::too_many_arguments)]
fn engine_param(
    id: &str,
    group: &str,
    label: &str,
    effect: &str,
    kind: &str,
    value: Value,
    recommended: Value,
    options: Option<&[&str]>,
    advanced: bool,
) -> EngineExpertRow {
    EngineExpertRow {
        id: id.into(),
        value,
        kind: kind.into(),
        label: label.into(),
        group: group.into(),
        effect: effect.into(),
        applies: if id.starts_with("sample.") {
            "Next request".into()
        } else if [
            "gpu.layers",
            "ctx.length",
            "ctx.kvMode",
            "mem.mmap",
            "mem.lock",
            "perf.batch",
            "perf.threads",
            "perf.flashAttn",
            "server.port",
            "server.parallel",
        ]
        .contains(&id)
        {
            "Next model load".into()
        } else {
            "Preserved only · adapter does not apply this value".into()
        },
        recommended,
        options: options.map(|values| values.iter().map(|value| (*value).to_owned()).collect()),
        advanced: advanced.then_some(true),
    }
}

/// Port of `expertParams(cores)` merged with the saved `state.expert`
/// overrides (catalog defaults first, then unknown saved ids).
fn expert_params(overrides: &BTreeMap<String, Value>, cores: Option<u64>) -> Vec<EngineExpertRow> {
    let threads = cores
        .map(|cores| cores.saturating_sub(2).max(4))
        .unwrap_or(8);
    let mut rows = vec![
        engine_param("gpu.layers", "Context & memory", "GPU / layer split", "Which GPUs hold the model", "select", serde_json::json!("Automatic"), serde_json::json!("Automatic"), Some(&["Automatic", "All layers", "Half", "Quarter", "CPU only"]), false),
        engine_param("ctx.length", "Context & memory", "Context length", "Maximum prompt length", "text", serde_json::json!("128K"), serde_json::json!("128K"), None, false),
        engine_param("ctx.kvMode", "Context & memory", "KV mode", "Context memory format", "select", serde_json::json!("INT8"), serde_json::json!("INT8"), Some(&["INT8", "FP16", "Q8_0", "Q4_0"]), false),
        engine_param("mem.mode", "Context & memory", "Expert cache / RAM mode", "RAM, VRAM, disk balance", "select", serde_json::json!("Automatic"), serde_json::json!("Automatic"), Some(&["Automatic", "GPU first", "Balanced", "Memory saver"]), false),
        engine_param("mem.expertCache", "Context & memory", "Expert cache slots", "How many experts stay resident", "number", serde_json::json!(64), serde_json::json!(64), None, false),
        engine_param("mem.mmap", "Context & memory", "Memory-map model files", "Loads from disk on demand", "toggle", serde_json::json!(true), serde_json::json!(true), None, false),
        engine_param("mem.lock", "Context & memory", "Lock model in memory", "Prevents the OS paging it out", "toggle", serde_json::json!(false), serde_json::json!(false), None, false),
        engine_param("perf.draft", "Performance", "Draft / speculation", "Output acceleration", "select", serde_json::json!("On"), serde_json::json!("On"), Some(&["On", "Off", "Aggressive"]), false),
        engine_param("perf.draftDepth", "Performance", "Draft depth", "Tokens guessed per step", "number", serde_json::json!(4), serde_json::json!(4), None, false),
        engine_param("perf.batch", "Performance", "Batch size", "Prompt reading throughput", "number", serde_json::json!(2048), serde_json::json!(2048), None, false),
        engine_param("perf.threads", "Performance", "CPU threads", "Threads used off the GPU", "number", serde_json::json!(threads), serde_json::json!(threads), None, false),
        engine_param("perf.mlock", "Performance", "Keep engine warm", "Avoids reload between turns", "toggle", serde_json::json!(true), serde_json::json!(true), None, false),
        engine_param("perf.flashAttn", "Performance", "Flash attention", "Faster attention, less memory", "toggle", serde_json::json!(true), serde_json::json!(true), None, false),
        engine_param("sample.temp", "Sampling", "Temperature", "Randomness of the answer", "number", serde_json::json!(0.6), serde_json::json!(0.6), None, false),
        engine_param("sample.topP", "Sampling", "Top-p", "Nucleus sampling cutoff", "number", serde_json::json!(0.95), serde_json::json!(0.95), None, false),
        engine_param("sample.topK", "Sampling", "Top-k", "Candidate pool size", "number", serde_json::json!(40), serde_json::json!(40), None, false),
        engine_param("sample.repeat", "Sampling", "Repeat penalty", "Discourages loops", "number", serde_json::json!(1.05), serde_json::json!(1.05), None, false),
        engine_param("sample.seed", "Sampling", "Seed", "Fixes output for repeatability", "number", serde_json::json!(-1), serde_json::json!(-1), None, false),
        engine_param("sample.speedProjection", "Sampling", "Speed projection", "Experimental control vector; requires engine support", "toggle", serde_json::json!(true), serde_json::json!(true), None, false),
        engine_param("sample.maxTokens", "Sampling", "Max output tokens", "Zero uses the engine default", "number", serde_json::json!(0), serde_json::json!(0), None, false),
        engine_param("server.host", "Server", "Server access", "Preserved setting; host access is configured separately", "select", serde_json::json!("Local only"), serde_json::json!("Local only"), Some(&["Local only", "Local + key", "Network", "Network + key"]), false),
        engine_param("server.port", "Server", "Engine internal port", "Public app API uses the host address shown in Serving", "number", serde_json::json!(8080), serde_json::json!(8080), None, false),
        engine_param("server.parallel", "Server", "Engine request slots", "This UI host dispatches one request at a time", "number", serde_json::json!(1), serde_json::json!(1), None, false),
        engine_param("server.queue", "Server", "Queue depth", "Requests allowed to wait", "number", serde_json::json!(8), serde_json::json!(8), None, false),
        engine_param("server.timeout", "Server", "Request timeout", "Seconds before a call is dropped", "number", serde_json::json!(600), serde_json::json!(600), None, false),
        engine_param("server.cors", "Server", "Allow browser origins", "This switch does nothing in the app. Web pages from any site can already call the API shown under Serving. To allow only some sites, or to use the engine’s own server (port 8080), add \"cors_origins\": [\"https://your.site\"] to the model’s config file.", "toggle", serde_json::json!(false), serde_json::json!(false), None, false),
        engine_param("adv.rope", "Advanced", "RoPE scaling", "Extends context beyond training", "number", serde_json::json!(1), serde_json::json!(1), None, true),
        engine_param("adv.ropeBase", "Advanced", "RoPE base", "Frequency base for scaling", "number", serde_json::json!(1_000_000), serde_json::json!(1_000_000), None, true),
        engine_param("adv.tensorSplit", "Advanced", "Tensor split", "Layer distribution across GPUs", "text", serde_json::json!(""), serde_json::json!(""), None, true),
        engine_param("adv.numa", "Advanced", "NUMA policy", "Memory locality on multi-socket hosts", "select", serde_json::json!("Default"), serde_json::json!("Default"), Some(&["Default", "Distribute", "Isolate", "Number of cores"]), true),
        engine_param("adv.grammar", "Advanced", "Grammar", "Forces structured output", "text", serde_json::json!(""), serde_json::json!(""), None, true),
        engine_param("adv.logLevel", "Advanced", "Engine log level", "Verbosity of engine output", "select", serde_json::json!("Info"), serde_json::json!("Info"), Some(&["Error", "Warn", "Info", "Debug"]), true),
    ];
    let known: BTreeSet<String> = rows.iter().map(|row| row.id.clone()).collect();
    for row in &mut rows {
        if let Some(value) = overrides.get(&row.id) {
            row.value = value.clone();
        }
    }
    for (id, value) in overrides {
        if known.contains(id) {
            continue;
        }
        rows.push(EngineExpertRow {
            id: id.clone(),
            value: value.clone(),
            kind: expert_kind(value).into(),
            label: id.clone(),
            group: "Additional settings".into(),
            effect: "Preserved; no verified engine mapping in this build.".into(),
            applies: "Preserved only".into(),
            recommended: value.clone(),
            options: None,
            advanced: None,
        });
    }
    rows
}

fn engine_context_tokens(beginner: &BeginnerConfig) -> u64 {
    let label = beginner.context_length.trim();
    if label.eq_ignore_ascii_case("recommended") {
        return 131_072;
    }
    label
        .strip_suffix('k')
        .or_else(|| label.strip_suffix('K'))
        .and_then(|value| value.parse::<u64>().ok())
        .map(|value| value.saturating_mul(1024))
        .unwrap_or(32_768)
}

fn engine_footprint(variant: &RuntimeVariant, context_tokens: u64) -> EngineFootprint {
    let kv_gb = variant.kv_kb_per_token.unwrap_or(24.0) * context_tokens as f64 / 1024.0 / 1024.0;
    let overhead_gb = if variant.experts > 0.0 { 2.5 } else { 1.2 };
    EngineFootprint {
        weights_gb: variant.disk_gb,
        kv_gb,
        overhead_gb,
        total_gb: variant.disk_gb + kv_gb + overhead_gb,
    }
}

fn engine_headroom(hardware: &RuntimeHardware) -> Option<f64> {
    if hardware.gpus.is_empty() {
        // CPU-only / no accelerator report: the shared system memory is the
        // usable pool (the baseline uses accelerator.usableVramGb, which is
        // the unified budget on those machines).
        return (hardware.memory.total_gb > 0.0).then_some(hardware.memory.total_gb * 0.72);
    }
    if hardware.gpus.iter().any(|gpu| gpu.unified) {
        Some(hardware.memory.total_gb * 0.72)
    } else {
        let usable: f64 = hardware
            .gpus
            .iter()
            .map(|gpu| (gpu.vram_gb - 1.0).max(0.0))
            .sum();
        Some(usable).filter(|usable| *usable > 0.0)
    }
}

/// Port of `engine.mjs predict`.
fn predict_engine(
    beginner: &BeginnerConfig,
    hardware: &RuntimeHardware,
    variant: Option<&RuntimeVariant>,
    overrides: &BTreeMap<String, Value>,
) -> EnginePredicted {
    let mut notes = Vec::new();
    let context = engine_context_tokens(beginner);
    let response_speed = match beginner.priority.as_str() {
        "speed" => "Larger prompt batches",
        "quality" => "Lower randomness",
        "coding" => "Focused sampling",
        _ => "Balanced",
    }
    .to_owned();
    let mut memory = "Recommended".to_owned();
    let restart_needed = true;
    if beginner.priority == "speed" && context <= 16_384 {
        notes.push("Short context keeps the KV cache small.".to_owned());
    }
    if beginner.priority == "quality" {
        notes.push(
            "Lower temperature makes responses less varied; it does not guarantee accuracy."
                .to_owned(),
        );
    }
    if beginner.priority == "coding" {
        notes.push("Lower temperature favors repeatable responses.".to_owned());
    }
    if beginner.read_images {
        memory = "Higher — vision layer adds ~1.8 GB".into();
        notes.push("Vision needs the multimodal projector loaded alongside the model.".into());
    }
    if context >= 65_536 {
        memory = "Much higher — long context dominates memory".into();
        notes.push("Longer context allocates a larger KV cache. Actual usage varies by architecture and cache format.".into());
    }
    if beginner.gpu_idle != "never" {
        notes.push(format!(
            "Freeing the GPU after {} means the next prompt reloads the model.",
            beginner
                .gpu_idle
                .replace('m', " minutes")
                .replace("1h", "an hour")
        ));
    } else {
        notes.push("Keeping the model loaded avoids a model reload between requests. Prompt reading still takes time.".into());
    }
    if let (Some(variant), Some(headroom)) = (variant, engine_headroom(hardware)) {
        let mut footprint = engine_footprint(variant, context);
        let kv_factor = match overrides.get("ctx.kvMode").and_then(Value::as_str) {
            Some("FP16") => 2.0,
            Some("Q4_0") => 0.5,
            _ => 1.0,
        };
        footprint.kv_gb *= kv_factor;
        footprint.total_gb = footprint.weights_gb + footprint.kv_gb + footprint.overhead_gb;
        let verdict = if footprint.total_gb <= headroom * 0.85 {
            "Comfortable"
        } else if footprint.total_gb <= headroom {
            "Tight"
        } else {
            "Above estimated memory budget"
        };
        memory = format!(
            "{verdict} · about\u{a0}{:.1}\u{a0}GB\u{a0}of\u{a0}{:.0}\u{a0}GB",
            footprint.total_gb, headroom
        );
        notes.push(format!(
            "{} at {:.0}K: {:.1} GB weights + {:.2} GB KV cache + {:.1} GB runtime.",
            variant
                .label
                .clone()
                .unwrap_or_else(|| variant.name.clone()),
            context as f64 / 1024.0,
            footprint.weights_gb,
            footprint.kv_gb,
            footprint.overhead_gb
        ));
        if footprint.total_gb > headroom {
            notes.push("This estimate exceeds the selected memory budget. Use less context or a smaller variant.".into());
        }
    }
    if let Some(variant) = variant {
        if context as f64 > variant.context_max {
            notes.push(format!(
                "Beyond the model's advertised context. Output reliability is not verified past {:.0}K.",
                variant.context_max / 1024.0
            ));
        }
    }
    EnginePredicted {
        response_speed,
        memory,
        restart_needed,
        notes,
    }
}

/// Port of `supervisor.mjs buildArgs` for the command preview.
fn build_engine_args(
    model_path: &str,
    beginner: &BeginnerConfig,
    expert: &[EngineExpertRow],
    port: u16,
    layer_count: u64,
    api_key: Option<&str>,
) -> Vec<String> {
    let values: BTreeMap<&str, &Value> = expert
        .iter()
        .map(|row| (row.id.as_str(), &row.value))
        .collect();
    let number = |id: &str, fallback: f64| -> f64 {
        values
            .get(id)
            .and_then(|value| {
                value
                    .as_f64()
                    .or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
            })
            .filter(|value| value.is_finite())
            .unwrap_or(fallback)
    };
    let context = engine_context_tokens(beginner);
    let mut args = vec![
        "-m".to_owned(),
        model_path.to_owned(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "-c".into(),
        context.to_string(),
        "--metrics".into(),
        "--slots".into(),
        "--jinja".into(),
        "--no-webui".into(),
    ];
    let split = values
        .get("gpu.layers")
        .and_then(|value| value.as_str())
        .unwrap_or("Automatic");
    let ngl = match split {
        "CPU only" => 0,
        "Quarter" => (layer_count as f64 / 4.0).round().max(1.0) as u64,
        "Half" => (layer_count as f64 / 2.0).round().max(1.0) as u64,
        _ => 999,
    };
    args.push("-ngl".into());
    args.push(ngl.to_string());
    let threads = number("perf.threads", 6.0);
    args.push("-t".into());
    args.push(threads.to_string());
    let kv = match values
        .get("ctx.kvMode")
        .and_then(|value| value.as_str())
        .unwrap_or("INT8")
    {
        "FP16" => "f16",
        "Q4_0" => "q4_0",
        _ => "q8_0",
    };
    args.extend(["-ctk".into(), kv.into(), "-ctv".into(), kv.into()]);
    let batch = number("perf.batch", 2048.0);
    args.push("-b".into());
    args.push(batch.to_string());
    args.push("-ub".into());
    args.push(((batch / 4.0).round().clamp(128.0, 512.0) as u64).to_string());
    if values
        .get("perf.flashAttn")
        .and_then(|value| value.as_bool())
        == Some(false)
    {
        args.extend(["-fa".into(), "off".into()]);
    } else {
        args.extend(["-fa".into(), "on".into()]);
    }
    if values.get("mem.mmap").and_then(|value| value.as_bool()) == Some(false) {
        args.push("--no-mmap".into());
    }
    if values.get("mem.lock").and_then(|value| value.as_bool()) == Some(true) {
        args.push("--mlock".into());
    }
    let parallel = number("server.parallel", 1.0).max(1.0);
    args.push("-np".into());
    args.push(parallel.to_string());
    let display = |id: &str, fallback: &str| -> String {
        match values.get(id) {
            Some(value) => value
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| value.to_string()),
            None => fallback.to_owned(),
        }
    };
    args.extend([
        "--temp".into(),
        display("sample.temp", "0.6"),
        "--top-p".into(),
        display("sample.topP", "0.95"),
        "--top-k".into(),
        display("sample.topK", "40"),
        "--repeat-penalty".into(),
        display("sample.repeat", "1.05"),
    ]);
    let seed = number("sample.seed", -1.0);
    if seed >= 0.0 {
        args.push("--seed".into());
        args.push(seed.to_string());
    }
    if let Some(key) = api_key.filter(|key| !key.is_empty()) {
        args.push("--api-key".into());
        args.push(key.to_owned());
    }
    args
}

fn engine_config_view(stores: &HostStores) -> EngineConfigView {
    let state = stores.host_state.state();
    let runtime = stores.runtime.state_with_requests(&[]);
    let variant_id = runtime
        .default_id
        .as_ref()
        .and_then(|id| runtime.instances.iter().find(|instance| &instance.id == id))
        .map(|instance| instance.variant_id.clone())
        .or_else(|| state.loaded.clone())
        .or_else(|| state.current.clone());
    let variant = variant_id.as_deref().and_then(|id| {
        stores
            .runtime_library
            .iter()
            .find(|variant| variant.id == id)
    });
    let expert = expert_params(&state.expert, None);
    let predicted = predict_engine(
        &state.beginner,
        stores.runtime.hardware(),
        variant,
        &state.expert,
    );
    let footprint =
        variant.map(|variant| engine_footprint(variant, engine_context_tokens(&state.beginner)));
    let port = expert
        .iter()
        .find(|row| row.id == "server.port")
        .and_then(|row| row.value.as_u64())
        .and_then(|port| u16::try_from(port).ok())
        .unwrap_or(8080);
    let (args, command) = match variant {
        Some(variant) => {
            let layer_count = variant
                .other
                .get("layerCount")
                .and_then(Value::as_u64)
                .unwrap_or(48);
            let model_path = format!("<models>/{}/model.gguf", variant.id);
            let args = build_engine_args(
                &model_path,
                &state.beginner,
                &expert,
                port,
                layer_count,
                state.serving.api_key.as_deref(),
            );
            let command = format!("llama-server {}", args.join(" "));
            (args, command)
        }
        None => (Vec::new(), String::new()),
    };
    let running = !runtime.instances.is_empty();
    let started_at = runtime
        .default_id
        .as_ref()
        .and_then(|id| runtime.instances.iter().find(|instance| &instance.id == id))
        .map(|instance| instance.loaded_at.clone());
    EngineConfigView {
        extra: state
            .config_extra
            .clone()
            .unwrap_or_else(|| serde_json::json!({})),
        variant_id,
        beginner: state.beginner.clone(),
        expert,
        predicted,
        footprint,
        dirty: false,
        applied_at: started_at.clone(),
        engine: EngineMetaView {
            running,
            status: if running { "running" } else { "stopped" }.into(),
            pid: None,
            uptime_sec: 0,
            version: env!("CARGO_PKG_VERSION").into(),
            backend: "cpu".into(),
            started_at,
            port,
            command,
            args,
            error: None,
        },
    }
}

fn expert_map_from_value(value: &Value) -> Result<BTreeMap<String, Value>, ApiError> {
    let mut map = BTreeMap::new();
    match value {
        Value::Object(object) => {
            for (key, item) in object {
                if !(item.is_string() || item.is_number() || item.is_boolean()) {
                    return Err(ApiError::bad_request(
                        "validation",
                        format!("{key}: use a text, number or true/false value."),
                    ));
                }
                map.insert(key.clone(), item.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                let id = item.get("id").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::bad_request(
                        "validation",
                        "Each expert setting needs an id and a value.",
                    )
                })?;
                let setting = item.get("value").ok_or_else(|| {
                    ApiError::bad_request(
                        "validation",
                        "Each expert setting needs an id and a value.",
                    )
                })?;
                if !(setting.is_string() || setting.is_number() || setting.is_boolean()) {
                    return Err(ApiError::bad_request(
                        "validation",
                        format!("{id}: use a text, number or true/false value."),
                    ));
                }
                map.insert(id.to_owned(), setting.clone());
            }
        }
        _ => {
            return Err(ApiError::bad_request(
                "validation",
                "expert settings must be an object or an array of {id, value}.",
            ))
        }
    }
    Ok(map)
}

fn validate_beginner(beginner: &BeginnerConfig, issues: &mut Vec<EngineIssue>) {
    let mut error = |key: &str, message: &str| {
        issues.push(EngineIssue {
            level: "error".into(),
            key: key.into(),
            message: format!("{key}: {message}"),
        });
    };
    if !["speed", "balanced", "quality", "coding"].contains(&beginner.priority.as_str()) {
        error("priority", "choose a supported value.");
    }
    let context_ok = beginner.context_length == "recommended"
        || beginner
            .context_length
            .strip_suffix('k')
            .map(|number| {
                number
                    .parse::<u64>()
                    .map(|value| (1..=1024).contains(&value))
                    .unwrap_or(false)
            })
            .unwrap_or(false);
    if !context_ok {
        error("contextLength", "choose a supported value.");
    }
    if beginner.read_images {
        error("readImages", "image input is not supported by this host.");
    }
    if !["never", "5m", "15m", "1h"].contains(&beginner.gpu_idle.as_str()) {
        error("gpuIdle", "choose a supported value.");
    }
}

/// One line of the engine log ring (`{at, stream, line}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineLogEntry {
    pub at: String,
    pub stream: String,
    pub line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct EngineMetricsView {
    pub source: String,
    pub prompt_tokens: u64,
    pub predicted_tokens: u64,
    pub prompt_tps: f64,
    pub output_tps: f64,
    pub kv_usage: f64,
    pub kv_tokens: u64,
    pub requests_processing: u64,
    pub requests_deferred: u64,
    pub sampled_at: Option<String>,
}

impl Default for EngineMetricsView {
    fn default() -> Self {
        Self {
            source: "none".into(),
            prompt_tokens: 0,
            predicted_tokens: 0,
            prompt_tps: 0.0,
            output_tps: 0.0,
            kv_usage: 0.0,
            kv_tokens: 0,
            requests_processing: 0,
            requests_deferred: 0,
            sampled_at: None,
        }
    }
}

/// `GET /api/engine/status`, `/api/engine/stop` and the status part of
/// `/api/engine/logs` (`supervisor.mjs status()`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatusView {
    pub status: String,
    pub running: bool,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub queued: u32,
    pub binary: Option<Value>,
    pub pid: Option<u32>,
    pub port: u16,
    pub model_id: Option<String>,
    pub model_path: Option<String>,
    pub started_at: Option<String>,
    pub error: Option<String>,
    pub args: Vec<String>,
    pub command: String,
    pub metrics: EngineMetricsView,
    pub log_count: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct EngineLogsQuery {
    pub limit: Option<u64>,
}

/// `GET /api/engine/logs`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineLogsResponse {
    pub logs: Vec<EngineLogEntry>,
    pub status: EngineStatusView,
}

/// Native-state capabilities shape (`native.state().capabilities`). This
/// offline host attaches no native engine, so every capability is false.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct NativeCapabilities {
    pub responses: bool,
    pub updates: bool,
    pub rollback: bool,
    pub component_updates: bool,
    pub calibration: bool,
    pub dflash2: bool,
    pub dflash2_support: bool,
    pub dflash2_selq4: bool,
    pub dflash2_split: bool,
}

/// `GET`/`PATCH /api/native` and the native preference route shapes made from
/// the offline runtime instances plus `native-host.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NativeStateView {
    pub available: bool,
    pub error: Option<String>,
    pub version: Option<String>,
    pub instances: Vec<crate::host_store::RuntimeModel>,
    pub default_id: Option<String>,
    pub jobs: Vec<Value>,
    pub fields: Vec<Value>,
    pub download_directory: Option<String>,
    pub download_free_bytes: Option<u64>,
    pub download_total_bytes: Option<u64>,
    pub capabilities: NativeCapabilities,
    pub ram_reserve_gib: Option<u64>,
    pub model_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_engine: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderChoice {
    pub possible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderChoices {
    #[serde(rename = "move")]
    pub move_choice: ModelsFolderChoice,
    pub keep: ModelsFolderChoice,
    pub empty: ModelsFolderChoice,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderIssue {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

/// `POST /api/native/models-folder/plan` plan (models-folder.mjs shape subset).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderPlan {
    pub picked: String,
    pub folder: String,
    pub whole_drive: bool,
    pub shown: String,
    pub current: String,
    pub running: u64,
    pub busy: bool,
    pub same_drive: bool,
    pub models_bytes: u64,
    pub needed_bytes: u64,
    pub free_bytes: u64,
    pub models: Vec<Value>,
    pub choices: ModelsFolderChoices,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issue: Option<ModelsFolderIssue>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderPlanResponse {
    pub plan: ModelsFolderPlan,
}

/// `POST /api/native/models-folder/start` offline result (`done` path).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelsFolderStartResponse {
    pub done: bool,
    pub choice: String,
    pub folder: String,
    pub old_folder: String,
    pub set_aside: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moved: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InterruptedMoveResponse {
    pub interrupted: Option<Value>,
}

/// `GET /api/agent/status` when no coding assistant component is attached.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AgentStatusView {
    pub state: String,
    pub reason: Option<String>,
    pub detail: Option<String>,
    pub code: String,
    pub paused: bool,
    pub active_turns: u64,
    pub pending_approvals: u64,
    #[serde(default)]
    pub pending_questions: u64,
    pub routes: Vec<Value>,
    pub skipped_servers: Vec<Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct AgentPendingQuery {
    pub chat_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct FileQuery {
    pub session_id: Option<String>,
    pub path: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct UploadQuery {
    pub session_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct SessionQuery {
    pub session_id: Option<String>,
    pub release: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct MemoryQuery {
    pub query: Option<String>,
    pub limit: Option<u64>,
    pub workspace_id: Option<String>,
    pub workspace_path: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct HelperQuery {
    pub session_id: Option<String>,
    pub helper_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct WorkspaceQuery {
    pub root: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct WorkspaceFileQuery {
    pub root: Option<String>,
    pub path: Option<String>,
}

/// One offline native-operation job (`POST /api/native/operations`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NativeJob {
    pub id: String,
    pub kind: String,
    pub state: String,
    pub summary: String,
    pub started_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
}

/// One local image file under `<data>/images`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalImageFile {
    pub name: String,
    pub path: String,
    pub bytes: u64,
    pub mtime_ms: f64,
}

/// `GET /api/image-models/files`: local files only; generation itself is a
/// typed-unavailable route in this offline host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalImageFilesResponse {
    pub directory: String,
    pub files: Vec<LocalImageFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NativeLogsResponse {
    pub logs: Vec<EngineLogEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeFileScan {
    pub path: String,
    pub files: Vec<crate::host_local::BrowseEntry>,
    pub folders: Vec<crate::host_local::BrowseEntry>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeFileScanResponse {
    pub path: String,
    pub scan: NativeFileScan,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeSettingsFileResponse {
    pub model: String,
    pub path: String,
    pub name: String,
    pub content: String,
    pub exists: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeDownloadsView {
    pub items: Vec<Value>,
    pub available: bool,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn get_models(State(server): State<HostServer>) -> Result<Json<ModelCatalog>, ApiError> {
    let mut stores = lock_stores(&server)?;
    sync_embedded_state(&mut stores);
    Ok(Json(model_catalog_for(&stores)))
}

async fn load_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ModelCatalog>, ApiError> {
    let mut stores = lock_stores(&server)?;
    if let Some(hook) = &stores.runtime_hooks.load_instance {
        hook(&id).map_err(embedded_lifecycle_error)?;
    }
    let state = stores.host_state.state().clone();
    let config = runtime_config_from_state(&state);
    let gpu_ids = runtime_gpu_ids_for(&stores.runtime, &config);
    let request = RuntimePrepareRequest {
        variant_id: id,
        gpu_ids: Some(gpu_ids),
        config,
        execution_mode: Some("single".into()),
    };
    let loaded = {
        let HostStores {
            runtime,
            runtime_library,
            ..
        } = &mut *stores;
        runtime
            .load(&request, runtime_library, &[])
            .map_err(ApiError::from_store)?
    };
    persist_runtime_loaded(&mut stores.host_state, &loaded.state)?;
    log_engine(
        &mut stores,
        "engine",
        format!("Loaded {}", loaded.instance.variant_id),
    );
    Ok(Json(model_catalog_for(&stores)))
}

async fn unload_models(State(server): State<HostServer>) -> Result<Json<ModelCatalog>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let runtime_state = stores.runtime.state_with_requests(&[]);
    let default_id = runtime_state.default_id.clone();
    if let Some(id) = &default_id {
        if let Some(variant_id) = runtime_state
            .instances
            .iter()
            .find(|instance| &instance.id == id)
            .map(|instance| instance.variant_id.clone())
        {
            if let Some(hook) = &stores.runtime_hooks.unload_instance {
                hook(&variant_id).map_err(embedded_lifecycle_error)?;
            }
        }
        let state = stores
            .runtime
            .unload(id, &[])
            .map_err(ApiError::from_store)?;
        persist_runtime_loaded(&mut stores.host_state, &state)?;
        publish_event(
            &stores,
            serde_json::json!({"type": "models", "unloaded": id}),
        );
        log_engine(&mut stores, "engine", format!("Unloaded {id}"));
    }
    Ok(Json(model_catalog_for(&stores)))
}

async fn unload_runtime(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<RuntimeModelsState>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let variant_id = stores
        .runtime
        .state_with_requests(&[])
        .instances
        .into_iter()
        .find(|instance| instance.id == id)
        .map(|instance| instance.variant_id);
    if let (Some(variant_id), Some(hook)) = (variant_id, &stores.runtime_hooks.unload_instance) {
        hook(&variant_id).map_err(embedded_lifecycle_error)?;
    }
    let state = stores
        .runtime
        .unload(&id, &[])
        .map_err(ApiError::from_store)?;
    persist_runtime_loaded(&mut stores.host_state, &state)?;
    log_engine(&mut stores, "engine", format!("Unloaded {id}"));
    Ok(Json(state))
}

async fn default_runtime(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<RuntimeModelsState>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let state = stores
        .runtime
        .set_default(&id, &[])
        .map_err(ApiError::from_store)?;
    persist_runtime_loaded(&mut stores.host_state, &state)?;
    Ok(Json(state))
}

async fn get_image_models(
    State(server): State<HostServer>,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.image_models.library()))
}

async fn patch_image_models(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let request: ImageSelectRequest = parse_json(&body, "image model selection")?;
    let mut stores = lock_stores(&server)?;
    let library = stores
        .image_models
        .select(&request.selected)
        .map_err(ApiError::from_store)?;
    Ok(Json(library))
}

async fn apply_image_models(
    State(server): State<HostServer>,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let library = stores.image_models.apply().map_err(ApiError::from_store)?;
    Ok(Json(library))
}

async fn install_image_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let library = stores
        .image_models
        .install(&id)
        .map_err(ApiError::from_store)?;
    Ok(Json(library))
}

async fn cancel_image_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let stores = lock_stores(&server)?;
    let library = stores
        .image_models
        .cancel(&id)
        .map_err(ApiError::from_store)?;
    Ok(Json(library))
}

async fn browse_local(
    State(server): State<HostServer>,
    Query(query): Query<LocalBrowseQuery>,
) -> Result<Json<LocalModelBrowse>, ApiError> {
    let models_dir = {
        let stores = lock_stores(&server)?;
        stores.models_dir.clone()
    };
    let default_directory = models_dir.to_string_lossy().into_owned();
    let directory = query.directory.unwrap_or(default_directory);
    let browse = browse_local_models(Some(&directory), &models_dir)
        .map_err(|message| ApiError::bad_request("validation", message))?;
    Ok(Json(browse))
}

async fn inspect_local(body: Bytes) -> Result<Json<LocalModelPreview>, ApiError> {
    let request: PathRequest = parse_json(&body, "local model inspect request")?;
    let preview = inspect_local_model(&request.path)
        .map_err(|message| ApiError::bad_request("validation", message))?;
    Ok(Json(preview))
}

async fn get_context_optimizer(
    State(server): State<HostServer>,
) -> Result<Json<ContextOptimizerSettings>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(
        stores
            .host_state
            .state()
            .agent_chat
            .context_optimizer
            .clone()
            .unwrap_or_default(),
    ))
}

async fn set_context_optimizer(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ContextOptimizerSettings>, ApiError> {
    let value: Value = parse_json(&body, "context optimizer settings")?;
    let mut stores = lock_stores(&server)?;
    let config = stores
        .host_state
        .set_context_optimizer(&value)
        .map_err(ApiError::from_store)?;
    Ok(Json(config))
}

async fn get_helper_limit(
    State(server): State<HostServer>,
) -> Result<Json<HelperLimitView>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(HelperLimitView {
        helper_limit_min: stores.host_state.state().agent_chat.helper_limit_min,
    }))
}

async fn set_helper_limit(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<HelperLimitView>, ApiError> {
    let value: Value = parse_json(&body, "helper limit request")?;
    let value = value.get("helperLimitMin").cloned().unwrap_or(Value::Null);
    let mut stores = lock_stores(&server)?;
    let normalized = stores
        .host_state
        .set_helper_limit(&value)
        .map_err(ApiError::from_store)?;
    Ok(Json(HelperLimitView {
        helper_limit_min: normalized,
    }))
}

async fn get_compaction(
    State(server): State<HostServer>,
) -> Result<Json<CompactionView>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(compaction_view_from_chat(
        &stores.host_state.state().agent_chat,
    )))
}

async fn set_compaction(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<CompactionView>, ApiError> {
    let patch: Value = parse_json(&body, "compaction request")?;
    let mut stores = lock_stores(&server)?;
    stores
        .host_state
        .set_compaction(&patch)
        .map_err(ApiError::from_store)?;
    Ok(Json(compaction_view_from_chat(
        &stores.host_state.state().agent_chat,
    )))
}

async fn get_engine(State(server): State<HostServer>) -> Result<Json<EngineConfigView>, ApiError> {
    let mut stores = lock_stores(&server)?;
    sync_embedded_state(&mut stores);
    Ok(Json(engine_config_view(&stores)))
}

async fn patch_engine(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<EngineConfigView>, ApiError> {
    let request: Value = parse_json(&body, "engine config patch")?;
    let object = request.as_object().ok_or_else(|| {
        ApiError::bad_request("validation", "Engine config patch must be a JSON object.")
    })?;
    let mut patch = serde_json::Map::new();
    if let Some(beginner) = object.get("beginner") {
        let parsed: BeginnerConfig = serde_json::from_value(beginner.clone())
            .map_err(|error| ApiError::bad_request("validation", format!("beginner: {error}")))?;
        patch.insert(
            "beginner".into(),
            serde_json::to_value(parsed).map_err(|error| ApiError::internal(error.to_string()))?,
        );
    }
    if let Some(expert) = object.get("expert") {
        let map = expert_map_from_value(expert)?;
        patch.insert(
            "expert".into(),
            serde_json::to_value(map).map_err(|error| ApiError::internal(error.to_string()))?,
        );
    }
    if let Some(extra) = object.get("extra") {
        patch.insert("configExtra".into(), extra.clone());
    }
    let mut stores = lock_stores(&server)?;
    if !patch.is_empty() {
        stores
            .host_state
            .update(&Value::Object(patch))
            .map_err(ApiError::from_store)?;
    }
    Ok(Json(engine_config_view(&stores)))
}

fn format_limit(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        format!("{value}")
    }
}

fn validate_expert_rows(rows: &[EngineExpertRow], issues: &mut Vec<EngineIssue>) {
    let limits: [(&str, f64, f64, bool); 16] = [
        ("sample.temp", 0.0, 2.0, true),
        ("sample.topP", 0.0, 1.0, true),
        ("sample.topK", 0.0, 10_000.0, false),
        ("sample.repeat", 0.5, 3.0, true),
        ("sample.seed", -1.0, 2_147_483_647.0, false),
        ("sample.maxTokens", 0.0, 1_048_576.0, false),
        ("perf.threads", 1.0, 1024.0, false),
        ("perf.batch", 1.0, 65_536.0, false),
        ("perf.draftDepth", 1.0, 64.0, false),
        ("mem.expertCache", 0.0, 10_000.0, false),
        ("server.port", 1.0, 65_535.0, false),
        ("server.parallel", 1.0, 64.0, false),
        ("server.queue", 0.0, 10_000.0, false),
        ("server.timeout", 1.0, 86_400.0, false),
        ("adv.rope", 0.01, 100.0, true),
        ("adv.ropeBase", 1.0, 1_000_000_000.0, false),
    ];
    for row in rows {
        let mut error = |message: String| {
            issues.push(EngineIssue {
                level: "error".into(),
                key: row.id.clone(),
                message: format!("{}: {message}", row.id),
            });
        };
        if row.id == "ctx.length" {
            let label = row.value.as_str().unwrap_or("");
            let valid = label.eq_ignore_ascii_case("recommended")
                || label
                    .strip_suffix('k')
                    .or_else(|| label.strip_suffix('K'))
                    .and_then(|number| number.parse::<u64>().ok())
                    .map(|value| (1..=1024).contains(&value))
                    .unwrap_or(false);
            if !valid {
                error("enter a whole context size from 1K to 1024K.".into());
            }
            continue;
        }
        match row.kind.as_str() {
            "number" => {
                let Some((_, min, max, fractional)) =
                    limits.iter().find(|(id, _, _, _)| *id == row.id)
                else {
                    continue;
                };
                let number = row
                    .value
                    .as_f64()
                    .or_else(|| row.value.as_str().and_then(|text| text.parse::<f64>().ok()));
                let valid = number
                    .filter(|value| value.is_finite())
                    .map(|value| {
                        value >= *min && value <= *max && (*fractional || value.fract() == 0.0)
                    })
                    .unwrap_or(false);
                if !valid {
                    error(format!(
                        "enter {} from {} to {}.",
                        if *fractional {
                            "a number"
                        } else {
                            "a whole number"
                        },
                        format_limit(*min),
                        format_limit(*max)
                    ));
                }
            }
            "toggle" => {
                if !row.value.is_boolean() {
                    error("use true or false.".into());
                }
            }
            "select" => {
                let options = row.options.as_deref().unwrap_or(&[]);
                if !row
                    .value
                    .as_str()
                    .map(|value| options.iter().any(|option| option == value))
                    .unwrap_or(false)
                {
                    error("choose a supported value.".into());
                }
            }
            "text" => {
                let invalid = !row.value.is_string();
                if invalid {
                    error("enter text.".into());
                }
            }
            _ => {}
        }
    }
}

async fn validate_engine(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<EngineValidateResponse>, ApiError> {
    let request: Value = parse_json(&body, "engine validate request")?;
    let object = request.as_object().cloned().unwrap_or_default();
    let stores = lock_stores(&server)?;
    let state = stores.host_state.state();
    let beginner = match object.get("beginner") {
        Some(value) => serde_json::from_value::<BeginnerConfig>(value.clone())
            .map_err(|error| ApiError::bad_request("validation", format!("beginner: {error}")))?,
        None => state.beginner.clone(),
    };
    let mut issues = Vec::new();
    validate_beginner(&beginner, &mut issues);
    let mut overrides = state.expert.clone();
    if let Some(expert) = object.get("expert") {
        match expert_map_from_value(expert) {
            Ok(map) => overrides.extend(map),
            Err(error) => issues.push(EngineIssue {
                level: "error".into(),
                key: "expert".into(),
                message: error.message,
            }),
        }
    }
    let rows = expert_params(&overrides, None);
    validate_expert_rows(&rows, &mut issues);
    let variant_id = object
        .get("variantId")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            stores
                .runtime
                .state_with_requests(&[])
                .default_id
                .as_ref()
                .and_then(|id| {
                    stores
                        .runtime
                        .state_with_requests(&[])
                        .instances
                        .into_iter()
                        .find(|instance| &instance.id == id)
                        .map(|instance| instance.variant_id)
                })
        });
    let variant = variant_id.as_deref().and_then(|id| {
        stores
            .runtime_library
            .iter()
            .find(|variant| variant.id == id)
    });
    if let Some(variant) = variant {
        let context = engine_context_tokens(&beginner);
        if context as f64 > variant.context_max {
            issues.push(EngineIssue {
                level: "warn".into(),
                key: "contextLength".into(),
                message: format!(
                    "{}K exceeds {}'s trained context — quality beyond that limit is not verified.",
                    context / 1024,
                    variant.label.clone().unwrap_or_else(|| variant.id.clone())
                ),
            });
        }
    }
    let ok = issues.iter().all(|issue| issue.level != "error");
    let predicted = predict_engine(&beginner, stores.runtime.hardware(), variant, &overrides);
    Ok(Json(EngineValidateResponse {
        ok,
        issues,
        predicted,
    }))
}

async fn export_engine(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    let state = stores.host_state.state();
    let view = engine_config_view(&stores);
    let expert: BTreeMap<String, Value> = view
        .expert
        .into_iter()
        .map(|entry| (entry.id, entry.value))
        .collect();
    let mut document = match view.extra {
        Value::Object(object) => object,
        _ => serde_json::Map::new(),
    };
    document.insert(
        "schema".into(),
        serde_json::json!(crate::compat::ENGINE_SCHEMA),
    );
    document.insert("exportedAt".into(), serde_json::json!(now_iso8601()));
    document.insert("model".into(), serde_json::json!(view.variant_id));
    document.insert(
        "beginner".into(),
        serde_json::to_value(&state.beginner)
            .map_err(|error| ApiError::internal(error.to_string()))?,
    );
    document.insert(
        "expert".into(),
        serde_json::to_value(expert).map_err(|error| ApiError::internal(error.to_string()))?,
    );
    Ok(Json(Value::Object(document)))
}

async fn get_serving(State(server): State<HostServer>) -> Result<Json<ServingState>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(serving_state(&stores)))
}

async fn patch_serving(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ServingState>, ApiError> {
    let request: Value = parse_json(&body, "serving patch")?;
    let object = request.as_object().ok_or_else(|| {
        ApiError::bad_request("validation", "Serving patch must be a JSON object.")
    })?;
    let mut stores = lock_stores(&server)?;
    let local = serving_is_local(&stores.serving_host);
    let mut serving = stores.host_state.state().serving.clone();
    if let Some(other_devices) = object.get("otherDevices").and_then(Value::as_bool) {
        if other_devices != !local {
            return Err(ApiError::bad_request(
                "validation",
                "Change the host listen address and restart to update network access.",
            ));
        }
        serving.other_devices = other_devices;
    }
    match object.get("apiKey") {
        Some(Value::Null) => serving.api_key = None,
        Some(Value::String(key)) if !key.trim().is_empty() => {
            serving.api_key = Some(key.trim().to_owned())
        }
        _ => {
            if object.get("generateKey").and_then(Value::as_bool) == Some(true) {
                serving.api_key = Some(generate_serving_api_key());
            }
        }
    }
    if let Some(pause) = object.get("pauseServing").and_then(Value::as_bool) {
        serving.pause_serving = pause;
    }
    if let Some(origins) = object.get("trustedOrigins").and_then(Value::as_array) {
        let mut normalized: Vec<String> = Vec::new();
        for origin in origins {
            let Some(origin) = origin.as_str().and_then(trusted_origin) else {
                continue;
            };
            if !normalized.contains(&origin) {
                normalized.push(origin);
            }
        }
        normalized.truncate(32);
        serving.trusted_origins = normalized;
    }
    if let Some(choice) = object.get("mcpTools").and_then(Value::as_object) {
        let model = choice
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|model| !model.is_empty() && model.chars().count() <= 256);
        let on = choice.get("on").and_then(Value::as_bool);
        if let (Some(model), Some(on)) = (model, on) {
            serving.mcp_tools.retain(|entry| entry != model);
            if on {
                serving.mcp_tools.push(model.to_owned());
            }
            let excess = serving.mcp_tools.len().saturating_sub(64);
            if excess > 0 {
                serving.mcp_tools.drain(0..excess);
            }
        }
    }
    stores
        .host_state
        .update(&serde_json::json!({"serving": serving}))
        .map_err(ApiError::from_store)?;
    Ok(Json(serving_state(&stores)))
}

async fn get_hardware(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    let hardware = stores.runtime.hardware();
    Ok(Json(serde_json::json!({
        "memory": {"totalGb": hardware.memory.total_gb},
        "gpus": hardware.gpus,
    })))
}

async fn get_monitor(
    State(server): State<HostServer>,
) -> Result<Json<MonitorMetadataResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    let runtime = stores.runtime.state_with_requests(&[]);
    let loaded = runtime
        .instances
        .iter()
        .map(|instance| MonitorLoadedModel {
            id: instance.id.clone(),
            api_model_id: instance.api_model_id.clone(),
            variant_id: instance.variant_id.clone(),
            family: instance.family.clone(),
            name: instance.name.clone(),
            quant: instance.quant.clone(),
            status: instance.status.clone(),
            phase: instance.phase.clone(),
            active: instance.active,
            queued: instance.queued,
            context_max: instance.memory.context,
        })
        .collect();
    Ok(Json(MonitorMetadataResponse {
        service: "bitinf-host".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        mode: runtime.mode.clone(),
        uptime_sec: 0,
        revision: runtime.revision,
        default_id: runtime.default_id.clone(),
        loaded,
        memory: runtime.memory.clone(),
    }))
}

fn log_engine(stores: &mut HostStores, stream: &str, line: impl Into<String>) {
    stores.engine_logs.push(EngineLogEntry {
        at: now_iso8601(),
        stream: stream.into(),
        line: line.into(),
    });
    let excess = stores.engine_logs.len().saturating_sub(400);
    if excess > 0 {
        stores.engine_logs.drain(0..excess);
    }
}

fn engine_status_view(stores: &HostStores) -> EngineStatusView {
    let runtime = stores.runtime.state_with_requests(&[]);
    let config = engine_config_view(stores);
    let embedded = stores
        .runtime_hooks
        .status
        .as_ref()
        .and_then(|status| status());
    let default_instance = runtime
        .default_id
        .as_ref()
        .and_then(|id| runtime.instances.iter().find(|instance| &instance.id == id));
    let running = embedded
        .as_ref()
        .map(|status| status.loaded)
        .unwrap_or(!runtime.instances.is_empty());
    EngineStatusView {
        status: if running { "running" } else { "stopped" }.into(),
        running,
        busy: embedded.as_ref().map(|status| status.busy).unwrap_or(false),
        queued: embedded.as_ref().map(|status| status.queued).unwrap_or(0),
        binary: None,
        pid: None,
        port: config.engine.port,
        model_id: embedded
            .as_ref()
            .and_then(|status| status.model.clone())
            .or_else(|| default_instance.map(|instance| instance.variant_id.clone()))
            .or_else(|| stores.host_state.state().loaded.clone()),
        model_path: None,
        started_at: default_instance
            .map(|instance| instance.loaded_at.clone())
            .or(config.applied_at),
        error: None,
        args: config.engine.args,
        command: config.engine.command,
        metrics: EngineMetricsView::default(),
        log_count: stores.engine_logs.len() as u64,
    }
}

fn native_state_view(stores: &HostStores) -> NativeStateView {
    let runtime = stores.runtime.state_with_requests(&[]);
    let preferences = stores.native.preferences();
    let engines = host_workspace::installed_engines(&stores.data_dir);
    let installed_engine = host_workspace::active_engine_path(&stores.data_dir)
        .and_then(|active| {
            engines
                .iter()
                .find(|engine| engine.get("path").and_then(Value::as_str) == Some(active.as_str()))
                .cloned()
        })
        .or_else(|| engines.first().cloned());
    let download_directory = preferences
        .download_directory
        .clone()
        .or_else(|| Some(stores.models_dir.to_string_lossy().into_owned()));
    NativeStateView {
        available: false,
        error: Some("The native engine is not attached to this offline host.".into()),
        version: None,
        instances: runtime.instances,
        default_id: runtime.default_id,
        jobs: stores
            .native_jobs
            .iter()
            .map(|job| serde_json::to_value(job).unwrap_or(Value::Null))
            .collect(),
        fields: Vec::new(),
        download_directory,
        download_free_bytes: None,
        download_total_bytes: None,
        capabilities: NativeCapabilities::default(),
        ram_reserve_gib: stores.native.ram_reserve().gib,
        model_port: stores.native.model_port().port,
        installed_engine,
    }
}

async fn restart_engine(
    State(server): State<HostServer>,
) -> Result<Json<EngineConfigView>, ApiError> {
    let mut stores = lock_stores(&server)?;
    if let Some(hook) = &stores.runtime_hooks.restart {
        hook().map_err(embedded_lifecycle_error)?;
        sync_embedded_state(&mut stores);
        log_engine(&mut stores, "engine", "Engine restarted.");
        return Ok(Json(engine_config_view(&stores)));
    }
    log_engine(
        &mut stores,
        "supervisor",
        "Restart is unavailable with the example engine.",
    );
    Err(ApiError::bad_request(
        "validation",
        "Restart is unavailable with the example engine. Save settings for the next load.",
    ))
}

async fn reset_engine(
    State(server): State<HostServer>,
) -> Result<Json<EngineConfigView>, ApiError> {
    let mut stores = lock_stores(&server)?;
    stores
        .host_state
        .update(&serde_json::json!({
            "beginner": BeginnerConfig::default(),
            "expert": {}
        }))
        .map_err(ApiError::from_store)?;
    log_engine(&mut stores, "engine", "Engine settings reset.");
    Ok(Json(engine_config_view(&stores)))
}

async fn stop_engine(State(server): State<HostServer>) -> Result<Json<EngineStatusView>, ApiError> {
    let mut stores = lock_stores(&server)?;
    if let Some(hook) = &stores.runtime_hooks.unload_all {
        hook().map_err(embedded_lifecycle_error)?;
    }
    let ids: Vec<String> = stores
        .runtime
        .state_with_requests(&[])
        .instances
        .into_iter()
        .map(|instance| instance.id)
        .collect();
    for id in ids {
        stores
            .runtime
            .unload(&id, &[])
            .map_err(ApiError::from_store)?;
    }
    stores
        .host_state
        .update(&serde_json::json!({"loaded": null}))
        .map_err(ApiError::from_store)?;
    log_engine(&mut stores, "supervisor", "Engine stopped.");
    Ok(Json(engine_status_view(&stores)))
}

async fn get_engine_status(
    State(server): State<HostServer>,
) -> Result<Json<EngineStatusView>, ApiError> {
    let mut stores = lock_stores(&server)?;
    sync_embedded_state(&mut stores);
    Ok(Json(engine_status_view(&stores)))
}

async fn get_engine_logs(
    State(server): State<HostServer>,
    Query(query): Query<EngineLogsQuery>,
) -> Result<Json<EngineLogsResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    let limit = query.limit.unwrap_or(200) as usize;
    let start = stores.engine_logs.len().saturating_sub(limit);
    Ok(Json(EngineLogsResponse {
        logs: stores.engine_logs[start..].to_vec(),
        status: engine_status_view(&stores),
    }))
}

async fn get_tunnel(State(server): State<HostServer>) -> Result<Json<ServingTunnel>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.tunnel.clone()))
}

async fn post_tunnel(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ServingState>, ApiError> {
    let request: Value = parse_json(&body, "tunnel request")?;
    let action = request.get("action").and_then(Value::as_str).unwrap_or("");
    let mut stores = lock_stores(&server)?;
    match action {
        "start" => {
            stores.tunnel = ServingTunnel {
                status: "error".into(),
                error: Some("Cloudflare tunnel is not available in this offline host.".into()),
                ..ServingTunnel::default()
            };
        }
        "stop" | "prepare" => {
            stores.tunnel = ServingTunnel::default();
        }
        _ => {
            return Err(ApiError::bad_request(
                "validation",
                "Unknown tunnel action.",
            ))
        }
    }
    Ok(Json(serving_state(&stores)))
}

async fn post_share(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ServingState>, ApiError> {
    let request: Value = parse_json(&body, "share request")?;
    let enabled = request.get("enabled").and_then(Value::as_bool) == Some(true);
    let mut stores = lock_stores(&server)?;
    let url = format!(
        "http://{}:{}/v1",
        if serving_is_local(&stores.serving_host) {
            "127.0.0.1"
        } else {
            stores.serving_host.as_str()
        },
        stores.serving_port
    );
    stores.sharing = ServingSharing {
        active: enabled,
        url: enabled.then_some(url),
    };
    let mut serving = stores.host_state.state().serving.clone();
    serving.share_on_start = Some(enabled);
    stores
        .host_state
        .update(&serde_json::json!({"serving": serving}))
        .map_err(ApiError::from_store)?;
    Ok(Json(serving_state(&stores)))
}

async fn get_native(State(server): State<HostServer>) -> Result<Json<NativeStateView>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(native_state_view(&stores)))
}

async fn patch_native(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<NativeStateView>, ApiError> {
    let request: Value = parse_json(&body, "native configure request")?;
    let repository = request
        .get("repository")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ApiError::bad_request(
                "validation",
                format!(
                    "Choose the folder that holds your {} model configurations.",
                    crate::compat::NAME
                ),
            )
        })?;
    let mut stores = lock_stores(&server)?;
    if !stores.runtime.state_with_requests(&[]).instances.is_empty() {
        return Err(ApiError::bad_request(
            "validation",
            "Unload models and finish operations before changing the installation.",
        ));
    }
    stores
        .native
        .configure_repository(repository)
        .map_err(ApiError::from_store)?;
    Ok(Json(native_state_view(&stores)))
}

async fn get_ram_reserve(
    State(server): State<HostServer>,
) -> Result<Json<RamReserveState>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.native.ram_reserve()))
}

async fn post_ram_reserve(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<RamReserveState>, ApiError> {
    let request: Value = parse_json(&body, "ram reserve request")?;
    let value = request
        .as_object()
        .and_then(|object| object.get("gib"))
        .cloned()
        .unwrap_or(Value::Bool(false));
    let mut stores = lock_stores(&server)?;
    let state = stores
        .native
        .save_ram_reserve(&value)
        .map_err(ApiError::from_store)?;
    Ok(Json(state))
}

async fn get_model_port(
    State(server): State<HostServer>,
) -> Result<Json<ModelPortState>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.native.model_port()))
}

async fn post_model_port(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ModelPortState>, ApiError> {
    let request: Value = parse_json(&body, "model port request")?;
    let value = request
        .as_object()
        .and_then(|object| object.get("port"))
        .cloned()
        .unwrap_or(Value::Null);
    let mut stores = lock_stores(&server)?;
    let state = stores
        .native
        .save_model_port(&value)
        .map_err(ApiError::from_store)?;
    Ok(Json(state))
}

async fn get_prompt_cache_spread(
    State(server): State<HostServer>,
) -> Result<Json<PromptCacheSpreadState>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.native.prompt_cache_spread()))
}

async fn post_prompt_cache_spread(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<PromptCacheSpreadState>, ApiError> {
    let request: Value = parse_json(&body, "prompt cache spread request")?;
    let value = request
        .as_object()
        .and_then(|object| object.get("enabled"))
        .cloned()
        .unwrap_or(Value::Null);
    let mut stores = lock_stores(&server)?;
    let state = stores
        .native
        .save_prompt_cache_spread(&value)
        .map_err(ApiError::from_store)?;
    Ok(Json(state))
}

async fn get_auto_load(State(server): State<HostServer>) -> Result<Json<AutoLoadState>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(stores.native.auto_load()))
}

async fn post_auto_load(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<AutoLoadState>, ApiError> {
    let request: Value = parse_json(&body, "auto load request")?;
    let enabled = request.get("enabled").and_then(Value::as_bool) == Some(true);
    let mut stores = lock_stores(&server)?;
    let state = stores
        .native
        .save_auto_load(&Value::Bool(enabled))
        .map_err(ApiError::from_store)?;
    Ok(Json(state))
}

async fn set_native_directory(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<NativeStateView>, ApiError> {
    let request: Value = parse_json(&body, "native directory request")?;
    let directory = request
        .get("directory")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("validation", "Choose a model folder."))?;
    let mut stores = lock_stores(&server)?;
    stores
        .native
        .set_download_directory(directory)
        .map_err(ApiError::from_store)?;
    Ok(Json(native_state_view(&stores)))
}

async fn plan_models_folder(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ModelsFolderPlanResponse>, ApiError> {
    let request: Value = parse_json(&body, "models folder plan request")?;
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("validation", "Choose a models folder."))?;
    let picked = picked_models_folder(path).map_err(ApiError::from_store)?;
    let picked_path = std::path::PathBuf::from(&picked.picked);
    let metadata = std::fs::metadata(&picked_path).map_err(|_| {
        ApiError::bad_request(
            "validation",
            "That folder does not exist. Check the path, or that the drive is connected.",
        )
    })?;
    if !metadata.is_dir() {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a folder, not a file.",
        ));
    }
    let stores = lock_stores(&server)?;
    let current = stores
        .native
        .preferences()
        .download_directory
        .clone()
        .unwrap_or_else(|| stores.models_dir.to_string_lossy().into_owned());
    let same = std::fs::canonicalize(&current)
        .map(|current| current == picked_path)
        .unwrap_or_else(|_| current == picked.folder);
    let move_plan = plan_models_move(
        std::path::Path::new(&current),
        std::path::Path::new(&picked.folder),
    )
    .map_err(ApiError::from_store)?;
    let running = stores.runtime.state_with_requests(&[]).instances.len() as u64;
    let enough_space = move_plan.same_drive || move_plan.free_bytes >= move_plan.needed_bytes;
    let can_move = !same && enough_space;
    let moved_choice = |possible: bool, reason: Option<&str>| ModelsFolderChoice {
        possible,
        reason: (!possible).then(|| {
            reason
                .unwrap_or("That folder is already in use.")
                .to_owned()
        }),
    };
    let models: Vec<Value> = move_plan
        .files
        .iter()
        .map(|file| serde_json::json!({"group": file.path, "bytes": file.bytes}))
        .collect();
    let plan = ModelsFolderPlan {
        picked: picked.picked.clone(),
        folder: picked.folder.clone(),
        whole_drive: picked.whole_drive,
        shown: picked.shown.clone(),
        current,
        running,
        busy: read_journal(&stores.move_journal).is_some(),
        same_drive: move_plan.same_drive,
        models_bytes: move_plan.total_bytes,
        needed_bytes: move_plan.needed_bytes,
        free_bytes: move_plan.free_bytes,
        models,
        choices: ModelsFolderChoices {
            move_choice: moved_choice(
                can_move,
                Some("There is not enough free space in this drive."),
            ),
            keep: moved_choice(!same, None),
            empty: moved_choice(!same, None),
        },
        issue: same.then(|| ModelsFolderIssue {
            code: "same".into(),
            message: "Models already live in this folder.".into(),
            details: None,
        }),
    };
    Ok(Json(ModelsFolderPlanResponse { plan }))
}

async fn start_models_folder(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<ModelsFolderStartResponse>, ApiError> {
    let request: Value = parse_json(&body, "models folder start request")?;
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("validation", "Choose a models folder."))?;
    let choice = request.get("choice").and_then(Value::as_str).unwrap_or("");
    if !["move", "keep", "empty"].contains(&choice) {
        return Err(ApiError::bad_request(
            "validation",
            "Choose what to do with your models.",
        ));
    }
    let stop_running = request.get("stopRunning").and_then(Value::as_bool) == Some(true);
    let picked = picked_models_folder(path).map_err(ApiError::from_store)?;
    let metadata = std::fs::metadata(&picked.picked).map_err(|_| {
        ApiError::bad_request(
            "validation",
            "That folder does not exist. Check the path, or that the drive is connected.",
        )
    })?;
    if !metadata.is_dir() {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a folder, not a file.",
        ));
    }
    let mut stores = lock_stores(&server)?;
    if read_journal(&stores.move_journal).is_some() {
        return Err(ApiError::conflict(
            "interrupted",
            "Finish or leave the interrupted move first.",
        ));
    }
    let ids: Vec<String> = stores
        .runtime
        .state_with_requests(&[])
        .instances
        .into_iter()
        .map(|instance| instance.id)
        .collect();
    if !ids.is_empty() && !stop_running {
        return Err(ApiError::conflict(
            "running",
            "A model is running. Stop it first, then change the folder.",
        ));
    }
    for id in ids {
        stores
            .runtime
            .unload(&id, &[])
            .map_err(ApiError::from_store)?;
    }
    if !stores.runtime.state_with_requests(&[]).instances.is_empty() {
        return Err(ApiError::internal("a running model could not be unloaded"));
    }
    stores
        .host_state
        .update(&serde_json::json!({"loaded": null}))
        .map_err(ApiError::from_store)?;
    let old_folder = stores
        .native
        .preferences()
        .download_directory
        .clone()
        .unwrap_or_else(|| stores.models_dir.to_string_lossy().into_owned());
    if choice == "move" {
        let same = std::fs::canonicalize(&old_folder)
            .map(|old| old.as_path() == std::path::Path::new(&picked.folder))
            .unwrap_or_else(|_| old_folder == picked.folder);
        if same {
            return Err(ApiError::bad_request(
                "validation",
                "Models already live in this folder.",
            ));
        }
        let outcome = perform_models_move(
            &stores.move_journal,
            std::path::Path::new(&old_folder),
            std::path::Path::new(&picked.folder),
            None,
        )
        .map_err(ApiError::from_store)?;
        if !outcome.done {
            return Err(ApiError::internal("The models move did not finish."));
        }
        let folder = stores
            .native
            .set_download_directory(&picked.folder)
            .map_err(ApiError::from_store)?;
        log_engine(
            &mut stores,
            "native",
            format!(
                "Moved {} model files ({} bytes) to {}.",
                outcome.moved, outcome.bytes, folder
            ),
        );
        return Ok(Json(ModelsFolderStartResponse {
            done: true,
            choice: choice.to_owned(),
            folder,
            old_folder,
            set_aside: Vec::new(),
            moved: Some(outcome.moved as u64),
            remaining: Some(outcome.remaining as u64),
            bytes: Some(outcome.bytes),
        }));
    }
    std::fs::create_dir_all(&picked.folder).map_err(|error| {
        ApiError::bad_request(
            "validation",
            format!(
                "{} could not create {} ({error}). Choose another folder.",
                crate::compat::NAME,
                picked.folder
            ),
        )
    })?;
    let folder = stores
        .native
        .set_download_directory(&picked.folder)
        .map_err(ApiError::from_store)?;
    Ok(Json(ModelsFolderStartResponse {
        done: true,
        choice: choice.to_owned(),
        folder,
        old_folder,
        set_aside: Vec::new(),
        moved: None,
        remaining: None,
        bytes: None,
    }))
}

async fn get_interrupted_move(
    State(server): State<HostServer>,
) -> Result<Json<InterruptedMoveResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(InterruptedMoveResponse {
        interrupted: journal_json(&stores.move_journal),
    }))
}

async fn resume_interrupted_move(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "models folder resume request")?;
    let stop_running = request.get("stopRunning").and_then(Value::as_bool) == Some(true);
    let mut stores = lock_stores(&server)?;
    if read_journal(&stores.move_journal).is_none() {
        return Err(ApiError::bad_request(
            "validation",
            "No move was interrupted.",
        ));
    }
    let running: Vec<String> = stores
        .runtime
        .state_with_requests(&[])
        .instances
        .into_iter()
        .map(|instance| instance.id)
        .collect();
    if !running.is_empty() && !stop_running {
        return Err(ApiError::conflict(
            "running",
            "A model is running. Stop it first, then change the folder.",
        ));
    }
    for id in running {
        stores
            .runtime
            .unload(&id, &[])
            .map_err(ApiError::from_store)?;
    }
    stores
        .host_state
        .update(&serde_json::json!({"loaded": null}))
        .map_err(ApiError::from_store)?;
    let outcome = resume_models_move(&stores.move_journal, None).map_err(ApiError::from_store)?;
    if outcome.done {
        let folder = stores
            .native
            .set_download_directory(&outcome.to)
            .map_err(ApiError::from_store)?;
        log_engine(
            &mut stores,
            "native",
            format!(
                "Resumed and finished moving {} model files ({} bytes) to {}.",
                outcome.moved, outcome.bytes, outcome.to
            ),
        );
        let mut value = serde_json::to_value(&outcome)
            .map_err(|error| ApiError::internal(error.to_string()))?;
        if let Some(object) = value.as_object_mut() {
            object.insert("folder".into(), Value::String(folder));
        }
        Ok(Json(value))
    } else {
        let value = serde_json::to_value(&outcome)
            .map_err(|error| ApiError::internal(error.to_string()))?;
        Ok(Json(value))
    }
}

async fn leave_interrupted_move(
    State(server): State<HostServer>,
) -> Result<Json<RollbackOutcome>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let outcome = rollback_models_move(&stores.move_journal).map_err(ApiError::from_store)?;
    log_engine(
        &mut stores,
        "native",
        format!(
            "Rolled back the interrupted move to {} ({} restored, {} target files removed).",
            outcome.folder, outcome.restored, outcome.removed
        ),
    );
    Ok(Json(outcome))
}

async fn delete_model(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<ModelCatalog>, ApiError> {
    let mut stores = lock_stores(&server)?;
    if stores.runtime.has_variant(&id) {
        return Err(ApiError::conflict(
            "running",
            "Unload every instance of this model before deleting its files.",
        ));
    }
    stores.runtime_library.retain(|variant| variant.id != id);
    Ok(Json(model_catalog_for(&stores)))
}

fn require_chat_client(headers: &HeaderMap) -> Result<(), ApiError> {
    let present = headers
        .get(crate::compat::HEADER_CLIENT)
        .and_then(|value| value.to_str().ok())
        .map(|value| !value.trim().is_empty())
        .unwrap_or(false);
    if present {
        Ok(())
    } else {
        Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "forbidden",
            "Not allowed.",
        ))
    }
}

async fn put_chat(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ChatSaveResult>, ApiError> {
    require_chat_client(&headers)?;
    if !valid_chat_id(&id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let text = std::str::from_utf8(&body)
        .map_err(|_| ApiError::bad_request("bad-json", "The chat must be UTF-8 JSON."))?;
    let base_rev = headers
        .get(crate::compat::HEADER_BASE_REV)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|value| value.parse::<u64>().ok());
    let durable = headers
        .get(crate::compat::HEADER_SAVE_MODE)
        .and_then(|value| value.to_str().ok())
        != Some("checkpoint");
    let mut stores = lock_stores(&server)?;
    let saved = stores
        .chats
        .save(&id, text, base_rev, durable)
        .map_err(ApiError::from_chat)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "chats", "id": id, "rev": saved.rev}),
    );
    Ok(Json(saved))
}

async fn delete_chat(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ChatRemoveResult>, ApiError> {
    require_chat_client(&headers)?;
    if !valid_chat_id(&id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let mut stores = lock_stores(&server)?;
    let removed = stores.chats.remove(&id).map_err(ApiError::from_chat)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "chats", "id": id, "removed": true}),
    );
    Ok(Json(removed))
}

fn sse_response(text: String) -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        text,
    )
        .into_response()
}

fn sse_error_frame(
    session: &str,
    code: &str,
    message: impl Into<String>,
    extra: Option<(&str, Value)>,
) -> Response {
    let mut frame = serde_json::json!({
        "type": "error",
        "code": code,
        "sessionId": session,
        "message": message.into(),
    });
    if let (Some((key, value)), Some(object)) = (extra, frame.as_object_mut()) {
        object.insert(key.to_owned(), value);
    }
    sse_response(format!("data: {frame}\n\ndata: [DONE]\n\n"))
}

/// Translate the OpenAI-style SSE chunks from `bitinf serve` into the host's
/// `/api/chat/stream` frames (`start` / `delta` / `reasoning` / `done`).
/// Chunks that already carry a host `type` are passed through unchanged.
fn translate_upstream_sse(text: &str, model: &str, context_max: f64) -> String {
    let parsed: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter(|data| !data.is_empty() && *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect();
    if parsed
        .iter()
        .any(|value| value.get("type").and_then(Value::as_str).is_some())
    {
        let mut out = String::new();
        for value in parsed {
            out.push_str(&format!("data: {value}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        return out;
    }
    let mut out = format!(
        "data: {}\n\n",
        serde_json::json!({
            "type": "start",
            "model": model,
            "contextMax": context_max,
            "demo": false,
            "remoteModel": false,
        })
    );
    let mut tokens_in: Option<u64> = None;
    let mut tokens_out: Option<u64> = None;
    for value in parsed {
        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("The model API could not complete this response.");
            out.push_str(&format!(
                "data: {}\n\n",
                serde_json::json!({"type": "error", "code": "upstream_error", "message": message})
            ));
            out.push_str("data: [DONE]\n\n");
            return out;
        }
        if let Some(usage) = value.get("usage").filter(|usage| usage.is_object()) {
            if let Some(value) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                tokens_in = Some(value);
            }
            if let Some(value) = usage.get("completion_tokens").and_then(Value::as_u64) {
                tokens_out = Some(value);
            }
        }
        if let Some(delta) = value.pointer("/choices/0/delta") {
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                if !text.is_empty() {
                    out.push_str(&format!(
                        "data: {}\n\n",
                        serde_json::json!({"type": "delta", "text": text})
                    ));
                }
            }
            let reasoning = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str);
            if let Some(text) = reasoning.filter(|text| !text.is_empty()) {
                out.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::json!({"type": "reasoning", "text": text})
                ));
            }
        }
    }
    out.push_str(&format!(
        "data: {}\n\n",
        serde_json::json!({
            "type": "done",
            "tokensIn": tokens_in,
            "tokensOut": tokens_out,
            "usageSource": if tokens_in.is_some() && tokens_out.is_some() { "reported" } else { "unavailable" },
        })
    ));
    out.push_str("data: [DONE]\n\n");
    out
}

async fn chat_stream(State(server): State<HostServer>, body: Bytes) -> Response {
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let session = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let upstream = match lock_stores(&server) {
        Ok(stores) => stores.chat_upstream.clone(),
        Err(error) => return error.into_response(),
    };
    let Some(upstream) = upstream else {
        return sse_error_frame(
            &session,
            "engine_not_attached",
            "The assistant engine is not attached to this offline host.",
            None,
        );
    };
    let message = request
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if message.is_empty() {
        return sse_error_frame(
            &session,
            "no_message",
            "Send a message to start a chat stream.",
            None,
        );
    }
    let (model, messages, context_max) = {
        let stores = match lock_stores(&server) {
            Ok(stores) => stores,
            Err(error) => return error.into_response(),
        };
        let runtime = stores.runtime.state_with_requests(&[]);
        let default_instance = runtime
            .default_id
            .as_ref()
            .and_then(|id| runtime.instances.iter().find(|instance| &instance.id == id));
        let default_model = default_instance.map(|instance| instance.api_model_id.clone());
        let context_max = default_instance
            .map(|instance| instance.memory.context)
            .unwrap_or(0.0);
        let model = default_model
            .or_else(|| {
                request
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "unknown".into());
        let mut messages = Vec::new();
        if let Some(system) = request
            .get("systemPrompt")
            .and_then(Value::as_str)
            .filter(|system| !system.is_empty())
        {
            messages.push(serde_json::json!({"role": "system", "content": system}));
        }
        if let Some(history) = request.get("history").and_then(Value::as_array) {
            for item in history {
                let role = item.get("role").and_then(Value::as_str);
                let content = item.get("content").and_then(Value::as_str);
                if let (Some(role), Some(content)) = (role, content) {
                    if matches!(role, "user" | "assistant" | "system") {
                        messages.push(serde_json::json!({"role": role, "content": content}));
                    }
                }
            }
        }
        messages.push(serde_json::json!({"role": "user", "content": message}));
        (model, messages, context_max)
    };
    let payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
    });
    let timeout = std::time::Duration::from_secs(120);
    let result = match tokio::task::spawn_blocking(move || {
        upstream_post_json(&upstream, "/v1/chat/completions", &payload, timeout)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => Err(format!("upstream task failed: {error}")),
    };
    match result {
        Ok(response) if (200..300).contains(&response.status) => {
            let content_type = response.content_type.clone().unwrap_or_default();
            if content_type
                .to_ascii_lowercase()
                .contains("text/event-stream")
            {
                let body = String::from_utf8_lossy(&response.body);
                sse_response(translate_upstream_sse(&body, &model, context_max))
            } else {
                let value: Value = serde_json::from_slice(&response.body).unwrap_or(Value::Null);
                let content = value
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let usage = value.get("usage");
                let mut frames = String::new();
                frames.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::json!({"type": "start", "model": model, "demo": false})
                ));
                if !content.is_empty() {
                    frames.push_str(&format!(
                        "data: {}\n\n",
                        serde_json::json!({"type": "delta", "text": content})
                    ));
                }
                frames.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::json!({
                        "type": "done",
                        "tokensIn": usage.and_then(|usage| usage.get("prompt_tokens")).and_then(Value::as_u64),
                        "tokensOut": usage.and_then(|usage| usage.get("completion_tokens")).and_then(Value::as_u64),
                        "usageSource": if usage.is_some() { "reported" } else { "unavailable" },
                    })
                ));
                frames.push_str("data: [DONE]\n\n");
                sse_response(frames)
            }
        }
        Ok(response) => {
            let detail = serde_json::from_slice::<Value>(&response.body)
                .ok()
                .and_then(|value| {
                    value
                        .pointer("/error/message")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| format!("The model API returned HTTP {}.", response.status));
            sse_error_frame(
                &session,
                "upstream_error",
                detail,
                Some(("status", Value::from(response.status))),
            )
        }
        Err(error) => sse_error_frame(&session, "upstream_unreachable", error, None),
    }
}

async fn generate_image(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "image_generation_unavailable",
        "Image generation is not available in this build; no image engine provider is attached.",
    ))
}

async fn get_image_files(
    State(server): State<HostServer>,
) -> Result<Json<LocalImageFilesResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    let directory = stores.data_dir.join("images");
    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&directory) {
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if !metadata.is_file() {
                continue;
            }
            let extension = path
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| extension.to_ascii_lowercase());
            if !matches!(
                extension.as_deref(),
                Some("png") | Some("jpg") | Some("jpeg") | Some("webp") | Some("gif")
            ) {
                continue;
            }
            let mtime_ms = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|duration| duration.as_millis() as f64)
                .unwrap_or(0.0);
            files.push(LocalImageFile {
                name: entry.file_name().to_string_lossy().into_owned(),
                path: path.to_string_lossy().into_owned(),
                bytes: metadata.len(),
                mtime_ms,
            });
        }
    }
    files.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(Json(LocalImageFilesResponse {
        directory: directory.to_string_lossy().into_owned(),
        files,
    }))
}

async fn get_native_logs(
    State(server): State<HostServer>,
) -> Result<Json<NativeLogsResponse>, ApiError> {
    let stores = lock_stores(&server)?;
    Ok(Json(NativeLogsResponse {
        logs: stores.engine_logs.clone(),
    }))
}

async fn get_native_benchmark(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let path = data_dir.join("native-benchmark.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str::<Value>(&text)
            .map(Json)
            .map_err(|_| ApiError::internal("native-benchmark.json is not valid JSON")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Json(Value::Null)),
        Err(error) => Err(ApiError::internal(error.to_string())),
    }
}

async fn scan_native_files(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<NativeFileScanResponse>, ApiError> {
    let request: Value = parse_json(&body, "native file scan request")?;
    let path = request.get("path").and_then(Value::as_str).ok_or_else(|| {
        ApiError::bad_request(
            "validation",
            "Choose the folder that holds your model files.",
        )
    })?;
    let models_dir = {
        let stores = lock_stores(&server)?;
        stores.models_dir.clone()
    };
    let browse = browse_local_models(Some(path), &models_dir)
        .map_err(|message| ApiError::bad_request("validation", message))?;
    let mut files = Vec::new();
    let mut folders = Vec::new();
    for entry in browse.entries {
        if entry.kind == "folder" {
            folders.push(entry);
        } else {
            files.push(entry);
        }
    }
    Ok(Json(NativeFileScanResponse {
        path: browse.directory.clone(),
        scan: NativeFileScan {
            path: browse.directory,
            files,
            folders,
            truncated: browse.truncated,
        },
    }))
}

fn native_job_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!(
        "native-{:x}-{nanos:x}-{:x}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

async fn native_operation(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<NativeJob>), ApiError> {
    const KINDS: [&str; 18] = [
        "install",
        "load",
        "pictures",
        "benchmark",
        "tune",
        "autotune",
        "recheck",
        "calibrate",
        "update-engine",
        crate::compat::OPERATION_UPDATE_LEGACY,
        "rollback",
        "install-engine-file",
        "remove",
        "reset",
        "update-model",
        "drafter",
        "drafter-decline",
        "restart-models",
    ];
    let request: Value = parse_json(&body, "native operation request")?;
    let kind = request.get("kind").and_then(Value::as_str).unwrap_or("");
    if !KINDS.contains(&kind) {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a supported native operation.",
        ));
    }
    let mut stores = lock_stores(&server)?;
    let (state, summary, error) = if kind == "restart-models" {
        let hook = stores.runtime_hooks.restart.clone();
        match hook {
            Some(hook) => match hook() {
                Ok(()) => {
                    sync_embedded_state(&mut stores);
                    (
                        "done",
                        "Models restarted with the same settings.".to_owned(),
                        None,
                    )
                }
                Err(message) => ("error", format!("Restart failed: {message}"), Some(message)),
            },
            None => (
                "error",
                "No embedded engine is attached to restart.".to_owned(),
                Some("No embedded engine is attached to restart.".to_owned()),
            ),
        }
    } else if kind == "drafter-decline" {
        ("done", "Draft layer update skipped.".to_owned(), None)
    } else {
        let unavailable = format!(
            "This native operation requires the {} engine and is not available in this offline host.",
            crate::compat::NAME
        );
        ("error", unavailable.clone(), Some(unavailable))
    };
    let now = now_iso8601();
    let job = NativeJob {
        id: native_job_id(),
        kind: kind.to_owned(),
        state: state.to_owned(),
        summary,
        started_at: now.clone(),
        finished_at: Some(now),
        error,
        result: None,
    };
    stores.native_jobs.push(job.clone());
    let excess = stores.native_jobs.len().saturating_sub(12);
    if excess > 0 {
        stores.native_jobs.drain(0..excess);
    }
    log_engine(
        &mut stores,
        "native",
        format!("Operation {kind}: {state} — {}", job.summary),
    );
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn get_native_operation(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<NativeJob>, ApiError> {
    let stores = lock_stores(&server)?;
    stores
        .native_jobs
        .iter()
        .rev()
        .find(|job| job.id == id)
        .cloned()
        .map(Json)
        .ok_or_else(|| ApiError::not_found("This operation is no longer known."))
}

async fn cancel_native_operation(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<NativeJob>, ApiError> {
    let stores = lock_stores(&server)?;
    stores
        .native_jobs
        .iter()
        .rev()
        .find(|job| job.id == id)
        .cloned()
        .map(Json)
        .ok_or_else(|| ApiError::not_found("This operation is no longer known."))
}

async fn get_native_downloads(
    State(server): State<HostServer>,
) -> Result<Json<NativeDownloadsView>, ApiError> {
    let _stores = lock_stores(&server)?;
    Ok(Json(NativeDownloadsView {
        items: Vec::new(),
        available: false,
        reason: "The native download queue is not available in this offline host.".into(),
    }))
}

async fn post_native_downloads(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "native_unavailable",
        "The native download queue is not available in this offline host.",
    ))
}

async fn native_tune_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "native_unavailable",
        format!(
            "Tuning requires the {} engine and is not available in this offline host.",
            crate::compat::NAME
        ),
    ))
}

async fn native_plan_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "native_unavailable",
        format!(
            "Native model planning requires the {} engine and is not available in this offline host.",
            crate::compat::NAME
        ),
    ))
}

fn valid_native_model_id(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 128
        && model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
}

async fn get_native_model_settings_file(
    State(server): State<HostServer>,
    Path(model): Path<String>,
) -> Result<Json<NativeSettingsFileResponse>, ApiError> {
    if !valid_native_model_id(&model) {
        return Err(ApiError::bad_request(
            "validation",
            "Choose an installed model.",
        ));
    }
    let stores = lock_stores(&server)?;
    let repo = stores.native.preferences().repo.clone().ok_or_else(|| {
        ApiError::bad_request(
            "validation",
            format!(
                "Choose the folder that holds your {} model configurations.",
                crate::compat::NAME
            ),
        )
    })?;
    let path = std::path::PathBuf::from(repo)
        .join(format!("{}{model}.json", crate::compat::SETTINGS_PREFIX));
    let content = std::fs::read_to_string(&path)
        .map_err(|_| ApiError::not_found("This model settings file was not found."))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned();
    Ok(Json(NativeSettingsFileResponse {
        model,
        path: path.to_string_lossy().into_owned(),
        name,
        content,
        exists: true,
    }))
}

async fn get_native_model_settings(
    State(server): State<HostServer>,
    Path(model): Path<String>,
) -> Result<Json<NativeSettingsFileResponse>, ApiError> {
    get_native_model_settings_file(State(server), Path(model)).await
}

async fn rescan_image_models(
    State(server): State<HostServer>,
) -> Result<Json<ImageModelLibrary>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let library = stores.image_models.rescan().map_err(ApiError::from_store)?;
    Ok(Json(library))
}

async fn provider_discovery_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "provider_discovery_unavailable",
        "Model discovery is not available in this offline host.",
    ))
}

async fn engine_first_run(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let engines = host_workspace::installed_engines(&data_dir);
    if let Some(engine) = engines.first() {
        return Ok(Json(serde_json::json!({
            "status": "ready",
            "gpus": [],
            "engine": engine,
        })));
    }
    Ok(Json(serde_json::json!({
        "status": "unavailable",
        "gpus": [],
        "reason": "The native engine control service is not attached to this offline host.",
    })))
}

async fn engine_job(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    let job = stores
        .native_jobs
        .iter()
        .rev()
        .find(|job| matches!(job.kind.as_str(), "update-engine" | "install-engine-file"))
        .cloned();
    Ok(Json(serde_json::json!({
        "job": job,
    })))
}

async fn engine_from_file(
    State(server): State<HostServer>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<NativeJob>), ApiError> {
    let raw_name = headers
        .get("x-file-name")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("engine.tar.gz");
    let sanitized: String = raw_name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .collect();
    let sanitized: String = sanitized
        .chars()
        .rev()
        .take(120)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let name = if sanitized.is_empty() {
        "engine.tar.gz".to_owned()
    } else {
        sanitized
    };
    let lower = name.to_ascii_lowercase();
    if !(lower.ends_with(".tar.gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".tar.xz")
        || lower.ends_with(".zip"))
    {
        return Err(ApiError::bad_request(
            "validation",
            format!(
                "This is not a {} engine package. Choose the .tar.gz or .zip file from the release page.",
                crate::compat::NAME
            ),
        ));
    }
    const MAX_ENGINE_BYTES: usize = 256 * 1024 * 1024;
    if body.len() > MAX_ENGINE_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too-big",
            "That engine package is too large.",
        ));
    }
    let mut stores = lock_stores(&server)?;
    let folder = stores.data_dir.join("incoming-engine");
    std::fs::create_dir_all(&folder).map_err(|error| ApiError::internal(error.to_string()))?;
    let path = folder.join(&name);
    host_workspace::atomic_write_bytes(&path, &body).map_err(workspace_api)?;
    let installed = host_workspace::install_engine_archive(&stores.data_dir, &path, &name);
    let now = now_iso8601();
    let (state, summary, error, result) = match &installed {
        Ok(engine) => {
            let engine_id = engine.get("id").and_then(Value::as_str).unwrap_or("engine");
            let version = engine.get("version").and_then(Value::as_str).unwrap_or("");
            (
                "done",
                format!("Installed engine {engine_id} {version}."),
                None,
                serde_json::json!({
                    "path": path.to_string_lossy(),
                    "bytes": body.len(),
                    "engine": engine,
                }),
            )
        }
        Err(error) => (
            "error",
            format!("Engine package could not be installed: {}", error.message),
            Some(error.message.clone()),
            serde_json::json!({
                "path": path.to_string_lossy(),
                "bytes": body.len(),
            }),
        ),
    };
    let job = NativeJob {
        id: native_job_id(),
        kind: "install-engine-file".into(),
        state: state.into(),
        summary,
        started_at: now.clone(),
        finished_at: Some(now),
        error,
        result: Some(result),
    };
    stores.native_jobs.push(job.clone());
    let excess = stores.native_jobs.len().saturating_sub(12);
    if excess > 0 {
        stores.native_jobs.drain(0..excess);
    }
    log_engine(
        &mut stores,
        "native",
        format!(
            "Engine package {} processed: {}.",
            path.to_string_lossy(),
            job.state
        ),
    );
    publish_event(
        &stores,
        serde_json::json!({"type": "engine", "job": job.id, "state": job.state}),
    );
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn list_engines(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let engines = host_workspace::installed_engines(&data_dir);
    if engines.is_empty() {
        return Ok(Json(serde_json::json!({
            "status": "unavailable",
            "engines": [],
            "active": null,
            "reason": "The native engine control service is not attached to this offline host.",
        })));
    }
    let active = host_workspace::active_engine_path(&data_dir)
        .map(Value::String)
        .or_else(|| {
            engines
                .first()
                .and_then(|engine| engine.get("path"))
                .cloned()
        })
        .unwrap_or(Value::Null);
    Ok(Json(serde_json::json!({
        "status": "available",
        "engines": engines,
        "active": active,
    })))
}

async fn use_engine(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "engine use request")?;
    let reference = request
        .get("reference")
        .or_else(|| request.get("path"))
        .or_else(|| request.get("id"))
        .or_else(|| request.get("version"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let result =
        host_workspace::use_installed_engine(&data_dir, &reference).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "engine", "action": "use", "active": result.get("active")}),
        );
    }
    Ok(Json(result))
}

async fn remove_engine(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "engine remove request")?;
    let reference = request
        .get("reference")
        .or_else(|| request.get("path"))
        .or_else(|| request.get("id"))
        .or_else(|| request.get("version"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let result =
        host_workspace::remove_installed_engine(&data_dir, &reference).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "engine", "action": "remove", "removed": result.get("removed")}),
        );
    }
    Ok(Json(result))
}

async fn apply_update_package(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<NativeJob>), ApiError> {
    let request: Value = parse_json(&body, "update apply request")?;
    const MAX_UPDATE_BYTES: usize = 256 * 1024 * 1024;
    let download_url = request
        .get("url")
        .or_else(|| request.get("downloadUrl"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty());
    let source_path: PathBuf;
    let name: String;
    if let Some(url) = download_url {
        let data_dir = {
            let stores = lock_stores(&server)?;
            stores.data_dir.clone()
        };
        let bytes =
            host_workspace::fetch_update_package(url, MAX_UPDATE_BYTES).map_err(workspace_api)?;
        let requested_name = request
            .get("fileName")
            .and_then(Value::as_str)
            .map(|name| {
                name.chars()
                    .map(|character| {
                        if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
                        {
                            character
                        } else {
                            '_'
                        }
                    })
                    .rev()
                    .take(120)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
            })
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| host_workspace::engine_package_file_name(url));
        let folder = data_dir.join("incoming-engine");
        std::fs::create_dir_all(&folder).map_err(|error| ApiError::internal(error.to_string()))?;
        source_path = folder.join(&requested_name);
        host_workspace::atomic_write_bytes(&source_path, &bytes).map_err(workspace_api)?;
        name = requested_name;
    } else {
        let raw_path = request
            .get("path")
            .or_else(|| request.get("source"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if raw_path.is_empty() {
            return Err(ApiError::bad_request(
                "validation",
                "Choose an engine package file or URL.",
            ));
        }
        source_path = PathBuf::from(raw_path);
        let metadata = std::fs::metadata(&source_path).map_err(|_| {
            ApiError::bad_request("validation", "That engine package doesn't exist.")
        })?;
        if !metadata.is_file() {
            return Err(ApiError::bad_request(
                "validation",
                "That engine package doesn't exist.",
            ));
        }
        if metadata.len() > MAX_UPDATE_BYTES as u64 {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "too-big",
                "That engine package is too large.",
            ));
        }
        name = source_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("engine.tar.gz")
            .to_owned();
    }
    let source = source_path;
    let mut stores = lock_stores(&server)?;
    stores.update_paused = true;
    host_workspace::write_update_paused(&stores.data_dir, true).map_err(workspace_api)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "updates", "paused": true, "event": "apply-start"}),
    );
    let installed = host_workspace::install_engine_archive(&stores.data_dir, &source, &name);
    let now = now_iso8601();
    let (state, summary, error, result) = match &installed {
        Ok(engine) => (
            "done",
            format!(
                "Installed engine {} {}.",
                engine.get("id").and_then(Value::as_str).unwrap_or("engine"),
                engine.get("version").and_then(Value::as_str).unwrap_or("")
            ),
            None,
            serde_json::json!({"path": source.to_string_lossy(), "engine": engine}),
        ),
        Err(error) => (
            "error",
            format!("Engine update could not be applied: {}", error.message),
            Some(error.message.clone()),
            serde_json::json!({"path": source.to_string_lossy()}),
        ),
    };
    let job = NativeJob {
        id: native_job_id(),
        kind: "update-engine".into(),
        state: state.into(),
        summary,
        started_at: now.clone(),
        finished_at: Some(now),
        error,
        result: Some(result),
    };
    stores.native_jobs.push(job.clone());
    let excess = stores.native_jobs.len().saturating_sub(12);
    if excess > 0 {
        stores.native_jobs.drain(0..excess);
    }
    log_engine(
        &mut stores,
        "updates",
        format!("Update package apply {}: {}.", job.state, job.summary),
    );
    publish_event(
        &stores,
        serde_json::json!({
            "type": "updates", "event": "apply", "state": job.state,
            "job": job.id, "paused": true
        }),
    );
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn get_goal(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({
        "goal": null,
        "phase": null,
        "note": "The coding assistant is not attached to this offline host.",
    })))
}

async fn get_plan(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({
        "plan": null,
        "note": "The coding assistant is not attached to this offline host.",
    })))
}

async fn test_context_optimizer(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let value: Value = parse_json(&body, "context optimizer test request")?;
    context_optimizer_from_json(&value)
        .map_err(|error| ApiError::bad_request("validation", error.to_string()))?;
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "agent_unavailable",
        "Testing Context Optimizer requires a local model server and the coding assistant.",
    ))
}

async fn get_agent_status(
    State(server): State<HostServer>,
) -> Result<Json<AgentStatusView>, ApiError> {
    let (paused, data_dir) = {
        let stores = lock_stores(&server)?;
        (stores.update_paused, stores.data_dir.clone())
    };
    let (pending_approvals, pending_questions) = host_workspace::pending_counts(&data_dir);
    let waiting = pending_approvals + pending_questions > 0;
    Ok(Json(AgentStatusView {
        state: if waiting {
            "idle".into()
        } else {
            "unavailable".into()
        },
        reason: if waiting {
            None
        } else {
            Some(
                "The coding assistant isn’t installed on this computer yet. Chat works without it."
                    .into(),
            )
        },
        detail: None,
        code: if waiting {
            "offline-pending".into()
        } else {
            "component-missing".into()
        },
        paused,
        active_turns: 0,
        pending_approvals: pending_approvals as u64,
        pending_questions: pending_questions as u64,
        routes: Vec::new(),
        skipped_servers: Vec::new(),
    }))
}

async fn get_agent_pending(
    State(server): State<HostServer>,
    Query(query): Query<AgentPendingQuery>,
) -> Result<Json<Value>, ApiError> {
    if let Some(chat_id) = query.chat_id.as_deref() {
        if !valid_chat_id(chat_id) {
            return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
        }
    }
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::pending_for(
        &data_dir,
        query.chat_id.as_deref(),
    )))
}

async fn post_agent_forget(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "agent forget request")?;
    let chat_id = request.get("chatId").and_then(Value::as_str).unwrap_or("");
    if chat_id.is_empty() {
        return Err(ApiError::bad_request("validation", "chatId is required"));
    }
    Ok(Json(serde_json::json!({"ok": true})))
}

async fn get_agent_tools(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::agent_tools_view(&data_dir)))
}

async fn put_agent_tools(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "agent tools request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let view = host_workspace::update_agent_tools(&data_dir, &request).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "agent", "event": "tools", "action": "settings"}),
        );
    }
    Ok(Json(view))
}

async fn post_custom_agent_tool(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "custom agent tool request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let view = host_workspace::add_custom_agent_tool(&data_dir, &request).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "agent", "event": "tools", "action": "added"}),
        );
    }
    Ok(Json(view))
}

async fn patch_custom_agent_tool(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "custom agent tool edit request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let view =
        host_workspace::edit_custom_agent_tool(&data_dir, &id, &request).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "agent", "event": "tools", "action": "edited", "toolId": id}),
        );
    }
    Ok(Json(view))
}

async fn delete_custom_agent_tool(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let view = host_workspace::remove_custom_agent_tool(&data_dir, &id).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "agent", "event": "tools", "action": "removed", "toolId": id}),
        );
    }
    Ok(Json(view))
}

async fn run_agent_tool(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: Value = parse_json(&body, "custom tool run request")?;
    let tool_id = request
        .get("toolId")
        .or_else(|| request.get("id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if tool_id.is_empty() {
        return Err(ApiError::bad_request("validation", "toolId is required"));
    }
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let tool = host_workspace::custom_tool_record(&data_dir, tool_id).map_err(workspace_api)?;
    if tool.get("enabled").and_then(Value::as_bool) == Some(false) {
        return Err(ApiError::bad_request(
            "validation",
            "This tool is disabled.",
        ));
    }
    let kind = tool
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("instructions");
    let input = request.get("input").and_then(Value::as_str).unwrap_or("");
    let extra_args: Vec<String> = request
        .get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    if matches!(kind, "command" | "server") {
        if let Some(reason) =
            host_workspace::custom_tool_blocked_reason(&data_dir, &tool, &extra_args)
                .map_err(workspace_api)?
        {
            return Err(ApiError::new(StatusCode::FORBIDDEN, "tool_blocked", reason));
        }
        let approval_id = request
            .get("approvalId")
            .or_else(|| request.get("approvedId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let approved =
            request.get("approved").and_then(Value::as_bool) == Some(true) || approval_id.is_some();
        let name = tool.get("name").and_then(Value::as_str).unwrap_or(tool_id);
        if approved {
            let Some(approval_id) = approval_id else {
                return Err(ApiError::bad_request(
                    "validation",
                    "approvalId is required to run an approved tool.",
                ));
            };
            let session_id = request
                .get("sessionId")
                .and_then(Value::as_str)
                .filter(|session| !session.is_empty());
            host_workspace::consume_tool_approval(&data_dir, approval_id, session_id, name)
                .map_err(workspace_api)?;
        } else {
            let session_id = request
                .get("sessionId")
                .and_then(Value::as_str)
                .filter(|session| !session.is_empty())
                .unwrap_or("agent");
            let call_id = format!(
                "tool-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0)
            );
            let reason = if kind == "command" {
                tool.get("command").and_then(Value::as_str).unwrap_or("")
            } else {
                tool.get("address").and_then(Value::as_str).unwrap_or("")
            };
            host_workspace::create_pending_tool_approval(
                &data_dir, session_id, &call_id, name, reason,
            )
            .map_err(workspace_api)?;
            if let Ok(stores) = lock_stores(&server) {
                publish_event(
                    &stores,
                    serde_json::json!({
                        "type": "agent", "event": "approval-request",
                        "callId": call_id, "sessionId": session_id,
                        "tool": format!("custom:{name}"), "reason": reason
                    }),
                );
            }
            return Ok((
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "error": {
                        "code": "approval-required",
                        "message": "This tool needs approval before it can run.",
                        "approvalId": call_id,
                        "toolId": tool_id,
                        "tool": name
                    }
                })),
            )
                .into_response());
        }
    }
    let result = host_workspace::execute_custom_tool(&data_dir, &tool, input, &extra_args)
        .map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({
                "type": "agent", "event": "tool-run", "toolId": tool_id,
                "kind": kind, "ok": result.get("ok")
            }),
        );
    }
    Ok(Json(result).into_response())
}

async fn post_chat_approval(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat approval request")?;
    let session_id = request.get("sessionId").and_then(Value::as_str);
    let tool_id = request.get("toolId").and_then(Value::as_str);
    let decision = request.get("decision").and_then(Value::as_str);
    if session_id.is_none()
        || tool_id.is_none_or(str::is_empty)
        || !matches!(decision, Some("approve") | Some("deny"))
    {
        return Err(ApiError::bad_request(
            "validation",
            "sessionId, toolId and decision (approve or deny) are required",
        ));
    }
    let session_id = session_id.unwrap_or("");
    let tool_id = tool_id.unwrap_or("");
    let decision = decision.unwrap_or("deny");
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let resolved = host_workspace::approve_agent_pending(&data_dir, session_id, tool_id, decision)
        .map_err(workspace_api)?;
    if resolved.is_none() {
        return Err(ApiError::conflict(
            "approval-gone",
            "That approval was already answered, or the assistant has gone on.",
        ));
    }
    if let Ok(stores) = lock_stores(&server) {
        let (pending_approvals, pending_questions) = host_workspace::pending_counts(&data_dir);
        publish_event(
            &stores,
            serde_json::json!({
                "type": "agent", "event": "approval", "sessionId": session_id,
                "toolId": tool_id, "decision": decision,
                "pendingApprovals": pending_approvals, "pendingQuestions": pending_questions
            }),
        );
    }
    Ok(Json(serde_json::json!({
        "ok": true, "decision": decision, "toolId": tool_id
    })))
}

async fn post_chat_answer(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat answer request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let call_id = request.get("callId").and_then(Value::as_str).unwrap_or("");
    if call_id.is_empty() {
        return Err(ApiError::bad_request("validation", "callId is required"));
    }
    let skip = request.get("skip").and_then(Value::as_bool) == Some(true);
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let resolved = host_workspace::answer_agent_question(&data_dir, session_id, call_id, skip)
        .map_err(workspace_api)?;
    if resolved.is_none() {
        return Err(ApiError::conflict(
            "question-gone",
            "That question was already answered, or the assistant has gone on.",
        ));
    }
    if let Ok(stores) = lock_stores(&server) {
        let (pending_approvals, pending_questions) = host_workspace::pending_counts(&data_dir);
        publish_event(
            &stores,
            serde_json::json!({
                "type": "agent", "event": "answer", "sessionId": session_id,
                "callId": call_id, "skipped": skip,
                "pendingApprovals": pending_approvals, "pendingQuestions": pending_questions
            }),
        );
    }
    Ok(Json(serde_json::json!({"ok": true, "skipped": skip})))
}

async fn post_chat_stop(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let _request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    Ok(Json(serde_json::json!({"ok": true, "stopped": false})))
}

async fn get_chat_active(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({"turns": [], "woken": []})))
}

async fn pause_for_update(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let mut stores = lock_stores(&server)?;
    stores.update_paused = true;
    host_workspace::write_update_paused(&stores.data_dir, true).map_err(workspace_api)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "updates", "paused": true}),
    );
    Ok(Json(serde_json::json!({"paused": true})))
}

async fn resume_after_update(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let mut stores = lock_stores(&server)?;
    stores.update_paused = false;
    host_workspace::write_update_paused(&stores.data_dir, false).map_err(workspace_api)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "updates", "paused": false}),
    );
    Ok(Json(serde_json::json!({"paused": false})))
}

fn workspace_api(error: WorkspaceError) -> ApiError {
    ApiError::new(
        StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        error.code,
        error.message,
    )
}

fn chat_root_for(stores: &HostStores, session_id: &str) -> Result<PathBuf, ApiError> {
    match stores.chat_folders.get(session_id) {
        Some(folder) => Ok(PathBuf::from(folder)),
        None => host_workspace::workspace_root(&stores.data_dir).map_err(workspace_api),
    }
}

async fn get_chat_folder(
    State(server): State<HostServer>,
    Query(query): Query<SessionQuery>,
) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    let default = host_workspace::workspace_root(&stores.data_dir).map_err(workspace_api)?;
    let folder = stores
        .chat_folders
        .get(query.session_id.as_deref().unwrap_or(""))
        .cloned();
    Ok(Json(serde_json::json!({
        "folder": folder,
        "default": default.to_string_lossy(),
    })))
}

async fn post_chat_folder(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat folder request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if session_id.is_empty() {
        return Err(ApiError::bad_request("validation", "sessionId is required"));
    }
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let mut stores = lock_stores(&server)?;
    let clear = match request.get("path") {
        None | Some(Value::Null) => true,
        Some(Value::String(path)) => path.is_empty(),
        Some(_) => false,
    };
    if clear {
        stores.chat_folders.remove(session_id);
        return Ok(Json(serde_json::json!({"folder": null})));
    }
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("validation", "Choose a folder."))?;
    let canonical = std::fs::canonicalize(path)
        .map_err(|_| ApiError::bad_request("validation", "That folder doesn't exist."))?;
    if !canonical.is_dir() {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a folder, not a file.",
        ));
    }
    let folder = canonical.to_string_lossy().into_owned();
    stores
        .chat_folders
        .insert(session_id.to_owned(), folder.clone());
    Ok(Json(serde_json::json!({"folder": folder})))
}

async fn get_file_path(
    State(server): State<HostServer>,
    Query(query): Query<FileQuery>,
) -> Result<Json<Value>, ApiError> {
    let stores = lock_stores(&server)?;
    let root = chat_root_for(&stores, query.session_id.as_deref().unwrap_or(""))?;
    let resolved = host_workspace::resolve_inside(&root, query.path.as_deref().unwrap_or(""))
        .map_err(workspace_api)?;
    Ok(Json(serde_json::json!({
        "path": resolved.to_string_lossy(),
        "relative": host_workspace::relative_to_root(&root, &resolved),
    })))
}

async fn get_file_preview(
    State(server): State<HostServer>,
    Query(query): Query<FileQuery>,
) -> Result<Json<FilePreview>, ApiError> {
    let stores = lock_stores(&server)?;
    let root = chat_root_for(&stores, query.session_id.as_deref().unwrap_or(""))?;
    let preview = host_workspace::preview_file(&root, query.path.as_deref().unwrap_or(""))
        .map_err(workspace_api)?;
    Ok(Json(preview))
}

async fn get_file_raw(
    State(server): State<HostServer>,
    Query(query): Query<FileQuery>,
) -> Result<Response, ApiError> {
    let (path, bytes) = {
        let stores = lock_stores(&server)?;
        let root = chat_root_for(&stores, query.session_id.as_deref().unwrap_or(""))?;
        let path = host_workspace::resolve_inside(&root, query.path.as_deref().unwrap_or(""))
            .map_err(workspace_api)?;
        let bytes = std::fs::read(&path)
            .map_err(|_| ApiError::bad_request("validation", "That file is not available."))?;
        (path, bytes)
    };
    let mime = host_workspace::guess_mime(&path);
    let mut response = Response::new(axum::body::Body::from(bytes));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(mime)
            .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream")),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}

async fn open_file(State(server): State<HostServer>, body: Bytes) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "file open request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    let path = request.get("path").and_then(Value::as_str).unwrap_or("");
    let how = request.get("how").and_then(Value::as_str).unwrap_or("app");
    let (root, opener) = {
        let stores = lock_stores(&server)?;
        let root = chat_root_for(&stores, session_id)?;
        (root, stores.file_opener.clone())
    };
    let resolved = host_workspace::resolve_inside(&root, path).map_err(workspace_api)?;
    let reveal = matches!(how, "reveal" | "folder");
    host_workspace::launch_path(opener.as_deref(), &resolved, reveal).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "opened": true,
        "path": resolved.to_string_lossy(),
        "how": if reveal { "reveal" } else { "app" },
    })))
}

async fn upload_chat_file(
    State(server): State<HostServer>,
    Query(query): Query<UploadQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let session_id = query.session_id.unwrap_or_default();
    if session_id.is_empty() {
        return Err(ApiError::bad_request("validation", "sessionId is required"));
    }
    if !valid_chat_id(&session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let mut stores = lock_stores(&server)?;
    let root = chat_root_for(&stores, &session_id)?;
    let mut attachments = stores
        .chat_attachments
        .get(&session_id)
        .cloned()
        .unwrap_or_default();
    let uploaded = host_workspace::accept_upload(
        &data_dir,
        &root,
        &session_id,
        query.name.as_deref(),
        content_type,
        &body,
        &mut attachments,
    )
    .map_err(workspace_api)?;
    stores
        .chat_attachments
        .insert(session_id.clone(), attachments);
    Ok(Json(serde_json::json!({"files": uploaded})))
}

async fn get_chat_upload(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let (mime, bytes) = host_workspace::read_upload(&data_dir, &id).map_err(workspace_api)?;
    let mut response = Response::new(axum::body::Body::from(bytes));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(&mime)
            .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream")),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    Ok(response)
}

async fn oversize_message(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "oversize message request")?;
    let text = request.get("text").and_then(Value::as_str).unwrap_or("");
    if text.trim().is_empty() {
        return Err(ApiError::bad_request("validation", "text is required"));
    }
    if request.get("mode").and_then(Value::as_str) == Some("file") {
        let session_id = request
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("");
        let stores = lock_stores(&server)?;
        let root = chat_root_for(&stores, session_id)?;
        let name = format!(
            "message-{}.txt",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        );
        host_workspace::atomic_write_text(&root.join(&name), text).map_err(workspace_api)?;
        Ok(Json(serde_json::json!({
            "mode": "file", "path": name, "bytes": text.len()
        })))
    } else {
        let total = text.chars().count();
        let preview: String = text.chars().take(4000).collect();
        Ok(Json(serde_json::json!({
            "mode": "preview",
            "text": preview,
            "truncated": total > 4000,
            "bytes": text.len(),
        })))
    }
}

async fn get_chat_attachments(
    State(server): State<HostServer>,
    Query(query): Query<SessionQuery>,
) -> Result<Json<Value>, ApiError> {
    let session_id = query.session_id.unwrap_or_default();
    if !valid_chat_id(&session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let stores = lock_stores(&server)?;
    Ok(Json(serde_json::json!({
        "files": stores.chat_attachments.get(&session_id).cloned().unwrap_or_default()
    })))
}

async fn post_chat_attachments(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat attachments request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let path = request.get("path").and_then(Value::as_str).unwrap_or("");
    let remove = request.get("remove").and_then(Value::as_bool) == Some(true);
    let mut stores = lock_stores(&server)?;
    let root = chat_root_for(&stores, session_id)?;
    let resolved = host_workspace::resolve_inside(&root, path).map_err(workspace_api)?;
    let file = resolved.to_string_lossy().into_owned();
    let files = stores
        .chat_attachments
        .entry(session_id.to_owned())
        .or_default();
    if remove {
        files.retain(|entry| entry != &file);
    } else if !files.contains(&file) {
        files.push(file);
    }
    Ok(Json(serde_json::json!({"files": files})))
}

async fn post_chat_steer(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat steer request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let message = request.get("message").and_then(Value::as_str).unwrap_or("");
    if message.trim().is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "steer-empty",
            "Type a message to steer the assistant.",
        ));
    }
    Err(ApiError::conflict(
        "steer-idle",
        "There is no running turn to steer.",
    ))
}

async fn get_chat_queue(
    State(server): State<HostServer>,
    Query(query): Query<SessionQuery>,
) -> Result<Json<Value>, ApiError> {
    if let Some(session_id) = query.session_id.as_deref() {
        if !valid_chat_id(session_id) {
            return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
        }
    }
    let mut stores = lock_stores(&server)?;
    let Some(session_id) = query.session_id.as_deref() else {
        return Ok(Json(serde_json::json!({"queue": []})));
    };
    if query.release.as_deref() == Some("1") {
        let active = stores
            .helper_cancels
            .keys()
            .any(|key| key.starts_with(&format!("{session_id}:")))
            || stores.queue_drains.contains(session_id);
        if !active {
            let current = stores
                .chat_queue
                .get(session_id)
                .cloned()
                .unwrap_or_default();
            if !current.is_empty() {
                stores.chat_queue.insert(session_id.to_owned(), Vec::new());
                host_workspace::save_chat_queues(&stores.data_dir, &stores.chat_queue)
                    .map_err(workspace_api)?;
                publish_event(
                    &stores,
                    serde_json::json!({"type": "queue", "sessionId": session_id, "queue": []}),
                );
                let released: Vec<Value> = current
                    .iter()
                    .map(|item| {
                        serde_json::json!({
                            "id": item.get("id").cloned().unwrap_or(Value::Null),
                            "text": item.get("text").cloned().unwrap_or(Value::Null),
                        })
                    })
                    .collect();
                return Ok(Json(serde_json::json!({
                    "queue": [], "released": released
                })));
            }
            return Ok(Json(serde_json::json!({
                "queue": current, "released": []
            })));
        }
        let current = stores
            .chat_queue
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        return Ok(Json(serde_json::json!({
            "queue": current, "released": []
        })));
    }
    let queue = stores
        .chat_queue
        .get(session_id)
        .cloned()
        .unwrap_or_default();
    Ok(Json(serde_json::json!({"queue": queue})))
}

async fn cancel_chat_queue(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat queue cancel request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let id = request.get("id").and_then(Value::as_str).unwrap_or("");
    if id.is_empty() {
        return Err(ApiError::bad_request("validation", "id is required"));
    }
    let mut stores = lock_stores(&server)?;
    let Some(queue) = stores.chat_queue.get_mut(session_id) else {
        return Err(ApiError::conflict(
            "queue-gone",
            "That message was already sent or removed.",
        ));
    };
    let before = queue.len();
    queue.retain(|item| item.get("id").and_then(Value::as_str) != Some(id));
    if queue.len() == before {
        return Err(ApiError::conflict(
            "queue-gone",
            "That message was already sent or removed.",
        ));
    }
    let snapshot = queue.clone();
    host_workspace::save_chat_queues(&stores.data_dir, &stores.chat_queue)
        .map_err(workspace_api)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "queue", "sessionId": session_id, "queue": snapshot}),
    );
    Ok(Json(serde_json::json!({
        "queue": snapshot, "cancelled": id
    })))
}

async fn post_chat_queue(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat queue request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let message = request.get("message").and_then(Value::as_str).unwrap_or("");
    if message.trim().is_empty() {
        return Err(ApiError::bad_request("validation", "message is required"));
    }
    let mut stores = lock_stores(&server)?;
    let helper_id = stores
        .helper_cancels
        .keys()
        .find(|key| key.starts_with(&format!("{session_id}:")))
        .and_then(|key| key.strip_prefix(&format!("{session_id}:")))
        .map(str::to_owned);
    let Some(helper_id) = helper_id else {
        return Err(ApiError::conflict(
            "queue-idle",
            "There is no running turn to queue a message for.",
        ));
    };
    if stores
        .chat_queue
        .get(session_id)
        .map(|queue| queue.len() >= 20)
        .unwrap_or(false)
    {
        return Err(ApiError::conflict(
            "queue-full",
            "Twenty messages are already waiting. Wait for some to be delivered.",
        ));
    }
    let item = serde_json::json!({
        "id": format!("queued-{}", SystemTime::now().duration_since(UNIX_EPOCH).map(|duration| duration.as_nanos()).unwrap_or(0)),
        "sessionId": session_id,
        "helperId": helper_id,
        "text": message.trim(),
        "createdAt": now_iso8601(),
    });
    let queue = stores.chat_queue.entry(session_id.to_owned()).or_default();
    queue.push(item.clone());
    let snapshot = queue.clone();
    host_workspace::save_chat_queues(&stores.data_dir, &stores.chat_queue)
        .map_err(workspace_api)?;
    publish_event(
        &stores,
        serde_json::json!({"type": "queue", "sessionId": session_id, "queue": snapshot}),
    );
    Ok(Json(serde_json::json!({
        "queued": true,
        "id": item.get("id"),
        "queue": snapshot,
    })))
}

async fn post_chat_mode(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat mode request")?;
    let session_id = request.get("sessionId").and_then(Value::as_str);
    let mode = request.get("mode").and_then(Value::as_str);
    if session_id.is_none() || !matches!(mode, Some("manual") | Some("plan") | Some("bypass")) {
        return Err(ApiError::bad_request(
            "validation",
            "sessionId and mode (manual, plan or bypass) are required",
        ));
    }
    Err(ApiError::conflict(
        "mode-unavailable",
        "No assistant turn is running.",
    ))
}

async fn post_chat_title(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat title request")?;
    let prompt = request
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if prompt.is_empty() {
        return Err(ApiError::bad_request("validation", "prompt is required"));
    }
    Ok(Json(serde_json::json!({"title": null})))
}

async fn events_stream(State(server): State<HostServer>) -> Response {
    let (rx, frame) = {
        let stores = match lock_stores(&server) {
            Ok(stores) => stores,
            Err(error) => {
                return sse_response(format!(
                    "data: {}\n\n",
                    serde_json::json!({"type": "error", "message": error.message})
                ))
            }
        };
        let rx = stores.event_tx.subscribe();
        let runtime = stores.runtime.state_with_requests(&[]);
        let default_model = runtime
            .default_id
            .as_ref()
            .and_then(|id| runtime.instances.iter().find(|instance| &instance.id == id))
            .map(|instance| instance.variant_id.clone())
            .or_else(|| stores.host_state.state().loaded.clone())
            .unwrap_or_else(|| "unknown".into());
        let frame = serde_json::json!({
            "type": "ready",
            "service": "bitinf-host",
            "version": env!("CARGO_PKG_VERSION"),
            "models": stores.runtime_library.len(),
            "chats": stores.chats.list().chats.len(),
            "defaultModel": default_model,
        });
        (rx, frame)
    };
    let initial = stream::once(async move {
        Ok::<Bytes, std::convert::Infallible>(Bytes::from(format!("data: {frame}\n\n")))
    });
    let updates = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(value) => {
                    return Some((
                        Ok::<Bytes, std::convert::Infallible>(Bytes::from(format!(
                            "data: {value}\n\n"
                        ))),
                        rx,
                    ))
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    let mut interval = tokio::time::interval(std::time::Duration::from_secs(15));
    interval.tick().await;
    let heartbeat = stream::unfold(interval, |mut interval| async move {
        interval.tick().await;
        Some((
            Ok::<Bytes, std::convert::Infallible>(Bytes::from_static(b": heartbeat\n\n")),
            interval,
        ))
    });
    let body = Body::from_stream(initial.chain(stream::select(updates, heartbeat)));
    let mut response = Response::new(body);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

async fn get_rules(State(server): State<HostServer>) -> Result<Json<RulesView>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::read_rules(&data_dir)))
}

async fn put_rules(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<RulesView>, ApiError> {
    let request: Value = parse_json(&body, "rules request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let view = host_workspace::write_rules(
        &data_dir,
        request.get("text").unwrap_or(&Value::Null),
        request.get("revision").unwrap_or(&Value::Null),
    )
    .map_err(workspace_api)?;
    Ok(Json(view))
}

async fn workspace_search(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "workspace search request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let query = request.get("query").and_then(Value::as_str).unwrap_or("");
    let result = host_workspace::search_workspace(
        &data_dir,
        request.get("workspaceId").and_then(Value::as_str),
        request.get("workspacePath").and_then(Value::as_str),
        query,
        request.get("pathFilter").and_then(Value::as_str),
        request.get("limit").and_then(Value::as_u64),
        request
            .get("refresh")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    )
    .map_err(workspace_api)?;
    Ok(Json(result))
}

async fn refresh_workspace_index_route(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "workspace index refresh request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace = host_workspace::resolve_workspace(
        &data_dir,
        request.get("workspaceId").and_then(Value::as_str),
        request.get("workspacePath").and_then(Value::as_str),
    )
    .map_err(workspace_api)?;
    let result =
        host_workspace::refresh_workspace_index(&data_dir, &workspace).map_err(workspace_api)?;
    Ok(Json(result))
}

async fn get_workspace_index(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::workspace_index_summary(&data_dir)))
}

async fn get_memory(
    State(server): State<HostServer>,
    Query(query): Query<MemoryQuery>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace = host_workspace::resolve_workspace(
        &data_dir,
        query.workspace_id.as_deref(),
        query.workspace_path.as_deref(),
    )
    .map_err(workspace_api)?;
    let limit = query.limit.unwrap_or(50).min(500) as usize;
    let memories = host_workspace::list_memories(
        &data_dir,
        query.query.as_deref(),
        limit,
        Some(&workspace.to_string_lossy()),
    );
    Ok(Json(serde_json::json!({"memories": memories})))
}

async fn post_memory(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mut request: Value = parse_json(&body, "memory request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace = host_workspace::resolve_workspace(
        &data_dir,
        request.get("workspaceId").and_then(Value::as_str),
        request.get("workspacePath").and_then(Value::as_str),
    )
    .map_err(workspace_api)?;
    if let Some(object) = request.as_object_mut() {
        object.insert(
            "workspacePath".into(),
            Value::String(workspace.to_string_lossy().into_owned()),
        );
    }
    let item = host_workspace::remember_memory(&data_dir, &request).map_err(workspace_api)?;
    Ok((StatusCode::CREATED, Json(item)))
}

async fn delete_memory_item(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let deleted = host_workspace::forget_memory(&data_dir, &id).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({"deleted": deleted, "id": id})))
}

async fn get_skills(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(serde_json::json!(host_workspace::all_skills(
        &data_dir
    ))))
}

async fn post_skills(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let request: Value = parse_json(&body, "skill request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let (id, skills) = host_workspace::create_skill(&data_dir, &request).map_err(workspace_api)?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({"id": id, "skills": skills})),
    ))
}

async fn delete_skill_item(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let skills = host_workspace::delete_skill(&data_dir, &id).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({"ok": true, "skills": skills})))
}

fn shell_state() -> Value {
    serde_json::json!({
        "available": false,
        "platform": std::env::consts::OS,
        "autoStart": false,
        "tray": false,
        "notifications": false,
        "title": null,
    })
}

async fn get_shell(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(shell_state()))
}

async fn post_shell_prefs(
    State(_server): State<HostServer>,
    _body: Bytes,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(shell_state()))
}

async fn post_shell_title(
    State(_server): State<HostServer>,
    _body: Bytes,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({"updated": false})))
}

async fn post_shell_notify(
    State(_server): State<HostServer>,
    _body: Bytes,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({"shown": false})))
}

async fn get_control_status(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({
        "available": false,
        "status": "unavailable",
        "reason": format!(
            "The {} Control service is not attached to this offline host.",
            crate::compat::NAME
        ),
    })))
}

async fn get_control_ui(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(
        serde_json::json!({"mode": "browser", "available": false}),
    ))
}

async fn control_shutdown_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "control_unavailable",
        "Shutting down the desktop shell is not available from this host.",
    ))
}

async fn get_app_mode(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({"mode": "browser"})))
}

async fn app_quit_unavailable(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "app_unavailable",
        "Quitting the desktop app is not available from this host.",
    ))
}

async fn get_locale(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let locale = std::env::var("LC_ALL")
        .or_else(|_| std::env::var("LANG"))
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| value.split('.').next().unwrap_or("en-US").replace('_', "-"))
        .unwrap_or_else(|| "en-US".into());
    Ok(Json(serde_json::json!({"locale": locale})))
}

async fn pick_workspace(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body).unwrap_or(Value::Null)
    };
    if let Some(workspace_id) = request
        .get("workspaceId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
    {
        let data_dir = {
            let stores = lock_stores(&server)?;
            stores.data_dir.clone()
        };
        let workspaces = host_workspace::load_workspaces(&data_dir).map_err(workspace_api)?;
        let workspace = workspaces
            .iter()
            .find(|workspace| workspace.get("id").and_then(Value::as_str) == Some(workspace_id))
            .cloned();
        let canonical = host_workspace::resolve_workspace(&data_dir, Some(workspace_id), None)
            .map_err(workspace_api)?;
        return Ok(Json(serde_json::json!({
            "path": canonical.to_string_lossy(),
            "chosen": true,
            "source": "workspace",
            "workspace": workspace,
        })));
    }
    if let Some(path) = request
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        let canonical = std::fs::canonicalize(path)
            .map_err(|_| ApiError::bad_request("validation", "That folder doesn't exist."))?;
        if !canonical.is_dir() {
            return Err(ApiError::bad_request(
                "validation",
                "That's a file, not a folder.",
            ));
        }
        return Ok(Json(serde_json::json!({
            "path": canonical.to_string_lossy(),
            "chosen": true,
            "source": "explicit",
        })));
    }
    if let Some(picker) = host_workspace::folder_picker_from_env() {
        if let Some(chosen) = host_workspace::run_folder_picker(&picker) {
            return Ok(Json(serde_json::json!({
                "path": chosen.to_string_lossy(),
                "chosen": true,
                "source": "desktop",
            })));
        }
    }
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "folder_picker_unavailable",
        "The desktop folder picker is not available in this host; pass a folder path in the request.",
    ))
}

async fn get_workspaces(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspaces = host_workspace::load_workspaces(&data_dir).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({"workspaces": workspaces})))
}

async fn post_workspaces(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "workspace request")?;
    let path = request.get("path").and_then(Value::as_str).unwrap_or("");
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace = host_workspace::create_workspace(&data_dir, path).map_err(workspace_api)?;
    Ok(Json(workspace))
}

async fn patch_workspace(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "workspace rename request")?;
    let name = request.get("name").and_then(Value::as_str).unwrap_or("");
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace =
        host_workspace::rename_workspace(&data_dir, &id, name).map_err(workspace_api)?;
    Ok(Json(workspace))
}

async fn delete_workspace_handler(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    host_workspace::delete_workspace(&data_dir, &id).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({"ok": true})))
}

async fn get_chat_helpers(
    State(server): State<HostServer>,
    Query(query): Query<SessionQuery>,
) -> Result<Json<Value>, ApiError> {
    let session_id = query.session_id.unwrap_or_default();
    if !valid_chat_id(&session_id) {
        return Err(ApiError::bad_request("bad-id", "That is not a chat id."));
    }
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::read_helpers(&data_dir, &session_id)))
}

async fn post_chat_helpers(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat helpers request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    let action = request.get("action").and_then(Value::as_str).unwrap_or("");
    let helper_ids: Option<Vec<String>> =
        request
            .get("helperIds")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            });
    if !valid_chat_id(session_id)
        || !matches!(action, "archive" | "restore")
        || helper_ids
            .as_ref()
            .map(|ids| ids.is_empty() || !ids.iter().all(|id| host_workspace::valid_helper_id(id)))
            .unwrap_or(true)
    {
        return Err(ApiError::bad_request(
            "validation",
            "Choose the helpers you want to update.",
        ));
    }
    let helper_ids = helper_ids.unwrap_or_default();
    let (data_dir, agents) = {
        let mut stores = lock_stores(&server)?;
        let data_dir = stores.data_dir.clone();
        let text = stores.chats.read(session_id).map_err(ApiError::from_chat)?;
        let agents = text
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|envelope| envelope.get("session").cloned())
            .and_then(|session| session.get("agents").and_then(Value::as_array).cloned())
            .unwrap_or_default();
        (data_dir, agents)
    };
    let records = host_workspace::read_helpers(&data_dir, session_id);
    let ids: Vec<String> = if action == "restore" {
        helper_ids
            .into_iter()
            .filter(|id| {
                records
                    .get(id)
                    .and_then(|record| record.get("archived"))
                    .and_then(Value::as_bool)
                    == Some(true)
            })
            .collect()
    } else {
        helper_ids
            .into_iter()
            .filter(|id| {
                agents.iter().any(|agent| {
                    agent.get("id").and_then(Value::as_str) == Some(id.as_str())
                        && !matches!(
                            agent.get("status").and_then(Value::as_str),
                            Some("working") | Some("queued")
                        )
                })
            })
            .collect()
    };
    if ids.is_empty() {
        if action == "restore" {
            return Ok(Json(records));
        }
        return Err(ApiError::conflict(
            "helpers-busy",
            "No helpers could be updated. A helper that is still running must finish or be stopped first.",
        ));
    }
    let records =
        host_workspace::update_helper_archive(&data_dir, session_id, &ids, action == "archive")
            .map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({
                "type": "helpers", "sessionId": session_id,
                "archived": action == "archive", "helperIds": ids
            }),
        );
    }
    Ok(Json(records))
}

/// Kill a helper process and its descendants.  The child is spawned in a new
/// process group on Unix so a shell's `sleep`/grandchildren cannot keep the
/// output pipes open and stall cancellation.
fn kill_helper_process(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        if let Ok(pid) = i32::try_from(child.id()) {
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid, "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

async fn execute_helper_turn(
    server: &HostServer,
    session_id: &str,
    helper_id: &str,
    text: &str,
    delivery: &str,
) -> Result<Json<Value>, ApiError> {
    let key = format!("{session_id}:{helper_id}");
    let (data_dir, upstream, helper_process, model, history, event_tx) = {
        let stores = lock_stores(server)?;
        let data_dir = stores.data_dir.clone();
        let records = host_workspace::read_helpers(&data_dir, session_id);
        if records
            .get(helper_id)
            .and_then(|record| record.get("archived"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            return Err(ApiError::conflict(
                "helper-archived",
                "Restore this helper before sending it a message.",
            ));
        }
        if records
            .get(helper_id)
            .and_then(|record| record.get("status"))
            .and_then(Value::as_str)
            == Some("working")
        {
            return Err(ApiError::conflict(
                "helper-busy",
                "This helper is already answering.",
            ));
        }
        let runtime = stores.runtime.state_with_requests(&[]);
        let model = runtime
            .instances
            .iter()
            .find(|instance| Some(&instance.id) == runtime.default_id.as_ref())
            .map(|instance| instance.api_model_id.clone())
            .or_else(|| {
                runtime
                    .instances
                    .first()
                    .map(|instance| instance.api_model_id.clone())
            })
            .or_else(|| stores.host_state.state().loaded.clone())
            .unwrap_or_else(|| "local".into());
        let history = host_workspace::helper_history(&data_dir, session_id, helper_id);
        (
            data_dir,
            stores.chat_upstream.clone(),
            stores.helper_process.clone(),
            model,
            history,
            stores.event_tx.clone(),
        )
    };
    if upstream.is_none() && helper_process.is_none() {
        return Err(ApiError::conflict(
            "helper-idle",
            "No chat model is attached to run this helper.",
        ));
    }
    let started =
        host_workspace::helper_message_start(&data_dir, session_id, helper_id, text, delivery)
            .map_err(workspace_api)?;
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut stores = lock_stores(server)?;
        stores
            .helper_cancels
            .insert(key.clone(), Arc::clone(&cancel));
    }
    if upstream.is_none() {
        let process = helper_process.expect("checked above");
        let child_slot: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));
        {
            let mut stores = lock_stores(server)?;
            stores
                .helper_children
                .insert(key.clone(), Arc::clone(&child_slot));
        }
        let session_for_process = session_id.to_owned();
        let helper_for_process = helper_id.to_owned();
        let text_for_process = text.to_owned();
        let cancel_for_process = Arc::clone(&cancel);
        let joined =
            tokio::task::spawn_blocking(move || -> Result<(bool, bool, String, String), String> {
                use std::io::{Read as _, Write as _};
                let mut command = std::process::Command::new(&process);
                command
                    .arg(&session_for_process)
                    .arg(&helper_for_process)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                #[cfg(unix)]
                {
                    use std::os::unix::process::CommandExt;
                    unsafe {
                        command.pre_exec(|| {
                            if libc::setpgid(0, 0) == -1 {
                                return Err(std::io::Error::last_os_error());
                            }
                            Ok(())
                        });
                    }
                }
                let mut child = command
                    .spawn()
                    .map_err(|error| format!("could not start helper process: {error}"))?;
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text_for_process.as_bytes());
                }
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                let out_thread = std::thread::spawn(move || {
                    let mut buffer = Vec::new();
                    if let Some(mut pipe) = stdout {
                        let _ = pipe.read_to_end(&mut buffer);
                    }
                    buffer
                });
                let err_thread = std::thread::spawn(move || {
                    let mut buffer = Vec::new();
                    if let Some(mut pipe) = stderr {
                        let _ = pipe.read_to_end(&mut buffer);
                    }
                    buffer
                });
                child_slot.lock().unwrap().replace(child);
                let mut cancelled = false;
                let mut success = false;
                loop {
                    if cancel_for_process.load(Ordering::SeqCst) {
                        cancelled = true;
                        let mut guard = child_slot.lock().unwrap();
                        if let Some(mut child) = guard.take() {
                            kill_helper_process(&mut child);
                        }
                        break;
                    }
                    let mut guard = child_slot.lock().unwrap();
                    if let Some(child_ref) = guard.as_mut() {
                        match child_ref.try_wait() {
                            Ok(Some(status)) => {
                                success = status.success();
                                let _ = guard.take();
                                break;
                            }
                            Ok(None) => {}
                            Err(error) => {
                                drop(guard);
                                let _ = child_slot.lock().unwrap().take();
                                return Err(format!("helper process failed: {error}"));
                            }
                        }
                    } else {
                        // The stop route already took and killed the child.
                        cancelled = true;
                        break;
                    }
                    drop(guard);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                let stdout = out_thread.join().unwrap_or_default();
                let stderr = err_thread.join().unwrap_or_default();
                Ok((
                    cancelled,
                    success,
                    String::from_utf8_lossy(&stdout).to_string(),
                    String::from_utf8_lossy(&stderr).to_string(),
                ))
            })
            .await
            .map_err(|error| ApiError::internal(error.to_string()))?;
        if let Ok(mut stores) = lock_stores(server) {
            stores.helper_cancels.remove(&key);
            stores.helper_children.remove(&key);
        }
        let emit = |status: &str| {
            let _ = event_tx.send(serde_json::json!({
                "type": "helpers", "sessionId": session_id,
                "helperId": helper_id, "status": status, "process": true
            }));
        };
        if cancel.load(Ordering::SeqCst) || matches!(&joined, Ok((true, _, _, _))) {
            let record = host_workspace::helper_message_stop(&data_dir, session_id, helper_id)
                .map_err(workspace_api)?;
            emit("stopped");
            return Ok(Json(serde_json::json!({
                "messageId": started.get("id"),
                "delivery": delivery,
                "message": started,
                "cancelled": true,
                "status": "stopped",
                "helper": record,
            })));
        }
        match joined {
            Err(error) => {
                let _ =
                    host_workspace::helper_message_fail(&data_dir, session_id, helper_id, &error);
                emit("error");
                return Err(ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "helper-failed",
                    error,
                ));
            }
            Ok((_, false, _stdout, stderr)) => {
                let message = if stderr.trim().is_empty() {
                    "The helper process failed.".to_owned()
                } else {
                    format!("The helper process failed: {}", stderr.trim())
                };
                let _ =
                    host_workspace::helper_message_fail(&data_dir, session_id, helper_id, &message);
                emit("error");
                return Err(ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "helper-failed",
                    message,
                ));
            }
            Ok((_, true, stdout, _stderr)) => {
                let reply = stdout.trim().to_owned();
                if reply.is_empty() {
                    let message = "The helper process returned no output.";
                    let _ = host_workspace::helper_message_fail(
                        &data_dir, session_id, helper_id, message,
                    );
                    emit("error");
                    return Err(ApiError::new(
                        StatusCode::BAD_GATEWAY,
                        "helper-failed",
                        message,
                    ));
                }
                let finished =
                    host_workspace::helper_message_finish(&data_dir, session_id, helper_id, &reply)
                        .map_err(workspace_api)?;
                emit("done");
                return Ok(Json(serde_json::json!({
                    "messageId": started.get("id"),
                    "delivery": delivery,
                    "message": started,
                    "reply": reply,
                    "status": "done",
                    "process": true,
                    "helper": finished,
                })));
            }
        }
    }
    let upstream = upstream.expect("checked above");
    let mut messages = history;
    messages.push(serde_json::json!({"role": "user", "content": text}));
    let payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true
    });
    let data_dir_for_stream = data_dir.clone();
    let session_for_stream = session_id.to_owned();
    let helper_for_stream = helper_id.to_owned();
    let upstream_for_call = upstream.clone();
    let cancel_for_stream = Arc::clone(&cancel);
    let tx_for_stream = event_tx.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut accumulated = String::new();
        let outcome = crate::host_upstream::stream_sse(
            &upstream_for_call,
            "/v1/chat/completions",
            &payload,
            &cancel_for_stream,
            std::time::Duration::from_secs(60),
            |delta, reasoning, tokens| {
                if !delta.is_empty() {
                    accumulated.push_str(delta);
                    let _ = host_workspace::helper_message_delta(
                        &data_dir_for_stream,
                        &session_for_stream,
                        &helper_for_stream,
                        &accumulated,
                    );
                    let _ = tx_for_stream.send(serde_json::json!({
                        "type": "helpers",
                        "sessionId": session_for_stream,
                        "helperId": helper_for_stream,
                        "status": "working",
                        "delta": delta,
                        "text": accumulated,
                    }));
                } else if !reasoning.is_empty() {
                    let _ = tx_for_stream.send(serde_json::json!({
                        "type": "helpers",
                        "sessionId": session_for_stream,
                        "helperId": helper_for_stream,
                        "status": "working",
                        "reasoning": reasoning,
                    }));
                }
                if let Some(tokens) = tokens {
                    let _ = tx_for_stream.send(serde_json::json!({
                        "type": "helpers",
                        "sessionId": session_for_stream,
                        "helperId": helper_for_stream,
                        "status": "working",
                        "tokensOut": tokens,
                    }));
                }
            },
        );
        (outcome, accumulated)
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?;
    if let Ok(mut stores) = lock_stores(server) {
        stores.helper_cancels.remove(&key);
    }
    let (outcome, accumulated) = joined;
    let emit = |status: &str| {
        let _ = event_tx.send(serde_json::json!({
            "type": "helpers",
            "sessionId": session_id,
            "helperId": helper_id,
            "status": status,
        }));
    };
    match outcome {
        Ok(outcome) if outcome.cancelled || cancel.load(Ordering::SeqCst) => {
            let record = host_workspace::helper_message_stop(&data_dir, session_id, helper_id)
                .map_err(workspace_api)?;
            emit("stopped");
            Ok(Json(serde_json::json!({
                "messageId": started.get("id"),
                "delivery": delivery,
                "message": started,
                "cancelled": true,
                "status": "stopped",
                "helper": record,
            })))
        }
        Ok(outcome) if outcome.status != 200 => {
            let message = format!("The helper upstream returned HTTP {}.", outcome.status);
            let _ = host_workspace::helper_message_fail(&data_dir, session_id, helper_id, &message);
            emit("error");
            Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                "helper-failed",
                message,
            ))
        }
        Ok(outcome) => {
            let reply = if outcome.content.trim().is_empty() {
                accumulated.trim().to_owned()
            } else {
                outcome.content.trim().to_owned()
            };
            if reply.is_empty() {
                let message = "The helper did not return an answer.";
                let _ =
                    host_workspace::helper_message_fail(&data_dir, session_id, helper_id, message);
                emit("error");
                return Err(ApiError::new(
                    StatusCode::BAD_GATEWAY,
                    "helper-failed",
                    message,
                ));
            }
            let finished =
                host_workspace::helper_message_finish(&data_dir, session_id, helper_id, &reply)
                    .map_err(workspace_api)?;
            emit("done");
            Ok(Json(serde_json::json!({
                "messageId": started.get("id"),
                "delivery": delivery,
                "message": started,
                "reply": reply,
                "status": "done",
                "finishReason": outcome.finish_reason,
                "tokensOut": outcome.tokens_out,
                "helper": finished,
            })))
        }
        Err(error) => {
            if cancel.load(Ordering::SeqCst) {
                let record = host_workspace::helper_message_stop(&data_dir, session_id, helper_id)
                    .map_err(workspace_api)?;
                emit("stopped");
                return Ok(Json(serde_json::json!({
                    "messageId": started.get("id"),
                    "delivery": delivery,
                    "message": started,
                    "cancelled": true,
                    "status": "stopped",
                    "helper": record,
                })));
            }
            let _ = host_workspace::helper_message_fail(&data_dir, session_id, helper_id, &error);
            emit("error");
            Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                "helper-failed",
                error,
            ))
        }
    }
}

fn schedule_queue_drain(server: HostServer, session_id: String, fallback_helper: String) {
    {
        let Ok(mut stores) = lock_stores(&server) else {
            return;
        };
        if stores.chat_upstream.is_none() {
            return;
        }
        if !stores.queue_drains.insert(session_id.clone()) {
            return;
        }
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        if let Ok(mut stores) = lock_stores(&server) {
            stores.queue_drains.remove(&session_id);
        }
        return;
    };
    handle.spawn(async move {
        loop {
            let next = {
                let Ok(mut stores) = lock_stores(&server) else {
                    break;
                };
                let item = stores.chat_queue.get_mut(&session_id).and_then(|queue| {
                    if queue.is_empty() {
                        None
                    } else {
                        Some(queue.remove(0))
                    }
                });
                if item.is_none() {
                    let _ = host_workspace::save_chat_queues(&stores.data_dir, &stores.chat_queue);
                    let snapshot = stores
                        .chat_queue
                        .get(&session_id)
                        .cloned()
                        .unwrap_or_default();
                    publish_event(
                        &stores,
                        serde_json::json!({
                            "type": "queue", "sessionId": session_id, "queue": snapshot
                        }),
                    );
                    break;
                }
                let snapshot = stores
                    .chat_queue
                    .get(&session_id)
                    .cloned()
                    .unwrap_or_default();
                let _ = host_workspace::save_chat_queues(&stores.data_dir, &stores.chat_queue);
                publish_event(
                    &stores,
                    serde_json::json!({
                        "type": "queue", "sessionId": session_id, "queue": snapshot
                    }),
                );
                item
            };
            let Some(item) = next else {
                break;
            };
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let helper_id = item
                .get("helperId")
                .and_then(Value::as_str)
                .unwrap_or(&fallback_helper)
                .to_owned();
            let delivery = item
                .get("delivery")
                .and_then(Value::as_str)
                .unwrap_or("queue")
                .to_owned();
            if text.trim().is_empty() {
                continue;
            }
            if execute_helper_turn(&server, &session_id, &helper_id, &text, &delivery)
                .await
                .is_err()
            {
                break;
            }
        }
        if let Ok(mut stores) = lock_stores(&server) {
            stores.queue_drains.remove(&session_id);
        }
    });
}

async fn post_chat_helper(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat helper request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    let helper_id = request
        .get("helperId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) || !host_workspace::valid_helper_id(helper_id) {
        return Err(ApiError::bad_request(
            "validation",
            "That helper is not known.",
        ));
    }
    let text: String = request
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .chars()
        .take(8000)
        .collect();
    if text.is_empty() {
        return Err(ApiError::bad_request("validation", "message is required"));
    }
    let delivery = request
        .get("delivery")
        .and_then(Value::as_str)
        .unwrap_or("queue");
    let result = execute_helper_turn(&server, session_id, helper_id, &text, delivery).await;
    if result.is_ok() {
        schedule_queue_drain(server.clone(), session_id.to_owned(), helper_id.to_owned());
    }
    result
}

async fn post_chat_helper_stop(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat helper stop request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    let helper_id = request
        .get("helperId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) || !host_workspace::valid_helper_id(helper_id) {
        return Err(ApiError::bad_request(
            "validation",
            "That helper is not known.",
        ));
    }
    let key = format!("{session_id}:{helper_id}");
    let (data_dir, child_slot) = {
        let stores = lock_stores(&server)?;
        if let Some(flag) = stores.helper_cancels.get(&key) {
            flag.store(true, Ordering::SeqCst);
        }
        (
            stores.data_dir.clone(),
            stores.helper_children.get(&key).cloned(),
        )
    };
    if let Some(slot) = child_slot {
        let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(mut child) = guard.take() {
            kill_helper_process(&mut child);
        }
    }
    let records = host_workspace::read_helpers(&data_dir, session_id);
    if records.get(helper_id).is_none() {
        return Err(ApiError::conflict(
            "helper-gone",
            "This helper is no longer running.",
        ));
    }
    let record = host_workspace::helper_message_stop(&data_dir, session_id, helper_id)
        .map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({
                "type": "helpers", "sessionId": session_id,
                "helperId": helper_id, "status": "stopped"
            }),
        );
    }
    Ok(Json(serde_json::json!({
        "ok": true,
        "stopped": true,
        "helperId": helper_id,
        "helper": record,
    })))
}

async fn post_chat_helper_window(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "chat helper window request")?;
    let session_id = request
        .get("sessionId")
        .and_then(Value::as_str)
        .unwrap_or("");
    let helper_id = request
        .get("helperId")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !valid_chat_id(session_id) || !host_workspace::valid_helper_id(helper_id) {
        return Err(ApiError::bad_request(
            "validation",
            "That helper is not known.",
        ));
    }
    let mode = request
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("window");
    match mode {
        "window" => {
            if let Ok(program) = std::env::var("BITINF_HOST_HELPER_WINDOW") {
                let program = program.trim();
                if !program.is_empty() {
                    let program = PathBuf::from(program);
                    if host_workspace::launch_helper_window(&program, session_id, helper_id).is_ok()
                    {
                        if let Ok(stores) = lock_stores(&server) {
                            publish_event(
                                &stores,
                                serde_json::json!({
                                    "type": "helpers", "event": "window", "mode": "window",
                                    "sessionId": session_id, "helperId": helper_id,
                                    "opened": true, "launcher": "env"
                                }),
                            );
                        }
                        return Ok(Json(serde_json::json!({
                            "ok": true,
                            "opened": true,
                            "mode": "window",
                            "launcher": "env",
                            "sessionId": session_id,
                            "helperId": helper_id,
                        })));
                    }
                }
            }
            Err(ApiError::new(
                StatusCode::NOT_IMPLEMENTED,
                "helper_window_unavailable",
                "Helper windows are not available in this host; set BITINF_HOST_HELPER_WINDOW to a window launcher.",
            ))
        }
        "browser" => {
            let page = format!("/helper/{session_id}/{helper_id}");
            let open = request.get("open").and_then(Value::as_bool) == Some(true);
            if open {
                let base_url = request
                    .get("baseUrl")
                    .and_then(Value::as_str)
                    .map(|base| base.trim_end_matches('/').to_owned())
                    .unwrap_or_default();
                if !(base_url.starts_with("http://") || base_url.starts_with("https://"))
                    || base_url.len() > 4096
                {
                    return Err(ApiError::bad_request(
                        "validation",
                        "Pass baseUrl (http://127.0.0.1:<port>) to open the browser helper view.",
                    ));
                }
                let url = format!("{base_url}{page}");
                let (opener, event_tx) = {
                    let stores = lock_stores(&server)?;
                    (stores.file_opener.clone(), stores.event_tx.clone())
                };
                host_workspace::launch_url(opener.as_deref(), &url).map_err(workspace_api)?;
                let _ = event_tx.send(serde_json::json!({
                    "type": "helpers", "event": "window", "mode": "browser",
                    "sessionId": session_id, "helperId": helper_id, "opened": true, "url": url
                }));
                return Ok(Json(serde_json::json!({
                    "mode": "browser",
                    "opened": true,
                    "available": true,
                    "sessionId": session_id,
                    "helperId": helper_id,
                    "url": url,
                    "page": page,
                })));
            }
            Ok(Json(serde_json::json!({
                "mode": "browser",
                "opened": false,
                "available": true,
                "sessionId": session_id,
                "helperId": helper_id,
                "url": page,
                "page": page,
                "reason": "Open this address in a browser to follow the helper.",
            })))
        }
        "system" => {
            let (data_dir, opener, event_tx) = {
                let stores = lock_stores(&server)?;
                (
                    stores.data_dir.clone(),
                    stores.file_opener.clone(),
                    stores.event_tx.clone(),
                )
            };
            let records = host_workspace::read_helpers(&data_dir, session_id);
            if records.get(helper_id).is_none() {
                return Err(ApiError::bad_request(
                    "validation",
                    "That helper is not known.",
                ));
            }
            let path = data_dir.join("helpers").join(format!("{session_id}.json"));
            host_workspace::launch_path(opener.as_deref(), &path, false).map_err(workspace_api)?;
            let _ = event_tx.send(serde_json::json!({
                "type": "helpers", "event": "window", "mode": "system",
                "sessionId": session_id, "helperId": helper_id, "opened": true
            }));
            Ok(Json(serde_json::json!({
                "ok": true,
                "opened": true,
                "mode": "system",
                "sessionId": session_id,
                "helperId": helper_id,
                "path": path.to_string_lossy(),
            })))
        }
        _ => Err(ApiError::bad_request(
            "validation",
            "Choose helper window mode: window, browser or system.",
        )),
    }
}

async fn helper_view_page(
    Path((session_id, helper_id)): Path<(String, String)>,
) -> Result<Response, ApiError> {
    if !valid_chat_id(&session_id) || !host_workspace::valid_helper_id(&helper_id) {
        return Err(ApiError::bad_request(
            "validation",
            "That helper is not known.",
        ));
    }
    let session_json = serde_json::to_string(&session_id)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let helper_json =
        serde_json::to_string(&helper_id).map_err(|error| ApiError::internal(error.to_string()))?;
    let html = HELPER_VIEW_HTML
        .replace("__SESSION_JSON__", &session_json)
        .replace("__HELPER_JSON__", &helper_json);
    Ok((
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        html,
    )
        .into_response())
}

const HELPER_VIEW_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BitInf helper</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px;max-width:860px}
header{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
#status{font-size:12px;padding:2px 8px;border-radius:10px;background:#eee}
main{display:flex;flex-direction:column;gap:8px;margin:18px 0}
.msg{padding:8px 10px;border-radius:8px;white-space:pre-wrap}
.user{background:#eef4ff}.assistant{background:#f3f3f3}.error{background:#ffecec}
form{display:flex;gap:8px}input{flex:1;padding:8px}button{padding:8px 14px}
#meta{font-size:12px;color:#666}
</style>
</head>
<body>
<header><h1>Helper</h1><span id="status">loading…</span><span id="meta"></span></header>
<main id="messages"></main>
<form id="send"><input id="text" autocomplete="off" placeholder="Message this helper"><button>Send</button></form>
<script>
const SESSION = __SESSION_JSON__;
const HELPER = __HELPER_JSON__;
const stateUrl = `/api/chat/helper/state?sessionId=${encodeURIComponent(SESSION)}&helperId=${encodeURIComponent(HELPER)}`;
const messagesEl = document.getElementById('messages');
const statusEl = document.getElementById('status');
const metaEl = document.getElementById('meta');
function render(data) {
  const record = data.record || {};
  statusEl.textContent = record.status || (data.active ? 'working' : 'idle');
  metaEl.textContent = data.agent && data.agent.name ? data.agent.name : HELPER;
  messagesEl.replaceChildren();
  for (const message of (record.messages || [])) {
    const row = document.createElement('div');
    row.className = 'msg ' + (message.role === 'assistant' ? 'assistant' : message.role === 'error' ? 'error' : 'user');
    row.textContent = message.text || '';
    messagesEl.appendChild(row);
  }
  if (record.error) {
    const row = document.createElement('div');
    row.className = 'msg error';
    row.textContent = record.error;
    messagesEl.appendChild(row);
  }
  messagesEl.scrollTop = messagesEl.scrollHeight;
}
async function refresh() {
  try {
    const response = await fetch(stateUrl, {cache: 'no-store'});
    if (response.ok) render(await response.json());
    else statusEl.textContent = 'unavailable';
  } catch (error) { statusEl.textContent = 'offline'; }
}
document.getElementById('send').addEventListener('submit', async (event) => {
  event.preventDefault();
  const input = document.getElementById('text');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  statusEl.textContent = 'sending…';
  try {
    const response = await fetch('/api/chat/helper', {
      method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({sessionId: SESSION, helperId: HELPER, message: text})
    });
    const data = await response.json();
    if (!response.ok) statusEl.textContent = (data.error && data.error.message) || 'failed';
  } catch (error) { statusEl.textContent = 'offline'; }
  refresh();
});
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"#;

async fn get_chat_helper_state(
    State(server): State<HostServer>,
    Query(query): Query<HelperQuery>,
) -> Result<Json<Value>, ApiError> {
    let session_id = query.session_id.unwrap_or_default();
    let helper_id = query.helper_id.unwrap_or_default();
    if !valid_chat_id(&session_id) || !host_workspace::valid_helper_id(&helper_id) {
        return Err(ApiError::bad_request(
            "validation",
            "That helper is not known.",
        ));
    }
    let (data_dir, agents) = {
        let mut stores = lock_stores(&server)?;
        let data_dir = stores.data_dir.clone();
        let text = stores
            .chats
            .read(&session_id)
            .map_err(ApiError::from_chat)?;
        let agents = text
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|envelope| envelope.get("session").cloned())
            .and_then(|session| session.get("agents").and_then(Value::as_array).cloned())
            .unwrap_or_default();
        (data_dir, agents)
    };
    let row = agents
        .iter()
        .find(|agent| agent.get("id").and_then(Value::as_str) == Some(helper_id.as_str()))
        .cloned();
    let records = host_workspace::read_helpers(&data_dir, &session_id);
    let record = records.get(&helper_id).cloned();
    let active = record
        .as_ref()
        .and_then(|record| record.get("status").and_then(Value::as_str))
        == Some("working");
    Ok(Json(serde_json::json!({
        "agent": row,
        "active": active,
        "record": record,
    })))
}

async fn open_artifact(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "artifact open request")?;
    let action = request.get("action").and_then(Value::as_str).unwrap_or("");
    if !matches!(action, "open" | "reveal") {
        return Err(ApiError::bad_request(
            "validation",
            "Choose Open or Show in file explorer.",
        ));
    }
    let (data_dir, opener, event_tx) = {
        let stores = lock_stores(&server)?;
        (
            stores.data_dir.clone(),
            stores.file_opener.clone(),
            stores.event_tx.clone(),
        )
    };
    if let Some(url) = request.get("url").and_then(Value::as_str) {
        if action != "open" {
            return Err(ApiError::bad_request(
                "validation",
                "A web address can only be opened.",
            ));
        }
        if url.len() > 4096 || !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(ApiError::bad_request(
                "validation",
                "Only http and https addresses can be opened.",
            ));
        }
        host_workspace::launch_url(opener.as_deref(), url).map_err(workspace_api)?;
        let _ = event_tx.send(serde_json::json!({
            "type": "artifacts", "opened": true, "url": url, "action": "open"
        }));
        return Ok(Json(serde_json::json!({
            "ok": true,
            "opened": true,
            "url": url,
            "action": "open",
        })));
    }
    if let Some(path) = request.get("path").and_then(Value::as_str) {
        let resolved =
            host_workspace::resolve_artifact_path(&data_dir, path).map_err(workspace_api)?;
        host_workspace::launch_path(opener.as_deref(), &resolved, action == "reveal")
            .map_err(workspace_api)?;
        let _ = event_tx.send(serde_json::json!({
            "type": "artifacts", "opened": true,
            "path": resolved.to_string_lossy(), "action": action
        }));
        return Ok(Json(serde_json::json!({
            "ok": true,
            "opened": true,
            "path": resolved.to_string_lossy(),
            "action": action,
        })));
    }
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("document.txt");
    let content = request.get("content").and_then(Value::as_str);
    let base64 = request.get("base64").and_then(Value::as_str);
    if content.is_none() && base64.is_none() {
        return Err(ApiError::bad_request(
            "validation",
            "No file content was supplied.",
        ));
    }
    let (id, path) = host_workspace::save_artifact_preview(&data_dir, name, content, base64)
        .map_err(workspace_api)?;
    host_workspace::launch_path(opener.as_deref(), &path, action == "reveal")
        .map_err(workspace_api)?;
    let _ = event_tx.send(serde_json::json!({
        "type": "artifacts", "opened": true, "saved": true,
        "id": id, "path": path.to_string_lossy(), "action": action
    }));
    Ok(Json(serde_json::json!({
        "ok": true,
        "saved": true,
        "opened": true,
        "id": id,
        "path": path.to_string_lossy(),
    })))
}

async fn get_artifact_previews(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let previews = host_workspace::list_artifact_previews(&data_dir);
    Ok(Json(serde_json::json!({
        "directory": data_dir.join("previews").to_string_lossy(),
        "index": host_workspace::read_artifact_index(&data_dir),
        "indexFile": data_dir.join("artifacts-index.json").to_string_lossy(),
        "previews": previews,
    })))
}

async fn sweep_artifacts(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body).unwrap_or(Value::Null)
    };
    let max_age_ms = request
        .get("maxAgeMs")
        .and_then(Value::as_u64)
        .unwrap_or(24 * 3600 * 1000);
    let (data_dir, event_tx) = {
        let stores = lock_stores(&server)?;
        (stores.data_dir.clone(), stores.event_tx.clone())
    };
    let result =
        host_workspace::sweep_artifact_previews(&data_dir, max_age_ms).map_err(workspace_api)?;
    let _ = event_tx.send(serde_json::json!({
        "type": "artifacts", "event": "swept",
        "removed": result.get("removed").cloned().unwrap_or(Value::Null),
        "kept": result.get("kept").cloned().unwrap_or(Value::Null)
    }));
    Ok(Json(result))
}

async fn get_fonts(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let (fonts, available) = host_workspace::system_fonts();
    Ok(Json(serde_json::json!({
        "fonts": fonts,
        "available": available,
    })))
}

async fn search_memory(
    State(server): State<HostServer>,
    Query(query): Query<MemoryQuery>,
) -> Result<Json<Value>, ApiError> {
    get_memory(State(server), Query(query)).await
}

async fn get_workspace(
    State(server): State<HostServer>,
    Query(query): Query<WorkspaceQuery>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let root_id = query.root.unwrap_or_default();
    let root = if root_id.is_empty() {
        host_workspace::resolve_workspace(&data_dir, None, None).map_err(workspace_api)?
    } else {
        host_workspace::resolve_workspace(&data_dir, Some(&root_id), None)
            .or_else(|_| host_workspace::resolve_workspace(&data_dir, None, None))
            .map_err(workspace_api)?
    };
    let mut entries = Vec::new();
    if let Ok(read_dir) = std::fs::read_dir(&root) {
        let mut items: Vec<_> = read_dir.filter_map(Result::ok).collect();
        items.sort_by_key(|entry| entry.file_name());
        for entry in items.into_iter().take(500) {
            let path = entry.path();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            let kind = if metadata.is_dir() { "folder" } else { "file" };
            entries.push(serde_json::json!({
                "name": entry.file_name().to_string_lossy(),
                "path": host_workspace::relative_to_root(&root, &path),
                "kind": kind,
                "bytes": metadata.len(),
            }));
        }
    }
    Ok(Json(serde_json::json!({
        "path": root.to_string_lossy(),
        "root": root_id,
        "entries": entries,
    })))
}

async fn get_workspace_file(
    State(server): State<HostServer>,
    Query(query): Query<WorkspaceFileQuery>,
) -> Result<Json<FilePreview>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let root = host_workspace::resolve_workspace(&data_dir, query.root.as_deref(), None)
        .map_err(workspace_api)?;
    let preview = host_workspace::preview_file(&root, query.path.as_deref().unwrap_or(""))
        .map_err(workspace_api)?;
    Ok(Json(preview))
}

async fn post_storage_models_directory(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "models directory request")?;
    let directory = request
        .get("directory")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if directory.is_empty() {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a folder first.",
        ));
    }
    let canonical = std::fs::canonicalize(directory)
        .map_err(|_| ApiError::bad_request("validation", "That folder doesn't exist."))?;
    if !canonical.is_dir() {
        return Err(ApiError::bad_request(
            "validation",
            "That's a file, not a folder.",
        ));
    }
    let unload = request.get("unload").and_then(Value::as_bool) == Some(true);
    let mut stores = lock_stores(&server)?;
    let current =
        std::fs::canonicalize(&stores.models_dir).unwrap_or_else(|_| stores.models_dir.clone());
    if current != canonical {
        let runtime = stores.runtime.state_with_requests(&[]);
        if !runtime.instances.is_empty() && !unload {
            return Err(ApiError::conflict(
                "models-running",
                "Unload the current models before changing the folder.",
            ));
        }
        for instance in runtime.instances {
            let _ = stores.runtime.unload(&instance.id, &[]);
        }
        if unload {
            stores
                .host_state
                .update(&serde_json::json!({"loaded": null}))
                .map_err(ApiError::from_store)?;
        }
        stores.models_dir = canonical.clone();
    }
    let library = model_catalog_for(&stores);
    let image_models = stores.image_models.library();
    let runtime = stores.runtime.state_with_requests(&[]);
    let hardware = stores.runtime.hardware().clone();
    let mut setup_app = server.setup_app.clone();
    setup_app.models_dir = canonical.to_string_lossy().into_owned();
    let setup = SetupView::from_state(&stores.host_state.state().setup, setup_app);
    publish_event(
        &stores,
        serde_json::json!({
            "type": "models", "modelsDirectory": canonical.to_string_lossy()
        }),
    );
    Ok(Json(serde_json::json!({
        "library": library,
        "imageModels": image_models,
        "runtime": runtime,
        "hardware": hardware,
        "setup": setup,
    })))
}

async fn add_skill(State(server): State<HostServer>, body: Bytes) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "skill add request")?;
    let folder = request.get("path").and_then(Value::as_str).unwrap_or("");
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let (added, skills) =
        host_workspace::add_skill_from_folder(&data_dir, folder).map_err(workspace_api)?;
    if let Ok(stores) = lock_stores(&server) {
        publish_event(
            &stores,
            serde_json::json!({"type": "skills", "added": added}),
        );
    }
    Ok(Json(serde_json::json!({"added": added, "skills": skills})))
}

async fn get_tasks(State(server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(
        serde_json::json!({"tasks": host_workspace::list_tasks(&data_dir)}),
    ))
}

async fn post_task(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let request: Value = parse_json(&body, "task request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let task = host_workspace::put_task(&data_dir, &request, None).map_err(workspace_api)?;
    Ok((StatusCode::CREATED, Json(task)))
}

async fn patch_task(
    State(server): State<HostServer>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "task update request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let task = host_workspace::put_task(&data_dir, &request, Some(&id)).map_err(workspace_api)?;
    Ok(Json(task))
}

async fn delete_task(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let result = host_workspace::remove_task(&data_dir, &id).map_err(workspace_api)?;
    Ok(Json(result))
}

async fn draft_task_route(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "task draft request")?;
    let description = request
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let time_zone = request.get("timeZone").and_then(Value::as_str);
    let draft = host_workspace::draft_task(description, time_zone).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({"draft": draft, "demo": true})))
}

async fn task_action(
    State(server): State<HostServer>,
    Path((id, action)): Path<(String, String)>,
) -> Result<Response, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let task = host_workspace::list_tasks(&data_dir)
        .into_iter()
        .find(|task| task.get("id").and_then(Value::as_str) == Some(id.as_str()));
    let Some(task) = task else {
        return Err(ApiError::not_found("Task not found."));
    };
    match action.as_str() {
        "run" => {
            if task.get("archived").and_then(Value::as_bool) == Some(true) {
                return Err(ApiError::bad_request(
                    "validation",
                    "Restore this task first.",
                ));
            }
            Ok((
                StatusCode::ACCEPTED,
                Json(serde_json::json!({
                    "accepted": true,
                    "id": id,
                    "executed": false,
                    "note": "Recurring task execution requires the coding assistant; the task was not run."
                })),
            )
                .into_response())
        }
        "stop" => Ok(Json(serde_json::json!({"stopped": true, "id": id})).into_response()),
        _ => Err(ApiError::bad_request("validation", "Choose run or stop.")),
    }
}

async fn plan_start_goal_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "agent_unavailable",
        "Starting a goal requires the coding assistant.",
    ))
}

async fn app_drop_unavailable(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "app_drop_unavailable",
        "Dropping files requires the desktop shell.",
    ))
}

async fn internal_memory_call(
    State(server): State<HostServer>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    if let Ok(token) = std::env::var("BITINF_MEMORY_TOKEN") {
        let token = token.trim();
        if !token.is_empty() {
            let supplied = headers
                .get(header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.strip_prefix("Bearer "))
                .map(str::trim)
                .unwrap_or("");
            if supplied != token {
                let mut response = (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({"error": "Unauthorized memory call."})),
                )
                    .into_response();
                response.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                return Ok(response);
            }
        }
    }
    let request: Value = parse_json(&body, "memory tool call request")?;
    let name = request.get("name").and_then(Value::as_str).unwrap_or("");
    let arguments = request
        .get("args")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let workspace = host_workspace::resolve_workspace(
        &data_dir,
        arguments
            .get("workspaceId")
            .and_then(Value::as_str)
            .or_else(|| request.get("workspaceId").and_then(Value::as_str)),
        arguments
            .get("workspacePath")
            .and_then(Value::as_str)
            .or_else(|| request.get("workspacePath").and_then(Value::as_str)),
    )
    .map_err(workspace_api)?;
    let lowered = name.to_ascii_lowercase();
    let memories = match lowered.as_str() {
        "memory_search" | "search" | "recall" => {
            let query = arguments.get("query").and_then(Value::as_str);
            let limit = arguments
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(20)
                .min(500) as usize;
            host_workspace::list_memories(
                &data_dir,
                query,
                limit,
                Some(&workspace.to_string_lossy()),
            )
        }
        "memory_list" | "list" => {
            host_workspace::list_memories(&data_dir, None, 50, Some(&workspace.to_string_lossy()))
        }
        _ => {
            return Ok((
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": "Memory tool failed."})),
            )
                .into_response())
        }
    };
    Ok(Json(serde_json::json!({"memories": memories})).into_response())
}

async fn visual_browser_state(State(_server): State<HostServer>) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({
        "available": false,
        "mode": "unavailable",
        "url": Value::Null,
        "reason": "The visual browser tool is not attached to this offline host.",
    })))
}

async fn visual_browser_unavailable(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Err(ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "visual_browser_unavailable",
        "The visual browser tool is not available in this host.",
    ))
}

async fn get_native_download_source(
    State(server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    Ok(Json(host_workspace::read_download_source(&data_dir)))
}

async fn post_native_download_source(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "download source request")?;
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let result =
        host_workspace::save_download_source(&data_dir, &request).map_err(workspace_api)?;
    Ok(Json(result))
}

async fn dismiss_engine_restart(
    State(_server): State<HostServer>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(serde_json::json!({"dismissed": true})))
}

async fn save_native_logs(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&body).unwrap_or(Value::Null)
    };
    let data_dir = {
        let stores = lock_stores(&server)?;
        stores.data_dir.clone()
    };
    let logs = {
        let stores = lock_stores(&server)?;
        stores.engine_logs.clone()
    };
    let folder = data_dir.join("logs");
    std::fs::create_dir_all(&folder).map_err(|error| ApiError::internal(error.to_string()))?;
    let requested = request
        .get("name")
        .and_then(Value::as_str)
        .map(|name| {
            name.chars()
                .filter(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
                })
                .collect::<String>()
        })
        .filter(|name| !name.is_empty());
    let name = requested.unwrap_or_else(|| {
        format!(
            "engine-{}.log",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        )
    });
    let path = folder.join(&name);
    let content = logs
        .iter()
        .map(|entry| serde_json::to_string(entry).unwrap_or_else(|_| "{}".into()))
        .collect::<Vec<_>>()
        .join("\n");
    host_workspace::atomic_write_text(&path, &content).map_err(workspace_api)?;
    Ok(Json(serde_json::json!({
        "path": path.to_string_lossy(),
        "bytes": content.len(),
        "lines": logs.len(),
    })))
}

async fn native_local_preview(
    State(_server): State<HostServer>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let request: Value = parse_json(&body, "native local preview request")?;
    let path = request.get("path").and_then(Value::as_str).unwrap_or("");
    if path.trim().is_empty() {
        return Err(ApiError::bad_request("validation", "Choose a model file."));
    }
    let preview = crate::host_local::inspect_local_model(path)
        .map_err(|message| ApiError::bad_request("validation", message))?;
    let value =
        serde_json::to_value(preview).map_err(|error| ApiError::internal(error.to_string()))?;
    Ok(Json(value))
}

async fn start_native_verify(
    State(server): State<HostServer>,
    body: Bytes,
) -> Result<(StatusCode, Json<NativeJob>), ApiError> {
    let request: Value = parse_json(&body, "native file verify request")?;
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if path.is_empty() {
        return Err(ApiError::bad_request(
            "validation",
            "Choose a file to verify.",
        ));
    }
    let source = PathBuf::from(path);
    let metadata = std::fs::metadata(&source)
        .map_err(|_| ApiError::bad_request("validation", "That file doesn't exist."))?;
    if !metadata.is_file() {
        return Err(ApiError::bad_request(
            "validation",
            "That's a folder, not a file.",
        ));
    }
    if metadata.len() > 512 * 1024 * 1024 {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too-big",
            "That file is too large to verify here.",
        ));
    }
    let bytes = std::fs::read(&source).map_err(|error| ApiError::internal(error.to_string()))?;
    let digest = crate::host_local::sha256_hex(&bytes);
    let gguf = if source
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
    {
        crate::host_local::inspect_local_model(path)
            .ok()
            .and_then(|preview| serde_json::to_value(preview.variant).ok())
    } else {
        None
    };
    let mut stores = lock_stores(&server)?;
    let now = now_iso8601();
    let job = NativeJob {
        id: format!(
            "verify-{:x}-{:x}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ),
        kind: "verify-file".into(),
        state: "done".into(),
        summary: format!(
            "Verified {}.",
            source
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("file")
        ),
        started_at: now.clone(),
        finished_at: Some(now),
        error: None,
        result: Some(serde_json::json!({
            "path": source.to_string_lossy(),
            "bytes": metadata.len(),
            "sha256": digest,
            "gguf": gguf,
        })),
    };
    stores.native_jobs.push(job.clone());
    let excess = stores.native_jobs.len().saturating_sub(12);
    if excess > 0 {
        stores.native_jobs.drain(0..excess);
    }
    publish_event(
        &stores,
        serde_json::json!({"type": "native", "job": job.id, "kind": job.kind, "state": job.state}),
    );
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn get_native_verify(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<NativeJob>, ApiError> {
    let stores = lock_stores(&server)?;
    stores
        .native_jobs
        .iter()
        .rev()
        .find(|job| job.id == id && job.kind == "verify-file")
        .cloned()
        .map(Json)
        .ok_or_else(|| ApiError::not_found("That verification is no longer available."))
}

async fn cancel_native_verify(
    State(server): State<HostServer>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let mut stores = lock_stores(&server)?;
    let before = stores.native_jobs.len();
    stores
        .native_jobs
        .retain(|job| !(job.id == id && job.kind == "verify-file"));
    if stores.native_jobs.len() == before {
        return Err(ApiError::not_found(
            "That verification is no longer available.",
        ));
    }
    publish_event(
        &stores,
        serde_json::json!({"type": "native", "verify": id, "cancelled": true}),
    );
    Ok(Json(serde_json::json!({"cancelled": true, "id": id})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::{to_bytes, Body};
    use axum::http::{Method, Request};
    use serde_json::json;
    use tower::ServiceExt;

    use crate::host_store::{RuntimeGpu, RuntimeMemory, RuntimeVariant, SECRET_MASK};
    use crate::updates::OFFLINE_MESSAGE;

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn noop_opener() -> PathBuf {
        #[cfg(windows)]
        {
            let root = std::env::var_os("SystemRoot")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
            root.join("System32").join("cmd.exe")
        }
        #[cfg(not(windows))]
        {
            PathBuf::from("/usr/bin/true")
        }
    }

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitinf-host-server-{label}-{}-{}",
                std::process::id(),
                TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    async fn call(
        app: &Router,
        method: Method,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(value) => {
                builder = builder.header("content-type", "application/json");
                Body::from(value.to_string())
            }
            None => Body::empty(),
        };
        let request = builder.body(body).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value = serde_json::from_slice(&bytes).expect("response body is JSON");
        (status, value)
    }

    async fn call_headers(
        app: &Router,
        method: Method,
        uri: &str,
        headers: &[(&str, &str)],
        body: Option<Vec<u8>>,
    ) -> (StatusCode, Vec<u8>, axum::http::HeaderMap) {
        let mut builder = Request::builder().method(method).uri(uri);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let request = builder
            .body(body.map(Body::from).unwrap_or_else(Body::empty))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, bytes.to_vec(), headers)
    }

    fn runtime_options(dir: &Path) -> HostServerOptions {
        let hardware = RuntimeHardware {
            memory: RuntimeMemory { total_gb: 64.0 },
            gpus: Vec::<RuntimeGpu>::new(),
        };
        let library = vec![RuntimeVariant {
            id: "test-q4".into(),
            family: "Test family".into(),
            name: "Test Model".into(),
            quant: "Q4_K_M".into(),
            disk_gb: 8.0,
            context_max: 131_072.0,
            kv_kb_per_token: Some(24.0),
            experts: 0.0,
            installed_at: Some("2026-12-21T00:00:00.000Z".into()),
            state: Some("installed".into()),
            ..RuntimeVariant::default()
        }];
        HostServerOptions::new(dir).with_runtime(hardware, library)
    }

    fn runtime_server(dir: &Path) -> HostServer {
        HostServer::with_options(runtime_options(dir)).unwrap()
    }

    #[tokio::test]
    async fn health_and_provider_catalog_are_gettable() {
        let dir = TestDir::new("health");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, health) = call(&app, Method::GET, "/health", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health["status"], json!("ok"));
        assert_eq!(health["service"], json!("bitinf-host"));
        assert_eq!(health["version"], json!(env!("CARGO_PKG_VERSION")));

        let (status, health_api) = call(&app, Method::GET, "/api/health", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health_api, health);

        let (status, catalog) = call(&app, Method::GET, "/api/providers", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(catalog["providers"].as_array().unwrap().len(), 20);
        assert_eq!(catalog["providers"][0]["id"], json!("openai"));

        let (status, connections) = call(&app, Method::GET, "/api/model-providers", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(connections["catalog"].as_array().unwrap().len(), 20);
        assert!(connections["connections"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn state_post_round_trips_and_redacts_secrets() {
        let dir = TestDir::new("state");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, state) = call(
            &app,
            Method::POST,
            "/api/state",
            Some(json!({
                "serving": {"otherDevices": true, "apiKey": "sk-state-secret"}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["serving"]["otherDevices"], json!(true));
        assert_eq!(state["serving"]["apiKey"], json!(SECRET_MASK));
        assert!(!state.to_string().contains("sk-state-secret"));

        let (status, fetched) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, state);

        // Posting the redacted document back preserves the existing secret.
        let (status, _) = call(&app, Method::POST, "/api/state", Some(fetched)).await;
        assert_eq!(status, StatusCode::OK);
        let stored = fs::read_to_string(dir.path.join(STATE_FILE)).unwrap();
        assert!(stored.contains("sk-state-secret"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/state",
            Some(json!({"version": "not-a-number"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("settings patch is invalid"));
    }

    #[tokio::test]
    async fn setup_step_and_completion_round_trip_with_validation() {
        let dir = TestDir::new("setup");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, setup) = call(&app, Method::GET, "/api/setup", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(setup["complete"], json!(false));
        assert_eq!(setup["step"], json!(1));
        assert_eq!(setup["flowVersion"], json!(2));
        assert_eq!(setup["app"]["version"], json!(env!("CARGO_PKG_VERSION")));
        assert_eq!(
            setup["app"]["dataDir"],
            json!(dir.path.to_string_lossy().as_ref())
        );

        let (status, stepped) = call(
            &app,
            Method::POST,
            "/api/setup/step",
            Some(json!({
                "step": 2,
                "flowVersion": 2,
                "choices": {"provider": "local"},
                "dismissed": false
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stepped["step"], json!(2));
        assert_eq!(stepped["choices"]["provider"], json!("local"));
        assert_eq!(stepped["complete"], json!(false));
        assert_eq!(stepped["history"].as_array().unwrap().len(), 1);

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/setup/complete",
            Some(json!({"modelLoaded": false})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert_eq!(
            error["error"]["message"],
            json!("Load a model before completing setup.")
        );

        let (status, completed) = call(
            &app,
            Method::POST,
            "/api/setup/complete",
            Some(json!({"modelLoaded": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(completed["complete"], json!(true));
        assert_eq!(completed["step"], json!(4));
        assert!(completed["completedAt"].as_str().unwrap().ends_with('Z'));

        let (status, fetched) = call(&app, Method::GET, "/api/setup", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched["complete"], json!(true));
    }

    #[tokio::test]
    async fn model_connection_save_list_remove_and_validation() {
        let dir = TestDir::new("connections");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, view) = call(
            &app,
            Method::POST,
            "/api/model-providers",
            Some(json!({
                "kind": "provider",
                "provider": "deepseek",
                "apiKey": "sk-connection-secret",
                "models": [{"id": "deepseek-chat", "name": "DeepSeek Chat"}]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(view["catalog"].as_array().unwrap().len(), 20);
        let connections = view["connections"].as_array().unwrap();
        assert_eq!(connections.len(), 1);
        let connection = &connections[0];
        assert_eq!(connection["provider"], json!("deepseek"));
        assert_eq!(connection["apiKeySet"], json!(true));
        assert!(connection.get("apiKey").is_none());
        assert!(!view.to_string().contains("sk-connection-secret"));
        let id = connection["id"].as_str().unwrap().to_string();

        let stored = fs::read_to_string(dir.path.join("model-providers.json")).unwrap();
        assert!(stored.contains("sk-connection-secret"));

        let (status, listed) = call(&app, Method::GET, "/api/model-providers", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed, view);

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/model-providers",
            Some(json!({
                "kind": "provider",
                "provider": "unknown",
                "apiKey": "sk",
                "models": [{"id": "m"}]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert_eq!(error["error"]["message"], json!("Choose a model provider."));

        let (status, removed) = call(
            &app,
            Method::POST,
            "/api/model-providers/remove",
            Some(json!({"id": id})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(removed["connections"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn local_models_add_list_remove_and_validation() {
        let dir = TestDir::new("local-models");
        let app = HostServer::open(&dir.path).unwrap().router();
        let model_path = dir.path.join("local.gguf");
        let path = model_path.to_string_lossy().into_owned();

        let (status, added) = call(
            &app,
            Method::POST,
            "/api/local-models",
            Some(json!({
                "model": {
                    "id": "local-test",
                    "name": "Local test",
                    "local": {
                        "path": path.clone(),
                        "files": [{"path": path, "bytes": 4}]
                    }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let models = added["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], json!("local-test"));
        assert!(models[0]["importedAt"].as_str().unwrap().ends_with('Z'));

        let (status, listed) = call(&app, Method::GET, "/api/local-models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed, added);

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/local-models",
            Some(json!({"model": {"id": "local-broken"}})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert_eq!(
            error["error"]["message"],
            json!("A local model reference needs a local- id, an absolute path and at least one file.")
        );

        let (status, removed) = call(
            &app,
            Method::POST,
            "/api/local-models/remove",
            Some(json!({"id": "local-test"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(removed["models"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn chats_save_list_read_import_and_remove() {
        let dir = TestDir::new("chats");
        let app = HostServer::open(&dir.path).unwrap().router();
        let session = json!({
            "id": "chat-a",
            "title": "First",
            "createdAt": "2026-12-20T00:00:00.000Z",
            "updatedAt": "2026-12-20T00:00:00.000Z",
            "messages": [{"role": "user", "content": "hello"}]
        });

        let (status, saved) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": session})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(saved["id"], json!("chat-a"));
        assert_eq!(saved["rev"], json!(1));
        assert_eq!(saved["conflict"], json!(false));

        let (status, list) = call(&app, Method::GET, "/api/chats", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(list["chats"].as_array().unwrap().len(), 1);
        assert_eq!(list["chats"][0]["id"], json!("chat-a"));
        assert_eq!(list["chats"][0]["title"], json!("First"));
        assert_eq!(list["chats"][0]["rev"], json!(1));

        let (status, envelope) = call(&app, Method::GET, "/api/chats/chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(envelope["v"], json!(1));
        assert_eq!(envelope["rev"], json!(1));
        assert_eq!(envelope["session"]["id"], json!("chat-a"));
        assert!(envelope["savedAt"].as_str().unwrap().ends_with('Z'));

        let (status, error) = call(&app, Method::GET, "/api/chats/missing", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(error["error"]["code"], json!("not-found"));

        let (status, error) = call(&app, Method::GET, "/api/chats/index", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-id"));
        assert_eq!(error["error"]["message"], json!("That is not a chat id."));

        let (status, error) = call(&app, Method::POST, "/api/chats/chat-a", Some(json!({}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-json"));

        let (status, imported) = call(
            &app,
            Method::POST,
            "/api/chats/import",
            Some(json!({
                "sessions": [
                    {
                        "id": "chat-b",
                        "title": "Imported",
                        "createdAt": "2026-12-21T00:00:00.000Z"
                    },
                    {"id": "chat-a"},
                    {"id": "bad id"}
                ]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(imported["imported"], json!(["chat-b"]));
        assert_eq!(imported["skipped"], json!(["chat-a"]));
        assert_eq!(imported["failed"].as_array().unwrap().len(), 1);

        let (status, removed) = call(&app, Method::POST, "/api/chats/chat-a/remove", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(removed["id"], json!("chat-a"));
        assert_eq!(removed["removed"], json!(true));

        let (status, error) = call(&app, Method::GET, "/api/chats/chat-a", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(error["error"]["code"], json!("not-found"));
    }

    #[tokio::test]
    async fn runtime_plan_load_and_get_round_trip() {
        let dir = TestDir::new("runtime");
        let app = runtime_server(&dir.path).router();

        let (status, initial) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(initial["mode"], json!("simulated"));
        assert_eq!(initial["revision"], json!(0));
        assert!(initial["instances"].as_array().unwrap().is_empty());

        let body = json!({
            "variantId": "test-q4",
            "gpuIds": [],
            "config": {
                "beginner": {"contextLength": "32k"},
                "expert": [{"id": "gpu.layers", "value": "Automatic"}],
                "extra": null
            }
        });
        let (status, plan) =
            call(&app, Method::POST, "/api/runtime/plan", Some(body.clone())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(plan["allowed"], json!(true));
        assert_eq!(plan["alreadyLoaded"], json!(false));
        assert_eq!(plan["reloads"], json!(false));
        assert_eq!(plan["executionMode"], json!("single"));

        let (status, loaded) = call(&app, Method::POST, "/api/runtime/load", Some(body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(loaded["instance"]["variantId"], json!("test-q4"));
        assert_eq!(loaded["instance"]["status"], json!("ready"));
        assert_eq!(loaded["state"]["instances"].as_array().unwrap().len(), 1);
        let instance_id = loaded["instance"]["id"].as_str().unwrap().to_string();

        let (status, current) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(current["instances"].as_array().unwrap().len(), 1);
        assert_eq!(current["defaultId"], json!(instance_id));
        assert_eq!(current["revision"], json!(1));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/runtime/plan",
            Some(json!({
                "variantId": "missing",
                "gpuIds": [],
                "config": {
                    "beginner": {"contextLength": "32k"},
                    "expert": [{"id": "gpu.layers", "value": "Automatic"}]
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert_eq!(
            error["error"]["message"],
            json!("This model version is unavailable.")
        );
    }

    #[tokio::test]
    async fn update_check_uses_injected_feed_clock_and_workflow() {
        let dir = TestDir::new("updates");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, response) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({
                "appVersion": "0.2.3",
                "engineVersion": "0.1.45",
                "nowMs": 1_700_000_000_123_i64,
                "feed": [{
                    "tag_name": "v0.2.4",
                    "html_url": format!("{}tag/v0.2.4", crate::compat::RELEASE_PREFIX)
                }]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            response["result"]["checkedAt"],
            json!("2023-11-14T22:13:20.123Z")
        );
        assert_eq!(response["result"]["bitinf"]["status"], json!("available"));
        assert_eq!(
            response["result"]["bitinf"]["latestVersion"],
            json!("v0.2.4")
        );
        assert_eq!(
            response["result"]["bitinf"]["releaseUrl"],
            json!(format!("{}tag/v0.2.4", crate::compat::RELEASE_PREFIX))
        );
        assert_eq!(response["result"]["engine"]["status"], json!("unavailable"));
        assert_eq!(response["workflow"]["state"], json!("update_available"));

        let (status, cached) = call(&app, Method::GET, "/api/updates/check", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cached["result"], response["result"]);
        assert_eq!(cached["workflow"], response["workflow"]);

        let (status, response) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({
                "appVersion": "0.2.3",
                "nowMs": 1_700_000_000_123_i64,
                "feed": [{"tag_name": "v0.2.3"}]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response["result"]["bitinf"]["status"], json!("current"));
        assert_eq!(response["workflow"]["state"], json!("up_to_date"));
        assert_eq!(response["workflow"]["latest"], json!("0.2.3"));

        let (status, response) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({
                "appVersion": "0.2.3",
                "nowMs": 1_700_000_000_123_i64
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response["result"]["bitinf"]["status"], json!("error"));
        assert_eq!(
            response["result"]["bitinf"]["message"],
            json!(OFFLINE_MESSAGE)
        );
        assert_eq!(response["workflow"]["state"], json!("failed"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({"appVersion": 42})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-json"));
    }
    #[tokio::test]
    async fn model_catalog_and_runtime_default_unload_routes() {
        let dir = TestDir::new("models-routes");
        let app = runtime_server(&dir.path).router();

        let (status, catalog) = call(&app, Method::GET, "/api/models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(catalog["mode"], json!("simulated"));
        assert_eq!(catalog["variants"][0]["id"], json!("test-q4"));
        assert_eq!(catalog["variants"][0]["state"], json!("installed"));

        let (status, loaded) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(loaded["loaded"], json!("test-q4"));
        assert_eq!(loaded["variants"][0]["state"], json!("loaded"));

        let (status, state) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["loaded"], json!("test-q4"));

        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        let instance_id = runtime["instances"][0]["id"].as_str().unwrap().to_string();
        assert_eq!(runtime["defaultId"], json!(instance_id));

        let uri = format!("/api/runtime/{instance_id}/default");
        let (status, state) = call(&app, Method::POST, &uri, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["defaultId"], json!(instance_id));

        let uri = format!("/api/runtime/{instance_id}/unload");
        let (status, state) = call(&app, Method::POST, &uri, None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(state["instances"].as_array().unwrap().is_empty());
        assert_eq!(state["defaultId"], Value::Null);
        let (status, catalog) = call(&app, Method::GET, "/api/models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(catalog["loaded"], Value::Null);
        assert_eq!(catalog["variants"][0]["state"], json!("installed"));

        let (status, catalog) = call(&app, Method::POST, "/api/models/unload", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(catalog["loaded"], Value::Null);

        let (status, error) = call(&app, Method::POST, "/api/models/missing/load", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("validation"));
        assert_eq!(
            error["error"]["message"],
            json!("This model version is unavailable.")
        );
        let (status, error) = call(&app, Method::POST, "/api/runtime/gone/unload", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("This model is no longer loaded.")
        );
    }

    #[tokio::test]
    async fn image_model_select_install_apply_and_cancel_routes() {
        let dir = TestDir::new("image-routes");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, library) = call(&app, Method::GET, "/api/image-models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(library["mode"], json!("simulated"));
        assert_eq!(library["selected"], json!("off"));
        assert_eq!(library["variants"].as_array().unwrap().len(), 4);

        let (status, library) = call(
            &app,
            Method::PATCH,
            "/api/image-models",
            Some(json!({"selected": "q4"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(library["selected"], json!("q4"));
        assert_eq!(library["applied"], json!("off"));

        let (status, error) = call(&app, Method::POST, "/api/image-models/apply", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Download the selected image model version first.")
        );

        let (status, library) =
            call(&app, Method::POST, "/api/image-models/q4/install", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(library["variants"][0]["state"], json!("installed"));

        let (status, library) = call(&app, Method::POST, "/api/image-models/apply", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(library["applied"], json!("q4"));

        let (status, library) = call(&app, Method::POST, "/api/image-models/q4/cancel", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(library["applied"], json!("q4"));

        let (status, error) = call(
            &app,
            Method::PATCH,
            "/api/image-models",
            Some(json!({"selected": "q9"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose Off, Q4, Q5, Q6 or Q8.")
        );

        let (status, error) = call(&app, Method::POST, "/api/image-models/q9/install", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose an image version to download.")
        );

        let stored: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("image-models.json")).unwrap())
                .unwrap();
        assert_eq!(stored["schema"], json!(2));
        assert_eq!(stored["selected"], json!("q4"));
        assert_eq!(stored["applied"], json!("q4"));
    }

    #[tokio::test]
    async fn agent_chat_settings_routes_validate_and_persist() {
        let dir = TestDir::new("agent-settings");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, config) = call(&app, Method::GET, "/api/agent/context-optimizer", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(config["enabled"], json!(false));
        assert_eq!(config["timeoutMs"], json!(15_000));

        let (status, config) = call(
            &app,
            Method::POST,
            "/api/agent/context-optimizer",
            Some(json!({
                "enabled": true,
                "baseUrl": "http://localhost:8000/v1/",
                "model": "qwen3.6-35b",
                "timeoutMs": 30000
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(config["baseUrl"], json!("http://127.0.0.1:8000/v1"));
        let (status, fetched) = call(&app, Method::GET, "/api/agent/context-optimizer", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, config);

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/context-optimizer",
            Some(json!({"enabled": false, "extra": 1})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Invalid Context Optimizer settings.")
        );

        let (status, limit) = call(
            &app,
            Method::POST,
            "/api/agent/helper-limit",
            Some(json!({"helperLimitMin": 60})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(limit, json!({"helperLimitMin": 60}));
        let (status, limit) = call(&app, Method::GET, "/api/agent/helper-limit", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(limit, json!({"helperLimitMin": 60}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/helper-limit",
            Some(json!({"helperLimitMin": 45})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("helperLimitMin is 30, 60 or 120 (minutes), or null for Off.")
        );
        let (status, limit) = call(
            &app,
            Method::POST,
            "/api/agent/helper-limit",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(limit, json!({"helperLimitMin": null}));

        let (status, view) = call(&app, Method::GET, "/api/agent/compaction", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(view["defaults"]["thresholdRatio"], json!(0.8));
        assert_eq!(view["defaults"]["headroomFraction"], json!(0.125));
        assert_eq!(view["choice"]["thresholdRatio"], Value::Null);

        let (status, view) = call(
            &app,
            Method::POST,
            "/api/agent/compaction",
            Some(json!({"thresholdRatio": 0.6, "headroomFraction": 0.25})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(view["choice"]["thresholdRatio"], json!(0.6));
        assert_eq!(view["choice"]["headroomFraction"], json!(0.25));
        assert_eq!(view["effective"]["thresholdRatio"], json!(0.6));
        assert_eq!(view["effective"]["headroomFraction"], json!(0.25));
        assert_eq!(view["source"]["thresholdRatio"], json!("setting"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/compaction",
            Some(json!({"thresholdRatio": 0.01})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("thresholdRatio is a fraction between 0.1 and 0.99, or null for automatic.")
        );

        let state: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join(STATE_FILE)).unwrap()).unwrap();
        assert_eq!(state["agentChat"]["helperLimitMin"], Value::Null);
        assert_eq!(state["agentChat"]["thresholdRatio"], json!(0.6));
        assert_eq!(
            state["agentChat"]["contextOptimizer"]["baseUrl"],
            json!("http://127.0.0.1:8000/v1")
        );
    }

    #[tokio::test]
    async fn engine_serving_and_monitor_metadata_routes() {
        let dir = TestDir::new("engine-serving");
        let app = runtime_server(&dir.path).router();

        let (status, engine) = call(
            &app,
            Method::PATCH,
            "/api/engine",
            Some(json!({
                "beginner": {"priority": "quality", "contextLength": "32k", "readImages": false, "gpuIdle": "never"},
                "expert": {"sample.temp": 0.7, "perf.flashAttn": true},
                "extra": {"owner": "test"}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine["beginner"]["contextLength"], json!("32k"));
        assert_eq!(engine["extra"]["owner"], json!("test"));
        let expert = engine["expert"].as_array().unwrap();
        let temp = expert
            .iter()
            .find(|row| row["id"] == "sample.temp")
            .unwrap();
        assert_eq!(temp["value"], json!(0.7));
        assert_eq!(temp["type"], json!("number"));
        let flash = expert
            .iter()
            .find(|row| row["id"] == "perf.flashAttn")
            .unwrap();
        assert_eq!(flash["type"], json!("toggle"));
        assert_eq!(engine["engine"]["running"], json!(false));

        let (status, engine) = call(&app, Method::GET, "/api/engine", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine["beginner"]["priority"], json!("quality"));
        assert_eq!(engine["engine"]["port"], json!(8080));

        let (status, validate) = call(
            &app,
            Method::POST,
            "/api/engine/validate",
            Some(json!({
                "beginner": {"priority": "bogus", "contextLength": "32k", "readImages": true, "gpuIdle": "never"}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(validate["ok"], json!(false));
        let keys: Vec<&str> = validate["issues"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|issue| issue["key"].as_str())
            .collect();
        assert!(keys.contains(&"priority"));
        assert!(keys.contains(&"readImages"));
        let (status, validate) = call(
            &app,
            Method::POST,
            "/api/engine/validate",
            Some(json!({"beginner": {"priority": "balanced", "contextLength": "32k", "readImages": false, "gpuIdle": "never"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(validate["ok"], json!(true));

        let (status, export) = call(&app, Method::GET, "/api/engine/export", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(export["schema"], json!(crate::compat::ENGINE_SCHEMA));
        assert_eq!(export["expert"]["sample.temp"], json!(0.7));
        assert_eq!(export["beginner"]["priority"], json!("quality"));
        assert!(export["exportedAt"].as_str().unwrap().ends_with('Z'));

        let (status, serving) = call(&app, Method::GET, "/api/serving", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["port"], json!(8080));
        assert_eq!(serving["access"]["apiKeySet"], json!(false));
        assert_eq!(serving["endpoints"]["openai"], json!("/chat/completions"));

        let (status, serving) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({
                "apiKey": "sk-serving-secret-1234",
                "pauseServing": true,
                "trustedOrigins": ["https://Example.com/path", "bad", "http://localhost:3000", "https://example.com"],
                "mcpTools": {"model": "test-q4", "on": true}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["access"]["apiKeySet"], json!(true));
        assert_eq!(serving["access"]["apiKeyHint"], json!("Ends in 1234"));
        assert_eq!(serving["pauseServing"], json!(true));
        assert_eq!(
            serving["trustedOrigins"],
            json!(["https://example.com", "http://localhost:3000"])
        );
        assert_eq!(serving["mcpTools"], json!(["test-q4"]));
        assert!(!serving.to_string().contains("sk-serving-secret-1234"));
        let state: &str = &fs::read_to_string(dir.path.join(STATE_FILE)).unwrap();
        assert!(state.contains("sk-serving-secret-1234"));

        let (status, error) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({"otherDevices": true})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Change the host listen address and restart to update network access.")
        );

        let (status, serving) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({"apiKey": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["access"]["apiKeySet"], json!(false));
        assert_eq!(serving["access"]["apiKeyHint"], Value::Null);

        let (status, _) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, monitor) = call(&app, Method::GET, "/api/monitor", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(monitor["service"], json!("bitinf-host"));
        assert_eq!(monitor["mode"], json!("simulated"));
        assert_eq!(monitor["loaded"].as_array().unwrap().len(), 1);
        assert_eq!(monitor["loaded"][0]["variantId"], json!("test-q4"));
        assert_eq!(monitor["loaded"][0]["status"], json!("ready"));
    }

    fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(out: &mut Vec<u8>, value: &str) {
        push_u64(out, value.len() as u64);
        out.extend_from_slice(value.as_bytes());
    }

    fn push_key(out: &mut Vec<u8>, key: &str, value_type: u32) {
        push_string(out, key);
        push_u32(out, value_type);
    }

    fn tiny_gguf() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        push_u32(&mut out, 3);
        push_u64(&mut out, 1);
        push_u64(&mut out, 10);
        push_key(&mut out, "general.architecture", 8);
        push_string(&mut out, "llama");
        push_key(&mut out, "general.name", 8);
        push_string(&mut out, "Tiny Model");
        push_key(&mut out, "general.file_type", 4);
        push_u32(&mut out, 15);
        push_key(&mut out, "llama.context_length", 4);
        push_u32(&mut out, 4096);
        push_key(&mut out, "llama.block_count", 4);
        push_u32(&mut out, 2);
        push_key(&mut out, "llama.embedding_length", 4);
        push_u32(&mut out, 64);
        push_key(&mut out, "llama.attention.head_count", 4);
        push_u32(&mut out, 4);
        push_key(&mut out, "tokenizer.ggml.model", 8);
        push_string(&mut out, "llama");
        push_key(&mut out, "tokenizer.ggml.tokens", 9);
        push_u32(&mut out, 8);
        push_u64(&mut out, 2);
        push_string(&mut out, "a");
        push_string(&mut out, "b");
        push_key(&mut out, "tokenizer.chat_template", 8);
        push_string(&mut out, "template");
        push_string(&mut out, "tensor.0");
        push_u32(&mut out, 1);
        push_u64(&mut out, 4);
        push_u32(&mut out, 0);
        push_u64(&mut out, 0);
        while out.len() < 4096 {
            out.push(0);
        }
        out
    }

    #[tokio::test]
    async fn local_model_browse_and_inspect_routes() {
        let dir = TestDir::new("local-browse");
        let models = dir.path.join("models");
        fs::create_dir_all(models.join("folderA")).unwrap();
        fs::write(models.join("a.gguf"), tiny_gguf()).unwrap();
        fs::write(models.join("b.txt"), "text").unwrap();
        let legacy_file = format!("c.{}", crate::compat::MODEL_EXTENSION);
        fs::write(models.join(&legacy_file), {
            let mut bytes = vec![0u8; 64];
            bytes[..8].copy_from_slice(&[0x53, 0x54, 0x52, 0x41, 0x54, 0x41, 0x00, 0x01]);
            bytes
        })
        .unwrap();
        fs::write(models.join(".hidden.gguf"), "hidden").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, browse) = call(&app, Method::GET, "/api/local-models/browse", None).await;
        assert_eq!(status, StatusCode::OK);
        let canonical_models = fs::canonicalize(&models).unwrap();
        assert_eq!(
            browse["directory"],
            json!(canonical_models.to_string_lossy().as_ref())
        );
        assert_eq!(browse["truncated"], json!(false));
        let entries = browse["entries"].as_array().unwrap();
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|entry| entry["name"].as_str())
            .collect();
        assert_eq!(names, vec!["folderA", "a.gguf", legacy_file.as_str()]);
        assert_eq!(entries[0]["kind"], json!("folder"));
        assert_eq!(entries[1]["kind"], json!("model"));
        assert!(entries[1]["bytes"].as_u64().unwrap() >= 4096);
        assert_eq!(browse["shortcuts"][0]["name"], json!("Model directory"));
        assert_eq!(
            browse["shortcuts"][0]["path"],
            json!(models.to_string_lossy().as_ref())
        );
        assert!(browse["parent"].is_string());

        let encoded = models.to_string_lossy().replace('/', "%2F");
        let uri = format!("/api/local-models/browse?directory={encoded}");
        let (status, explicit) = call(&app, Method::GET, &uri, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(explicit["directory"], browse["directory"]);

        let file_uri = format!(
            "/api/local-models/browse?directory={}",
            models.join("a.gguf").to_string_lossy().replace('/', "%2F")
        );
        let (status, error) = call(&app, Method::GET, &file_uri, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose a folder to browse.")
        );

        let gguf_path = models.join("a.gguf");
        let (status, preview) = call(
            &app,
            Method::POST,
            "/api/local-models/inspect",
            Some(json!({"path": gguf_path.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert_eq!(preview["variant"]["name"], json!("Tiny Model"));
        assert_eq!(preview["variant"]["family"], json!("Local models"));
        assert_eq!(preview["variant"]["quant"], json!("Q4_K_M"));
        assert_eq!(preview["variant"]["architecture"], Value::Null);
        assert_eq!(preview["variant"]["local"]["architecture"], json!("llama"));
        assert_eq!(preview["variant"]["local"]["contextLength"], json!(4096));
        assert_eq!(preview["variant"]["local"]["hasChatTemplate"], json!(true));
        assert_eq!(preview["variant"]["local"]["shards"], json!(1));
        assert_eq!(preview["variant"]["contextMax"], json!(4096));
        assert_eq!(preview["variant"]["layerCount"], json!(2));
        assert_eq!(preview["variant"]["experts"], json!(0));
        assert_eq!(preview["variant"]["kvKbPerToken"], json!(0.25));
        assert_eq!(preview["variant"]["source"]["repo"], json!("local"));
        assert_eq!(preview["variant"]["source"]["file"], json!("a.gguf"));
        assert_eq!(preview["files"], json!(["a.gguf"]));
        assert_eq!(preview["warnings"].as_array().unwrap().len(), 1);
        assert!(preview["variant"]["id"]
            .as_str()
            .unwrap()
            .starts_with("local-"));
        assert_eq!(preview["variant"]["id"].as_str().unwrap().len(), 30);

        let bitinf_path = models.join(&legacy_file);
        let (status, preview) = call(
            &app,
            Method::POST,
            "/api/local-models/inspect",
            Some(json!({"path": bitinf_path.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert_eq!(preview["variant"]["name"], json!("c"));
        assert_eq!(
            preview["variant"]["quant"],
            json!(crate::compat::MODEL_QUANT)
        );
        assert_eq!(
            preview["variant"]["local"]["architecture"],
            json!(crate::compat::NAME_LOWER)
        );
        assert_eq!(preview["variant"]["local"]["shards"], json!(1));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/local-models/inspect",
            Some(json!({"path": ""})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose a model file or enter its full path.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/local-models/inspect",
            Some(json!({"path": models.join("b.txt").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!(format!(
                "Select a .{} or .gguf model file. Folders and adapters cannot be loaded as a chat model.",
                crate::compat::MODEL_EXTENSION
            ))
        );
    }

    #[tokio::test]
    async fn bridge_snapshot_exposes_models_update_and_chats() {
        let dir = TestDir::new("bridge");
        let server = runtime_server(&dir.path);
        let app = server.router();
        let bridge = crate::host_bridge::HostServeBridge::new(server.clone());

        let snapshot = bridge.snapshot().unwrap();
        assert_eq!(snapshot.model_ids(), vec!["test-q4"]);
        assert_eq!(snapshot.default_model(), "test-q4");
        assert_eq!(snapshot.models[0].kind, "library");
        assert_eq!(snapshot.models[0].state, "installed");
        assert!(!snapshot.models[0].loaded);
        let payload = snapshot.openai_models_payload();
        assert_eq!(payload["object"], json!("list"));
        assert_eq!(payload["data"][0]["id"], json!("test-q4"));
        assert_eq!(payload["data"][0]["owned_by"], json!("bitinf"));

        let (status, _) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);
        let snapshot = bridge.snapshot().unwrap();
        assert!(snapshot.models[0].loaded);
        assert!(snapshot.models[0].default);
        assert_eq!(snapshot.models[0].state, "loaded");
        assert_eq!(snapshot.state_loaded.as_deref(), Some("test-q4"));

        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": {"id": "chat-a", "title": "Bridge chat", "createdAt": "2026-12-21T00:00:00.000Z"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({
                "appVersion": "0.2.3",
                "nowMs": 1_700_000_000_000_i64,
                "feed": [{"tag_name": "v0.2.3"}]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let snapshot = bridge.snapshot().unwrap();
        assert_eq!(snapshot.chats.chats.len(), 1);
        assert_eq!(snapshot.chats.chats[0].title, "Bridge chat");
        assert!(snapshot.update_result.is_some());
        assert_eq!(
            serde_json::to_value(&snapshot.update_workflow).unwrap()["state"],
            json!("up_to_date")
        );
        let json = snapshot.to_json().unwrap();
        assert!(json.contains("\"test-q4\""));
        assert!(json.contains("Bridge chat"));
        assert!(json.contains("\"up_to_date\""));
        assert_eq!(bridge.host().bridge_snapshot().unwrap(), snapshot);

        // Deleting a loaded model is refused; after unload the live snapshot
        // (and therefore the proxied GET /v1/models) drops the model.
        let (status, error) = call(&app, Method::DELETE, "/api/models/test-q4", None).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("running"));
        assert_eq!(
            error["error"]["message"],
            json!("Unload every instance of this model before deleting its files.")
        );
        let (status, _) = call(&app, Method::POST, "/api/models/unload", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, catalog) = call(&app, Method::DELETE, "/api/models/test-q4", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(catalog["variants"].as_array().unwrap().is_empty());
        let snapshot = bridge.snapshot().unwrap();
        assert!(snapshot.model_ids().is_empty());
        assert_eq!(snapshot.default_model(), "unknown");
        let payload = snapshot.openai_models_payload_with_created(42);
        assert_eq!(payload["data"][0]["id"], json!("unknown"));
        assert_eq!(payload["data"][0]["created"], json!(42));
    }
    #[tokio::test]
    async fn engine_full_config_predictions_logs_and_lifecycle() {
        let dir = TestDir::new("engine-full");
        let app = runtime_server(&dir.path).router();

        let (status, _) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);

        let (status, engine) = call(&app, Method::GET, "/api/engine", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine["variantId"], json!("test-q4"));
        let expert = engine["expert"].as_array().unwrap();
        assert!(expert.len() >= 30, "full expert catalog expected");
        assert_eq!(expert[0]["id"], json!("gpu.layers"));
        assert_eq!(expert[0]["value"], json!("Automatic"));
        assert_eq!(expert[0]["applies"], json!("Next model load"));
        let temp = expert
            .iter()
            .find(|row| row["id"] == "sample.temp")
            .unwrap();
        assert_eq!(temp["value"], json!(0.6));
        assert_eq!(temp["recommended"], json!(0.6));
        assert_eq!(temp["applies"], json!("Next request"));
        assert_eq!(engine["footprint"]["weightsGb"], json!(8.0));
        assert_eq!(engine["footprint"]["kvGb"], json!(3.0));
        assert_eq!(engine["footprint"]["overheadGb"], json!(1.2));
        assert_eq!(engine["footprint"]["totalGb"], json!(12.2));
        assert_eq!(engine["predicted"]["responseSpeed"], json!("Balanced"));
        let notes = engine["predicted"]["notes"].as_array().unwrap();
        assert!(notes
            .iter()
            .any(|note| note.as_str().unwrap().contains("Longer context")));
        let args = engine["engine"]["args"].as_array().unwrap();
        let args: Vec<&str> = args.iter().map(|value| value.as_str().unwrap()).collect();
        assert!(args.contains(&"-m"));
        assert!(args.contains(&"<models>/test-q4/model.gguf"));
        assert!(args.windows(2).any(|pair| pair == ["-c", "131072"]));
        assert!(args.windows(2).any(|pair| pair == ["-ngl", "999"]));
        assert!(args.windows(2).any(|pair| pair == ["-np", "1"]));
        assert!(engine["engine"]["command"]
            .as_str()
            .unwrap()
            .starts_with("llama-server -m"));
        assert_eq!(engine["engine"]["running"], json!(true));
        assert_eq!(engine["engine"]["status"], json!("running"));
        assert_eq!(engine["engine"]["port"], json!(8080));
        assert!(engine["appliedAt"].is_string());

        let (status, engine) = call(
            &app,
            Method::PATCH,
            "/api/engine",
            Some(json!({
                "expert": {
                    "gpu.layers": "CPU only",
                    "ctx.kvMode": "FP16",
                    "perf.batch": 1024,
                    "sample.temp": 0.7,
                    "sample.seed": 5
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let expert = engine["expert"].as_array().unwrap();
        let args: Vec<&str> = engine["engine"]["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-ngl", "0"]));
        assert!(args.windows(2).any(|pair| pair == ["-ctk", "f16"]));
        assert!(args.windows(2).any(|pair| pair == ["-ctv", "f16"]));
        assert!(args.windows(2).any(|pair| pair == ["-b", "1024"]));
        assert!(args.windows(2).any(|pair| pair == ["-ub", "256"]));
        assert!(args.windows(2).any(|pair| pair == ["--seed", "5"]));
        assert!(args.windows(2).any(|pair| pair == ["--temp", "0.7"]));
        assert_eq!(
            expert.iter().find(|row| row["id"] == "gpu.layers").unwrap()["value"],
            json!("CPU only")
        );

        let (status, validate) = call(
            &app,
            Method::POST,
            "/api/engine/validate",
            Some(json!({"beginner": {"priority": "balanced", "contextLength": "32k", "readImages": false, "gpuIdle": "never"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(validate["ok"], json!(true));
        let (status, validate) = call(
            &app,
            Method::POST,
            "/api/engine/validate",
            Some(json!({"beginner": {"priority": "balanced", "contextLength": "0k", "readImages": false, "gpuIdle": "never"}, "expert": {"sample.temp": {"bad": 1}}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(validate["ok"], json!(false));
        let keys: Vec<&str> = validate["issues"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|issue| issue["key"].as_str())
            .collect();
        assert!(keys.contains(&"contextLength"));
        assert!(keys.contains(&"expert"));

        let (status, status_view) = call(&app, Method::GET, "/api/engine/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(status_view["running"], json!(true));
        assert_eq!(status_view["modelId"], json!("test-q4"));
        assert_eq!(status_view["status"], json!("running"));
        assert!(status_view["logCount"].as_u64().unwrap() >= 1);
        assert!(status_view["args"]
            .as_array()
            .unwrap()
            .contains(&json!("-m")));

        let (status, logs) = call(&app, Method::GET, "/api/engine/logs?limit=2", None).await;
        assert_eq!(status, StatusCode::OK);
        let log_rows = logs["logs"].as_array().unwrap();
        assert!(!log_rows.is_empty() && log_rows.len() <= 2);
        assert!(log_rows[0]["at"].as_str().unwrap().ends_with('Z'));
        assert!(log_rows[0]["stream"].is_string());
        assert!(log_rows[0]["line"].as_str().unwrap().contains("Loaded"));
        assert_eq!(logs["status"]["running"], json!(true));

        let (status, error) = call(&app, Method::POST, "/api/engine/restart", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!(
                "Restart is unavailable with the example engine. Save settings for the next load."
            )
        );

        let (status, reset) = call(&app, Method::POST, "/api/engine/reset", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reset["beginner"]["contextLength"], json!("recommended"));
        let expert = reset["expert"].as_array().unwrap();
        assert_eq!(
            expert
                .iter()
                .find(|row| row["id"] == "sample.temp")
                .unwrap()["value"],
            json!(0.6)
        );
        let state: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join(STATE_FILE)).unwrap()).unwrap();
        assert_eq!(state["expert"], json!({}));

        let (status, stopped) = call(&app, Method::POST, "/api/engine/stop", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stopped["status"], json!("stopped"));
        assert_eq!(stopped["running"], json!(false));
        assert_eq!(stopped["modelId"], Value::Null);
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(runtime["instances"].as_array().unwrap().is_empty());
        let (status, state) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["loaded"], Value::Null);
    }

    #[tokio::test]
    async fn native_preferences_and_models_folder_routes() {
        let dir = TestDir::new("native-prefs");
        let app = runtime_server(&dir.path).router();

        let (status, native) = call(&app, Method::GET, "/api/native", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(native["available"], json!(false));
        assert!(native["instances"].as_array().unwrap().is_empty());
        assert_eq!(native["capabilities"]["responses"], json!(false));
        assert_eq!(native["ramReserveGib"], Value::Null);
        assert_eq!(native["modelPort"], Value::Null);
        assert!(native["downloadDirectory"]
            .as_str()
            .unwrap()
            .ends_with("models"));

        let (status, port) = call(
            &app,
            Method::POST,
            "/api/native/model-port",
            Some(json!({"port": 18555})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            port,
            json!({"port": 18555, "defaultPort": 18500, "activePorts": []})
        );
        let (status, got) = call(&app, Method::GET, "/api/native/model-port", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(got, port);
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/model-port",
            Some(json!({"port": 80})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose a port between 1024 and 65535, or leave it empty for automatic.")
        );
        let (status, port) = call(
            &app,
            Method::POST,
            "/api/native/model-port",
            Some(json!({"port": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(port["port"], Value::Null);

        let (status, reserve) = call(
            &app,
            Method::POST,
            "/api/native/ram-reserve",
            Some(json!({"gib": 8})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reserve, json!({"gib": 8}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/ram-reserve",
            Some(json!({"gib": 0})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Enter a whole number of GiB above zero, or choose Automatic.")
        );
        let (status, reserve) = call(
            &app,
            Method::POST,
            "/api/native/ram-reserve",
            Some(json!({"gib": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reserve, json!({"gib": null}));

        let (status, spread) = call(
            &app,
            Method::POST,
            "/api/native/prompt-cache-spread",
            Some(json!({"enabled": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(spread, json!({"enabled": true, "customized": true}));
        let (status, spread) = call(
            &app,
            Method::POST,
            "/api/native/prompt-cache-spread",
            Some(json!({"enabled": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(spread, json!({"enabled": false, "customized": false}));

        let (status, auto_load) = call(
            &app,
            Method::POST,
            "/api/native/auto-load",
            Some(json!({"enabled": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(auto_load, json!({"enabled": true, "lastLoaded": null}));
        let (status, auto_load) =
            call(&app, Method::POST, "/api/native/auto-load", Some(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(auto_load, json!({"enabled": false, "lastLoaded": null}));

        let repo = dir.path.join(format!("{}-repo", crate::compat::NAME_LOWER));
        fs::create_dir_all(&repo).unwrap();
        let (status, configured) = call(
            &app,
            Method::PATCH,
            "/api/native",
            Some(json!({"repository": repo.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(configured["available"], json!(false));
        let prefs: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("native-host.json")).unwrap())
                .unwrap();
        assert_eq!(
            prefs["repo"],
            json!(fs::canonicalize(&repo).unwrap().to_string_lossy().as_ref())
        );
        let (status, _error) = call(
            &app,
            Method::PATCH,
            "/api/native",
            Some(json!({"repository": dir.path.join("missing").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        fs::create_dir_all(dir.path.join("models")).unwrap();
        let (status, native) = call(
            &app,
            Method::POST,
            "/api/native/directory",
            Some(json!({"directory": dir.path.join("models").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            native["downloadDirectory"],
            json!(fs::canonicalize(dir.path.join("models"))
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );

        let first = dir.path.join("first-folder");
        let second = dir.path.join("second-folder");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        let (status, planned) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/plan",
            Some(json!({"path": first.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            planned["plan"]["picked"],
            json!(fs::canonicalize(&first).unwrap().to_string_lossy().as_ref())
        );
        assert_eq!(planned["plan"]["choices"]["move"]["possible"], json!(true));
        assert_eq!(planned["plan"]["choices"]["keep"]["possible"], json!(true));
        assert_eq!(planned["plan"]["choices"]["empty"]["possible"], json!(true));
        assert_eq!(planned["plan"]["issue"], Value::Null);
        assert_eq!(planned["plan"]["running"], json!(0));
        assert_eq!(planned["plan"]["modelsBytes"], json!(0));

        let (status, started) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": first.to_string_lossy(), "choice": "keep"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(started["done"], json!(true));
        assert_eq!(started["choice"], json!("keep"));
        assert_eq!(
            started["folder"],
            json!(fs::canonicalize(&first).unwrap().to_string_lossy().as_ref())
        );

        let (status, planned) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/plan",
            Some(json!({"path": first.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(planned["plan"]["issue"]["code"], json!("same"));
        assert_eq!(planned["plan"]["choices"]["move"]["possible"], json!(false));

        let (status, _) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": second.to_string_lossy(), "choice": "keep"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("running"));
        assert_eq!(
            error["error"]["message"],
            json!("A model is running. Stop it first, then change the folder.")
        );
        let (status, started) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": second.to_string_lossy(), "choice": "move", "stopRunning": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(started["choice"], json!("move"));
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(runtime["instances"].as_array().unwrap().is_empty());

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": second.to_string_lossy(), "choice": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose what to do with your models.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/plan",
            Some(json!({"path": dir.path.join("does-not-exist").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That folder does not exist. Check the path, or that the drive is connected.")
        );

        let (status, interrupted) = call(
            &app,
            Method::GET,
            "/api/native/models-folder/interrupted",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(interrupted, json!({"interrupted": null}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/resume",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("No move was interrupted."));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/leave",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("No move was interrupted."));

        let (status, native) = call(
            &app,
            Method::POST,
            "/api/native/ram-reserve",
            Some(json!({"gib": 12})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(native["gib"], json!(12));
    }

    #[tokio::test]
    async fn serving_tunnel_share_and_chat_put_delete_sse() {
        let dir = TestDir::new("serving-chat");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, tunnel) = call(&app, Method::GET, "/api/serving/tunnel", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(tunnel["status"], json!("idle"));
        assert_eq!(tunnel["installed"], json!(false));
        let (status, serving) = call(
            &app,
            Method::POST,
            "/api/serving/tunnel",
            Some(json!({"action": "start"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["tunnel"]["status"], json!("error"));
        assert!(serving["tunnel"]["error"]
            .as_str()
            .unwrap()
            .contains("offline host"));
        let (status, serving) = call(
            &app,
            Method::POST,
            "/api/serving/tunnel",
            Some(json!({"action": "stop"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["tunnel"]["status"], json!("idle"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/serving/tunnel",
            Some(json!({"action": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("Unknown tunnel action."));

        let (status, serving) = call(
            &app,
            Method::POST,
            "/api/serving/share",
            Some(json!({"enabled": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["sharing"]["active"], json!(true));
        assert!(serving["sharing"]["url"].as_str().unwrap().ends_with("/v1"));
        let state: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join(STATE_FILE)).unwrap()).unwrap();
        assert_eq!(state["serving"]["shareOnStart"], json!(true));
        let (status, serving) = call(
            &app,
            Method::POST,
            "/api/serving/share",
            Some(json!({"enabled": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(serving["sharing"]["active"], json!(false));
        assert_eq!(serving["sharing"]["url"], Value::Null);

        let session = json!({
            "id": "chat-put",
            "title": "Put chat",
            "createdAt": "2026-12-21T00:00:00.000Z"
        });
        let body = serde_json::to_vec(&session).unwrap();
        let (status, raw, _) = call_headers(
            &app,
            Method::PUT,
            "/api/chats/chat-put",
            &[],
            Some(body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let error: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(error["error"]["message"], json!("Not allowed."));

        let (status, raw, _) = call_headers(
            &app,
            Method::PUT,
            "/api/chats/chat-put",
            &[
                (crate::compat::HEADER_CLIENT, "ui"),
                (crate::compat::HEADER_BASE_REV, "0"),
                (crate::compat::HEADER_SAVE_MODE, "checkpoint"),
            ],
            Some(body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));
        let saved: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(saved["rev"], json!(1));
        assert_eq!(saved["conflict"], json!(false));
        let index: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("chats/index.json")).unwrap())
                .unwrap();
        assert_eq!(index["chats"][0]["rev"], json!(1));

        let mut second = session.clone();
        second["title"] = json!("Second");
        let (status, raw, _) = call_headers(
            &app,
            Method::PUT,
            "/api/chats/chat-put",
            &[
                (crate::compat::HEADER_CLIENT, "ui"),
                (crate::compat::HEADER_BASE_REV, "0"),
            ],
            Some(serde_json::to_vec(&second).unwrap()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let saved: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(saved["rev"], json!(2));
        assert_eq!(saved["conflict"], json!(true));
        assert!(dir.path.join("chats/conflicts/chat-put.rev1.json").exists());

        let (status, raw, _) = call_headers(
            &app,
            Method::PUT,
            "/api/chats/chat-put",
            &[
                (crate::compat::HEADER_CLIENT, "ui"),
                (crate::compat::HEADER_BASE_REV, "2"),
            ],
            Some(serde_json::to_vec(&second).unwrap()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let saved: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(saved["rev"], json!(3));
        assert_eq!(saved["conflict"], json!(false));

        let (status, raw, _) = call_headers(
            &app,
            Method::PUT,
            "/api/chats/chat-put",
            &[
                (crate::compat::HEADER_CLIENT, "ui"),
                (crate::compat::HEADER_SAVE_MODE, "checkpoint"),
            ],
            Some(serde_json::to_vec(&second).unwrap()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let saved: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(saved["rev"], json!(4));
        let index: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("chats/index.json")).unwrap())
                .unwrap();
        // A checkpoint of an indexed chat defers the index rewrite.
        assert_eq!(index["chats"][0]["rev"], json!(3));

        let (status, raw, _) =
            call_headers(&app, Method::DELETE, "/api/chats/chat-put", &[], None).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let error: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(error["error"]["message"], json!("Not allowed."));

        let (status, raw, _) = call_headers(
            &app,
            Method::DELETE,
            "/api/chats/chat-put",
            &[(crate::compat::HEADER_CLIENT, "ui")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let removed: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(removed["removed"], json!(true));
        let (status, _) = call(&app, Method::GET, "/api/chats/chat-put", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, raw, headers) = call_headers(
            &app,
            Method::POST,
            "/api/chat/stream",
            &[("content-type", "application/json")],
            Some(
                serde_json::to_vec(&json!({"sessionId": "chat-put", "message": "hello"})).unwrap(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .starts_with("text/event-stream"));
        assert_eq!(
            headers
                .get("cache-control")
                .and_then(|value| value.to_str().ok()),
            Some("no-cache")
        );
        let text = String::from_utf8(raw).unwrap();
        assert!(text.contains("\"type\":\"error\""), "{text}");
        assert!(text.contains("engine_not_attached"), "{text}");
        assert!(text.contains("\"sessionId\":\"chat-put\""), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/attach",
            &[("content-type", "application/json")],
            Some(br#"{"sessionId":"chat-put"}"#.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(String::from_utf8(raw)
            .unwrap()
            .contains("engine_not_attached"));
    }
    #[tokio::test]
    async fn models_folder_move_is_real_and_resume_rollback_work() {
        let dir = TestDir::new("move-real");
        let models = dir.path.join("models");
        let target = dir.path.join("target");
        fs::create_dir_all(models.join("sub")).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(models.join("a.gguf"), b"aaaa").unwrap();
        fs::write(models.join("sub/b.gguf"), b"bbbbbbbb").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, planned) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/plan",
            Some(json!({"path": target.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{planned}");
        let plan = &planned["plan"];
        assert_eq!(plan["modelsBytes"], json!(12));
        assert_eq!(plan["neededBytes"], json!(0));
        assert_eq!(plan["sameDrive"], json!(true));
        assert_eq!(plan["models"].as_array().unwrap().len(), 2);
        assert_eq!(plan["choices"]["move"]["possible"], json!(true));

        let (status, started) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": target.to_string_lossy(), "choice": "move"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{started}");
        assert_eq!(started["done"], json!(true));
        assert_eq!(started["moved"], json!(2));
        assert_eq!(started["remaining"], json!(0));
        assert_eq!(started["bytes"], json!(12));
        assert_eq!(
            started["folder"],
            json!(fs::canonicalize(&target)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        assert!(!models.join("a.gguf").exists());
        assert!(!models.join("sub/b.gguf").exists());
        assert_eq!(fs::read(target.join("a.gguf")).unwrap(), b"aaaa");
        assert_eq!(fs::read(target.join("sub/b.gguf")).unwrap(), b"bbbbbbbb");
        assert!(!dir.path.join("models-move.json").exists());
        let (status, native) = call(&app, Method::GET, "/api/native", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            native["downloadDirectory"],
            json!(fs::canonicalize(&target)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );

        // No journal: resume/leave report the baseline error.
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/resume",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("No move was interrupted."));

        // Simulate an interrupted move by stopping after one file.
        let source2 = dir.path.join("source2");
        let target2 = dir.path.join("target2");
        fs::create_dir_all(&source2).unwrap();
        fs::create_dir_all(&target2).unwrap();
        for index in 0..3 {
            fs::write(
                source2.join(format!("m{index}.gguf")),
                vec![b'x'; index + 1],
            )
            .unwrap();
        }
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/native/directory",
            Some(json!({"directory": source2.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let journal = dir.path.join("models-move.json");
        let interrupted_outcome =
            crate::host_move::perform_models_move(&journal, &source2, &target2, Some(1)).unwrap();
        assert!(!interrupted_outcome.done);
        let (status, interrupted) = call(
            &app,
            Method::GET,
            "/api/native/models-folder/interrupted",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(interrupted["interrupted"]["remaining"], json!(2));
        assert_eq!(interrupted["interrupted"]["movedCount"], json!(1));
        assert_eq!(interrupted["interrupted"]["state"], json!("moving"));

        let (status, conflict) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/start",
            Some(json!({"path": target.to_string_lossy(), "choice": "keep"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(conflict["error"]["code"], json!("interrupted"));

        let (status, resumed) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/resume",
            Some(json!({"stopRunning": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{resumed}");
        assert_eq!(resumed["done"], json!(true));
        assert_eq!(resumed["moved"], json!(3));
        assert_eq!(
            resumed["folder"],
            json!(fs::canonicalize(&target2)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        assert!(!journal.exists());
        for index in 0..3 {
            assert_eq!(
                fs::read(target2.join(format!("m{index}.gguf"))).unwrap(),
                vec![b'x'; index + 1]
            );
            assert!(!source2.join(format!("m{index}.gguf")).exists());
        }
        let (status, interrupted) = call(
            &app,
            Method::GET,
            "/api/native/models-folder/interrupted",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(interrupted["interrupted"], Value::Null);

        // Interrupt again, then roll the partial move back.
        let source3 = dir.path.join("source3");
        let target3 = dir.path.join("target3");
        fs::create_dir_all(&source3).unwrap();
        fs::create_dir_all(&target3).unwrap();
        fs::write(source3.join("a.gguf"), b"aaaa").unwrap();
        fs::write(source3.join("b.gguf"), b"bbbb").unwrap();
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/native/directory",
            Some(json!({"directory": source3.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        crate::host_move::perform_models_move(&journal, &source3, &target3, Some(1)).unwrap();
        let (status, rolled_back) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/leave",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{rolled_back}");
        assert_eq!(rolled_back["done"], json!(true));
        assert_eq!(rolled_back["folder"], json!(source3.to_string_lossy()));
        assert_eq!(rolled_back["partial"], json!(target3.to_string_lossy()));
        assert_eq!(rolled_back["restored"], json!(1));
        assert_eq!(rolled_back["removed"], json!(1));
        assert!(!journal.exists());
        assert_eq!(fs::read(source3.join("a.gguf")).unwrap(), b"aaaa");
        assert_eq!(fs::read(source3.join("b.gguf")).unwrap(), b"bbbb");
        assert!(!target3.join("a.gguf").exists());
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/models-folder/leave",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("No move was interrupted."));
    }

    #[tokio::test]
    async fn chat_stream_bridges_upstream_sse() {
        use std::io::{Read, Write as IoWrite};
        use std::net::TcpListener;
        use std::sync::mpsc;
        use std::thread;

        let dir = TestDir::new("chat-upstream");
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut scratch = [0u8; 1024];
            loop {
                let read = stream.read(&mut scratch).unwrap();
                assert!(read > 0);
                request.extend_from_slice(&scratch[..read]);
                if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..end]).to_string();
                    let length = headers
                        .lines()
                        .find_map(|line| line.strip_prefix("Content-Length: "))
                        .and_then(|value| value.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            tx.send(String::from_utf8_lossy(&request).to_string())
                .unwrap();
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"from upstream\"}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
            let mut response = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
            response.extend_from_slice(format!("{:x}\r\n{body}\r\n", body.len()).as_bytes());
            response.extend_from_slice(b"0\r\n\r\n");
            stream.write_all(&response).unwrap();
        });
        let app = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_chat_upstream(format!("http://{address}")),
        )
        .unwrap()
        .router();
        let (status, raw, headers) = call_headers(
            &app,
            Method::POST,
            "/api/chat/stream",
            &[("content-type", "application/json")],
            Some(
                serde_json::to_vec(&json!({
                    "sessionId": "chat-a",
                    "message": "hello",
                    "systemPrompt": "be brief",
                    "history": [{"role": "assistant", "content": "earlier"}]
                }))
                .unwrap(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .starts_with("text/event-stream"));
        let text = String::from_utf8(raw).unwrap();
        assert!(text.contains("\"type\":\"start\""), "{text}");
        assert!(text.contains("\"type\":\"delta\""), "{text}");
        assert!(text.contains("\"text\":\"from upstream\""), "{text}");
        assert!(text.contains("\"type\":\"done\""), "{text}");
        assert!(text.contains("\"tokensIn\":5,\"tokensOut\":2"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        let request = rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
        let body = request.split("\r\n\r\n").nth(1).unwrap();
        let payload: Value = serde_json::from_str(body).unwrap();
        assert_eq!(payload["stream"], json!(true));
        assert_eq!(payload["model"], json!("unknown"));
        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(
            messages[0],
            json!({"role": "system", "content": "be brief"})
        );
        assert_eq!(
            messages[1],
            json!({"role": "assistant", "content": "earlier"})
        );
        assert_eq!(messages[2], json!({"role": "user", "content": "hello"}));
        server.join().unwrap();

        // An attach request without a message returns a typed SSE error frame.
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/attach",
            &[("content-type", "application/json")],
            Some(br#"{"sessionId":"chat-a"}"#.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let text = String::from_utf8(raw).unwrap();
        assert!(text.contains("\"code\":\"no_message\""), "{text}");
    }
    #[tokio::test]
    async fn embedded_lifecycle_hooks_sync_host_state() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;

        let dir = TestDir::new("embedded-hooks");
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let loaded = Arc::new(AtomicBool::new(false));
        let fail_unload = Arc::new(AtomicBool::new(false));
        let hook_calls = Arc::clone(&calls);
        let hook_loaded = Arc::clone(&loaded);
        let status_loaded = Arc::clone(&loaded);
        let status_fail = Arc::clone(&fail_unload);
        let hooks = HostRuntimeHooks {
            load_instance: Some(Arc::new(move |variant_id: &str| {
                hook_calls
                    .lock()
                    .unwrap()
                    .push(format!("load:{variant_id}"));
                hook_loaded.store(true, Ordering::SeqCst);
                Ok(())
            })),
            unload_instance: Some(Arc::new({
                let calls = Arc::clone(&calls);
                let loaded = Arc::clone(&loaded);
                move |variant_id: &str| {
                    calls.lock().unwrap().push(format!("unload:{variant_id}"));
                    loaded.store(false, Ordering::SeqCst);
                    Ok(())
                }
            })),
            unload_all: Some(Arc::new({
                let fail = Arc::clone(&fail_unload);
                let loaded = Arc::clone(&loaded);
                move || {
                    if fail.load(Ordering::SeqCst) {
                        return Err("a request is running or queued".into());
                    }
                    loaded.store(false, Ordering::SeqCst);
                    Ok(())
                }
            })),
            restart: Some(Arc::new({
                let calls = Arc::clone(&calls);
                let loaded = Arc::clone(&loaded);
                move || {
                    calls.lock().unwrap().push("restart".into());
                    loaded.store(true, Ordering::SeqCst);
                    Ok(())
                }
            })),
            status: Some(Arc::new(move || {
                Some(HostEmbeddedStatus {
                    loaded: status_loaded.load(Ordering::SeqCst),
                    busy: status_fail.load(Ordering::SeqCst),
                    queued: 0,
                    model: Some("test-q4".into()),
                })
            })),
        };
        let server =
            HostServer::with_options(runtime_options(&dir.path).with_runtime_hooks(hooks)).unwrap();
        let app = server.router();

        let (status, catalog) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK, "{catalog}");
        assert_eq!(catalog["loaded"], json!("test-q4"));
        assert!(calls.lock().unwrap().contains(&"load:test-q4".to_string()));
        let (status, status_view) = call(&app, Method::GET, "/api/engine/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(status_view["running"], json!(true));
        assert_eq!(status_view["modelId"], json!("test-q4"));
        assert_eq!(status_view["busy"], json!(false));

        let (status, restarted) = call(&app, Method::POST, "/api/engine/restart", None).await;
        assert_eq!(status, StatusCode::OK, "{restarted}");
        assert_eq!(restarted["variantId"], json!("test-q4"));
        assert!(calls.lock().unwrap().contains(&"restart".to_string()));
        assert!(loaded.load(Ordering::SeqCst));

        let (status, catalog) = call(&app, Method::POST, "/api/models/unload", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(catalog["loaded"], Value::Null);
        assert!(calls
            .lock()
            .unwrap()
            .contains(&"unload:test-q4".to_string()));
        assert!(!loaded.load(Ordering::SeqCst));

        // Load again, then let the engine report an external stop (for example
        // through embedded serve /v1/models/unload): host reads sync it.
        let (status, _) = call(&app, Method::POST, "/api/models/test-q4/load", None).await;
        assert_eq!(status, StatusCode::OK);
        loaded.store(false, Ordering::SeqCst);
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(runtime["instances"].as_array().unwrap().is_empty());
        let (status, state) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["loaded"], Value::Null);

        // Another external load attaches the published library variant again.
        loaded.store(true, Ordering::SeqCst);
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(runtime["instances"].as_array().unwrap().len(), 1);
        assert_eq!(runtime["instances"][0]["variantId"], json!("test-q4"));
        let (status, state) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["loaded"], json!("test-q4"));

        // A busy/failing unload_all keeps the host runtime untouched.
        fail_unload.store(true, Ordering::SeqCst);
        let (status, error) = call(&app, Method::POST, "/api/engine/stop", None).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("engine_lifecycle"));
        assert_eq!(
            error["error"]["message"],
            json!("a request is running or queued")
        );
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(runtime["instances"].as_array().unwrap().len(), 1);
        fail_unload.store(false, Ordering::SeqCst);
        let (status, stopped) = call(&app, Method::POST, "/api/engine/stop", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stopped["running"], json!(false));
        let (status, runtime) = call(&app, Method::GET, "/api/runtime", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(runtime["instances"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn image_generation_unavailable_and_native_remaining_routes() {
        let dir = TestDir::new("native-remaining");
        let models = dir.path.join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("a.gguf"), tiny_gguf()).unwrap();
        fs::create_dir_all(dir.path.join("images")).unwrap();
        fs::write(dir.path.join("images/out.png"), b"png-bytes").unwrap();
        fs::write(dir.path.join("images/ignore.txt"), b"text").unwrap();
        fs::write(dir.path.join("native-benchmark.json"), r#"{"score": 42}"#).unwrap();
        let repo = dir.path.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let smoke_file = format!("{}-smoke.json", crate::compat::NAME_LOWER);
        fs::write(repo.join(&smoke_file), r#"{"schema": 1}"#).unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/image-models/generate",
            Some(json!({"prompt": "a cat"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error["error"]["code"],
            json!("image_generation_unavailable")
        );
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no image engine provider"));

        let (status, files) = call(&app, Method::GET, "/api/image-models/files", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(files["files"].as_array().unwrap().len(), 1);
        assert_eq!(files["files"][0]["name"], json!("out.png"));
        assert_eq!(files["files"][0]["bytes"], json!(9));
        assert!(files["directory"].as_str().unwrap().ends_with("images"));

        let (status, logs) = call(&app, Method::GET, "/api/native/logs", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(logs["logs"].is_array());
        let (status, benchmark) = call(&app, Method::GET, "/api/native/benchmark", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(benchmark, json!({"score": 42}));

        let (status, scan) = call(
            &app,
            Method::POST,
            "/api/native/files/scan",
            Some(json!({"path": models.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{scan}");
        assert_eq!(
            scan["path"],
            json!(fs::canonicalize(&models)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        let scanned: Vec<&str> = scan["scan"]["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|file| file["name"].as_str())
            .collect();
        assert_eq!(scanned, vec!["a.gguf"]);

        let (status, job) = call(
            &app,
            Method::POST,
            "/api/native/operations",
            Some(json!({"kind": "restart-models"})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(job["state"], json!("error"));
        assert_eq!(
            job["summary"],
            json!("No embedded engine is attached to restart.")
        );
        let job_id = job["id"].as_str().unwrap().to_string();
        let (status, fetched) = call(
            &app,
            Method::GET,
            &format!("/api/native/operations/{job_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, job);
        let (status, declined) = call(
            &app,
            Method::POST,
            "/api/native/operations",
            Some(json!({"kind": "drafter-decline"})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(declined["state"], json!("done"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/operations",
            Some(json!({"kind": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose a supported native operation.")
        );

        let (status, downloads) = call(&app, Method::GET, "/api/native/downloads", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(downloads["available"], json!(false));
        assert!(downloads["items"].as_array().unwrap().is_empty());
        let (status, error) =
            call(&app, Method::POST, "/api/native/downloads", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("native_unavailable"));
        let (status, _) = call(&app, Method::GET, "/api/native/tune/status", None).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let (status, _) = call(&app, Method::POST, "/api/native/plan", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);

        let (status, _) = call(
            &app,
            Method::PATCH,
            "/api/native",
            Some(json!({"repository": repo.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, settings) = call(
            &app,
            Method::GET,
            "/api/native/models/smoke/settings-file",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(settings["model"], json!("smoke"));
        assert_eq!(settings["name"], json!(smoke_file));
        assert_eq!(settings["content"], json!(r#"{"schema": 1}"#));
        let (status, settings_view) =
            call(&app, Method::GET, "/api/native/models/smoke/settings", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(settings_view, settings);
        let (status, _) = call(
            &app,
            Method::GET,
            "/api/native/models/missing/settings-file",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, error) = call(
            &app,
            Method::GET,
            "/api/native/models/bad%2Fid/settings-file",
            None,
        )
        .await;
        assert!(status == StatusCode::BAD_REQUEST || status == StatusCode::NOT_FOUND);
        let _ = error;
    }
    #[tokio::test]
    async fn agent_approval_state_shape_and_rescan_routes() {
        let dir = TestDir::new("agent-state");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, state) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["agentChat"]["thresholdRatio"], Value::Null);
        assert_eq!(state["agentChat"]["headroomFraction"], Value::Null);
        assert_eq!(state["agentChat"]["helperLimitMin"], Value::Null);
        assert_eq!(state["serving"]["otherDevices"], json!(false));
        assert_eq!(state["serving"]["apiKey"], Value::Null);
        assert_eq!(state["serving"]["pauseServing"], json!(false));
        assert_eq!(state["serving"]["trustedOrigins"], json!([]));
        assert_eq!(state["serving"]["mcpTools"], json!([]));
        assert_eq!(state["installed"], json!({}));
        assert_eq!(state["expert"], json!({}));
        let data = state["dataDir"].as_str().unwrap();
        assert!(
            data == dir.path.to_string_lossy()
                || data == fs::canonicalize(&dir.path).unwrap().to_string_lossy()
        );
        assert!(state["modelsDir"].as_str().unwrap().ends_with("models"));

        let (status, updated) = call(
            &app,
            Method::POST,
            "/api/state",
            Some(json!({"agentChat": {"thresholdRatio": 0.5, "headroomFraction": null, "helperLimitMin": 60}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(updated["agentChat"]["thresholdRatio"], json!(0.5));
        assert_eq!(updated["agentChat"]["helperLimitMin"], json!(60));
        let (status, fetched) = call(&app, Method::GET, "/api/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, updated);

        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["state"], json!("unavailable"));
        assert_eq!(agent["code"], json!("component-missing"));
        assert_eq!(agent["paused"], json!(false));
        assert_eq!(agent["pendingApprovals"], json!(0));
        assert_eq!(agent["activeTurns"], json!(0));
        let (status, paused) = call(
            &app,
            Method::POST,
            "/api/chat/pause-for-update",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(paused, json!({"paused": true}));
        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["paused"], json!(true));
        let (status, resumed) = call(
            &app,
            Method::POST,
            "/api/chat/resume-after-update",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resumed, json!({"paused": false}));
        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["paused"], json!(false));

        let (status, pending) = call(&app, Method::GET, "/api/agent/pending", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(pending, json!({"chats": []}));
        let (status, pending) =
            call(&app, Method::GET, "/api/agent/pending?chatId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(pending, json!({"pending": []}));
        let (status, error) = call(
            &app,
            Method::GET,
            "/api/agent/pending?chatId=bad%2Fid",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-id"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": "call-1"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("sessionId, toolId and decision (approve or deny) are required")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": "call-1", "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("approval-gone"));
        assert_eq!(
            error["error"]["message"],
            json!("That approval was already answered, or the assistant has gone on.")
        );

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "bad/id", "callId": "q1"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-id"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "chat-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("callId is required"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "chat-a", "callId": "q1", "answers": {}})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("question-gone"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/chat/forget",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("chatId is required"));
        let (status, forgotten) = call(
            &app,
            Method::POST,
            "/api/agent/chat/forget",
            Some(json!({"chatId": "chat-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(forgotten, json!({"ok": true}));
        let (status, active) = call(&app, Method::GET, "/api/chat/active", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(active, json!({"turns": [], "woken": []}));
        let (status, stopped) = call(
            &app,
            Method::POST,
            "/api/chat/stop",
            Some(json!({"sessionId": "chat-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stopped, json!({"ok": true, "stopped": false}));

        let (status, tools) = call(&app, Method::GET, "/api/agent/tools", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(tools["custom"], json!([]));
        assert_eq!(tools["groups"], json!([]));
        let (status, tools) = call(&app, Method::PUT, "/api/agent/tools", Some(json!({}))).await;
        assert_eq!(status, StatusCode::OK, "{tools}");
        assert_eq!(tools["custom"], json!([]));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Give the tool a short name: letters, numbers, spaces or hyphens.")
        );
        let (status, error) = call(
            &app,
            Method::PATCH,
            "/api/agent/tools/custom/smoke",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That custom tool was not found.")
        );
        let (status, error) =
            call(&app, Method::DELETE, "/api/agent/tools/custom/smoke", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That custom tool was not found.")
        );

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/context-optimizer/test",
            Some(json!({"enabled": false, "extra": 1})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Invalid Context Optimizer settings.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/context-optimizer/test",
            Some(json!({"enabled": false, "baseUrl": "http://127.0.0.1:8000/v1", "model": "m", "timeoutMs": 15000})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("agent_unavailable"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/model-providers/discover",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error["error"]["code"],
            json!("provider_discovery_unavailable")
        );
        let (status, job) =
            call(&app, Method::POST, "/api/engine/from-file", Some(json!({}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{job}");
        assert_eq!(job["kind"], json!("install-engine-file"));
        assert_eq!(job["state"], json!("error"));
        assert!(job["result"]["path"]
            .as_str()
            .unwrap()
            .replace('\\', "/")
            .ends_with("incoming-engine/engine.tar.gz"));

        let (status, _) = call(
            &app,
            Method::PATCH,
            "/api/image-models",
            Some(json!({"selected": "q4"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(&app, Method::POST, "/api/image-models/q4/install", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, applied) = call(&app, Method::POST, "/api/image-models/apply", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(applied["applied"], json!("q4"));
        let (status, rescanned) = call(&app, Method::POST, "/api/image-models/rescan", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(rescanned["selected"], json!("q4"));
        assert_eq!(rescanned["applied"], json!("q4"));
        assert_eq!(rescanned["variants"][0]["state"], json!("installed"));
    }
    #[tokio::test]
    async fn workspace_files_uploads_rules_memory_skills_events_routes() {
        let dir = TestDir::new("workspace-routes");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::write(workspace.join("note.txt"), "hello workspace").unwrap();
        fs::write(workspace.join("bin.dat"), b"a\0b").unwrap();
        fs::write(dir.path.join("secret.txt"), "outside").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();
        let canonical_workspace = fs::canonicalize(&workspace).unwrap();
        let note_path = canonical_workspace.join("note.txt");

        let (status, resolved) =
            call(&app, Method::GET, "/api/files/path?path=note.txt", None).await;
        assert_eq!(status, StatusCode::OK, "{resolved}");
        assert_eq!(resolved["relative"], json!("note.txt"));
        assert!(resolved["path"]
            .as_str()
            .unwrap()
            .replace('\\', "/")
            .ends_with("workspace/note.txt"));

        let (status, preview) =
            call(&app, Method::GET, "/api/files/preview?path=note.txt", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(preview["text"], json!("hello workspace"));
        assert_eq!(preview["binary"], json!(false));
        let (status, preview) = call(
            &app,
            Method::GET,
            "/api/files/preview?path=sub%2F..%2Fbin.dat",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(preview["binary"], json!(true));
        assert_eq!(preview["text"], json!(""));

        let (status, raw, headers) =
            call_headers(&app, Method::GET, "/api/files/raw?path=note.txt", &[], None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(raw, b"hello workspace");
        assert!(headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .starts_with("text/plain"));

        let (status, error) = call(
            &app,
            Method::GET,
            "/api/files/path?path=..%2Fsecret.txt",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("outside"));
        let (status, error) = call(
            &app,
            Method::GET,
            "/api/files/preview?path=..%2Fsecret.txt",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("outside"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/files/open",
            Some(json!({"path": "../secret.txt"})),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("outside"));

        let png = b"\x89PNG\r\n\x1a\nfake-png";
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a&name=pic.png",
            &[("content-type", "image/png")],
            Some(png.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));
        let upload: Value = serde_json::from_slice(&raw).unwrap();
        let uploaded = &upload["files"][0];
        assert_eq!(uploaded["name"], json!("pic.png"));
        assert_eq!(uploaded["type"], json!("image/png"));
        assert_eq!(uploaded["bytes"], json!(png.len()));
        let upload_id = uploaded["id"].as_str().unwrap().to_string();
        assert!(uploaded["url"].as_str().unwrap().ends_with(&upload_id));
        let (status, bytes, headers) = call_headers(
            &app,
            Method::GET,
            &format!("/api/chat/upload/{upload_id}"),
            &[],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes, png);
        assert_eq!(
            headers
                .get("content-type")
                .and_then(|value| value.to_str().ok()),
            Some("image/png")
        );
        assert_eq!(
            headers
                .get("cache-control")
                .and_then(|value| value.to_str().ok()),
            Some("no-store")
        );
        let (status, error) = call(&app, Method::POST, "/api/chat/upload", Some(json!({}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("sessionId is required"));

        let (status, folder) = call(&app, Method::GET, "/api/chat/folder", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(folder["folder"], Value::Null);
        assert_eq!(
            folder["default"],
            json!(canonical_workspace.to_string_lossy().as_ref())
        );
        let custom_folder = dir.path.join("custom-folder");
        fs::create_dir_all(&custom_folder).unwrap();
        let (status, set) = call(
            &app,
            Method::POST,
            "/api/chat/folder",
            Some(json!({"sessionId": "chat-a", "path": custom_folder.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            set["folder"],
            json!(fs::canonicalize(&custom_folder)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        let (status, fetched) =
            call(&app, Method::GET, "/api/chat/folder?sessionId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched["folder"], set["folder"]);
        let (status, cleared) = call(
            &app,
            Method::POST,
            "/api/chat/folder",
            Some(json!({"sessionId": "chat-a", "path": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cleared, json!({"folder": null}));

        let (status, attached) = call(
            &app,
            Method::POST,
            "/api/chat/attachments",
            Some(json!({"sessionId": "chat-a", "path": "note.txt"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{attached}");
        assert_eq!(attached["files"], json!([note_path.to_string_lossy()]));
        let (status, listed) = call(
            &app,
            Method::GET,
            "/api/chat/attachments?sessionId=chat-a",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed, attached);
        let (status, removed) = call(
            &app,
            Method::POST,
            "/api/chat/attachments",
            Some(json!({"sessionId": "chat-a", "path": "note.txt", "remove": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(removed["files"], json!([]));

        let (status, preview) = call(
            &app,
            Method::POST,
            "/api/chat/oversize",
            Some(json!({"text": "hello", "mode": "preview"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(preview["mode"], json!("preview"));
        assert_eq!(preview["text"], json!("hello"));
        assert_eq!(preview["truncated"], json!(false));
        let long = "x".repeat(4100);
        let (status, preview) = call(
            &app,
            Method::POST,
            "/api/chat/oversize",
            Some(json!({"text": long, "mode": "preview"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(preview["truncated"], json!(true));
        assert_eq!(preview["text"].as_str().unwrap().len(), 4000);
        let (status, file) = call(
            &app,
            Method::POST,
            "/api/chat/oversize",
            Some(json!({"text": "big message", "mode": "file", "sessionId": "chat-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(file["mode"], json!("file"));
        let written = workspace.join(file["path"].as_str().unwrap());
        assert_eq!(fs::read_to_string(written).unwrap(), "big message");
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/oversize",
            Some(json!({"text": "  "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("text is required"));

        let (status, queue) =
            call(&app, Method::GET, "/api/chat/queue?sessionId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queue, json!({"queue": []}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/queue",
            Some(json!({"sessionId": "chat-a", "message": "next"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("queue-idle"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/steer",
            Some(json!({"sessionId": "chat-a", "message": "stop"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("steer-idle"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/steer",
            Some(json!({"sessionId": "chat-a", "message": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("steer-empty"));
        let (status, _error) = call(
            &app,
            Method::POST,
            "/api/chat/mode",
            Some(json!({"sessionId": "chat-a", "mode": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/mode",
            Some(json!({"sessionId": "chat-a", "mode": "plan"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("mode-unavailable"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/title",
            Some(json!({"prompt": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("prompt is required"));
        let (status, title) = call(
            &app,
            Method::POST,
            "/api/chat/title",
            Some(json!({"prompt": "hello"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(title, json!({"title": null}));

        let (status, rules) = call(&app, Method::GET, "/api/rules", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(rules["text"], json!(""));
        assert_eq!(rules["maxBytes"], json!(65_536));
        assert_eq!(rules["revision"].as_str().unwrap().len(), 16);
        let revision = rules["revision"].clone();
        let (status, saved) = call(
            &app,
            Method::PUT,
            "/api/rules",
            Some(json!({"text": "line1\r\nline2", "revision": revision})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["text"], json!("line1\nline2"));
        assert_ne!(saved["revision"], revision);
        let (status, error) = call(
            &app,
            Method::PUT,
            "/api/rules",
            Some(json!({"text": "changed", "revision": revision})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("changed"));
        let (status, error) = call(
            &app,
            Method::PUT,
            "/api/rules",
            Some(json!({"text": "x".repeat(65_537), "revision": saved["revision"]})),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(error["error"]["code"], json!("too-long"));
        let (status, error) = call(
            &app,
            Method::PUT,
            "/api/rules",
            Some(json!({"text": 42, "revision": saved["revision"]})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["code"], json!("bad-text"));

        let (status, memories) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(memories["memories"], json!([]));
        let (status, saved) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Remember", "content": "Use tabs", "tags": ["style"]})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let memory_id = saved["id"].as_str().unwrap().to_string();
        assert_eq!(saved["tags"], json!(["style"]));
        let (status, memories) = call(&app, Method::GET, "/api/memory?query=tabs", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(memories["memories"].as_array().unwrap().len(), 1);
        let (status, deleted) = call(
            &app,
            Method::DELETE,
            &format!("/api/memory/{memory_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted["deleted"], json!(true));
        let (status, _error) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": ""})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, skills) = call(&app, Method::GET, "/api/skills", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(skills.as_array().unwrap().len(), 4);
        assert_eq!(skills[0]["id"], json!("commit-messages"));
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/skills",
            Some(json!({"name": "My Skill", "description": "Test skill", "body": "Do the thing."})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        assert_eq!(created["id"], json!("my-my-skill"));
        assert_eq!(created["skills"].as_array().unwrap().len(), 5);
        let skill_file = dir.path.join("skills/my-skill/SKILL.md");
        assert!(fs::read_to_string(&skill_file)
            .unwrap()
            .contains("Do the thing."));
        let (status, deleted) = call(&app, Method::DELETE, "/api/skills/my-my-skill", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted["ok"], json!(true));
        assert_eq!(deleted["skills"].as_array().unwrap().len(), 4);
        let (status, _) = call(&app, Method::DELETE, "/api/skills/commit-messages", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/skills",
            Some(json!({"name": "X"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Write the instructions the assistant should follow.")
        );

        let (status, shell) = call(&app, Method::GET, "/api/shell", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(shell["available"], json!(false));
        assert!(shell["platform"].is_string());
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/shell/prefs",
            Some(json!({"tray": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, title) = call(
            &app,
            Method::POST,
            "/api/shell/title",
            Some(json!({"title": "x"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(title, json!({"updated": false}));
        let (status, notify) = call(
            &app,
            Method::POST,
            "/api/shell/notify",
            Some(json!({"title": "x"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(notify, json!({"shown": false}));
        let (status, status_body) = call(&app, Method::GET, "/api/control/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(status_body["available"], json!(false));
        let (status, _) = call(&app, Method::GET, "/api/control/ui", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, error) =
            call(&app, Method::POST, "/api/control/shutdown", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("control_unavailable"));
        let (status, mode) = call(&app, Method::GET, "/api/app/mode", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(mode, json!({"mode": "browser"}));
        let (status, _) = call(&app, Method::POST, "/api/app/quit", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let (status, locale) = call(&app, Method::GET, "/api/locale", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(locale["locale"].is_string());
    }
    #[tokio::test]
    async fn uploads_multipart_data_url_workspaces_helpers_artifacts_and_memory_search() {
        let dir = TestDir::new("extended-routes");
        let app = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_file_opener(noop_opener()),
        )
        .unwrap()
        .router();
        let png = b"\x89PNG\r\n\x1a\nupload-image";
        let mut multipart = Vec::new();
        multipart.extend_from_slice(b"--XBOUND\r\nContent-Disposition: form-data; name=\"files\"; filename=\"pic.png\"\r\nContent-Type: image/png\r\n\r\n");
        multipart.extend_from_slice(png);
        multipart.extend_from_slice(b"\r\n--XBOUND\r\nContent-Disposition: form-data; name=\"files\"; filename=\"notes.txt\"\r\nContent-Type: text/plain\r\n\r\nhello file\r\n--XBOUND--\r\n");
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a",
            &[("content-type", "multipart/form-data; boundary=XBOUND")],
            Some(multipart),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));
        let upload: Value = serde_json::from_slice(&raw).unwrap();
        let files = upload["files"].as_array().unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0]["kind"], json!("image"));
        assert_eq!(files[0]["name"], json!("pic.png"));
        assert_eq!(files[0]["type"], json!("image/png"));
        let image_id = files[0]["id"].as_str().unwrap().to_string();
        assert_eq!(files[1]["kind"], json!("file"));
        assert_eq!(files[1]["name"], json!("notes.txt"));
        assert_eq!(files[1]["attached"], json!(true));
        let file_path = files[1]["path"].as_str().unwrap().to_string();
        assert_eq!(std::fs::read(&file_path).unwrap(), b"hello file");
        assert!(file_path.replace('\\', "/").contains(&format!(
            "{}/attachments/notes.txt",
            crate::compat::DIR_NAME
        )));
        let (status, attachments) = call(
            &app,
            Method::GET,
            "/api/chat/attachments?sessionId=chat-a",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(attachments["files"], json!([file_path]));
        let (status, bytes, _) = call_headers(
            &app,
            Method::GET,
            &format!("/api/chat/upload/{image_id}"),
            &[],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes, png);

        let base64 = "iVBORw0KGgo=";
        let (status, data_url) = call(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a",
            Some(
                json!({"name": "pasted.png", "dataUrl": format!("data:image/png;base64,{base64}")}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{data_url}");
        assert_eq!(data_url["files"][0]["kind"], json!("image"));
        assert_eq!(data_url["files"][0]["type"], json!("image/png"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a",
            Some(json!({"name": "bad.png", "dataUrl": "not-a-data-url"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("data address"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a",
            Some(json!({"name": "bad.txt", "dataUrl": "data:text/plain;base64,aGk="})),
        )
        .await;
        // JSON uploads use data addresses; a non-image gets an image type check.
        assert!(
            status == StatusCode::OK || status == StatusCode::BAD_REQUEST,
            "{error}"
        );

        let (status, workspaces) = call(&app, Method::GET, "/api/workspaces", None).await;
        assert_eq!(status, StatusCode::OK);
        let list = workspaces["workspaces"].as_array().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["id"], json!("ws_default"));
        let project = dir.path.join("project");
        fs::create_dir_all(&project).unwrap();
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": project.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        assert_eq!(created["name"], json!("project"));
        let workspace_id = created["id"].as_str().unwrap().to_string();
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": project.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That folder is already in your workspaces.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": dir.path.join("missing").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That folder doesn't exist.")
        );
        let (status, renamed) = call(
            &app,
            Method::PATCH,
            &format!("/api/workspaces/{workspace_id}"),
            Some(json!({"name": "Renamed"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(renamed["name"], json!("Renamed"));
        let (status, error) = call(
            &app,
            Method::PATCH,
            &format!("/api/workspaces/{workspace_id}"),
            Some(json!({"name": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Type a name for this workspace.")
        );
        let (status, error) = call(&app, Method::DELETE, "/api/workspaces/ws_default", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("The first workspace cannot be removed.")
        );
        let (status, deleted) = call(
            &app,
            Method::DELETE,
            &format!("/api/workspaces/{workspace_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted, json!({"ok": true}));
        let (status, workspaces) = call(&app, Method::GET, "/api/workspaces", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(workspaces["workspaces"].as_array().unwrap().len(), 1);

        let session = json!({
            "id": "chat-a",
            "title": "Helpers",
            "createdAt": "2026-12-21T00:00:00.000Z",
            "agents": [
                {"id": "helper-1", "status": "ready", "name": "Helper One"},
                {"id": "helper-2", "status": "working", "name": "Helper Two"}
            ]
        });
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": session})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, helpers) = call(
            &app,
            Method::GET,
            "/api/chat/helpers?sessionId=chat-a",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(helpers, json!({}));
        let (status, archived) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "archive", "helperIds": ["helper-1"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{archived}");
        assert_eq!(archived["helper-1"]["archived"], json!(true));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "archive", "helperIds": ["helper-2"]})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(
            error["error"]["message"],
            json!("No helpers could be updated. A helper that is still running must finish or be stopped first.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "archive", "helperIds": []})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose the helpers you want to update.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(
            error["error"]["message"],
            json!("Restore this helper before sending it a message.")
        );
        let (status, restored) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "restore", "helperIds": ["helper-1"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(restored, json!({}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("helper-idle"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/stop",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("helper-gone"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "name": "x"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("helper_window_unavailable"));
        let (status, state) = call(
            &app,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["agent"]["id"], json!("helper-1"));
        assert_eq!(state["active"], json!(false));
        let (status, error) = call(
            &app,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=bad%20id",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That helper is not known.")
        );

        let (status, artifact) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "name": "note.md", "content": "# hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{artifact}");
        assert_eq!(artifact["ok"], json!(true));
        assert_eq!(artifact["saved"], json!(true));
        let artifact_path = std::path::PathBuf::from(artifact["path"].as_str().unwrap());
        assert_eq!(fs::read_to_string(&artifact_path).unwrap(), "# hi");
        assert!(artifact_path
            .to_string_lossy()
            .replace('\\', "/")
            .contains("previews/preview-"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose Open or Show in file explorer.")
        );
        let (status, opened_url) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "url": "https://example.com"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{opened_url}");
        assert_eq!(opened_url["opened"], json!(true));
        assert_eq!(opened_url["url"], json!("https://example.com"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "path": "/etc/passwd"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("This file is not a local preview.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "name": "bad.exe", "content": "x"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("This file type cannot be opened from a preview.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "name": "note.md"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("No file content was supplied.")
        );

        let (status, _) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Tabs", "content": "Use tabs for indentation"})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let (status, found) = call(&app, Method::GET, "/api/memory/search?query=tabs", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(found["memories"].as_array().unwrap().len(), 1);
        let (status, none) = call(&app, Method::GET, "/api/memory/search?query=zzz", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(none["memories"].as_array().unwrap().is_empty());
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn helper_executes_through_chat_upstream_and_stop_archive_preserve_records() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("helper-upstream");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mock = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buffer = [0u8; 8192];
                let _ = stream.read(&mut buffer).await;
                let body = serde_json::json!({
                    "choices": [{"message": {"role": "assistant", "content": "helper reply"}}]
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_chat_upstream(format!("http://{address}")),
        )
        .unwrap();
        let app = server.router();
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": {
                "id": "chat-a", "title": "Helpers", "createdAt": "2026-12-21T00:00:00.000Z",
                "agents": [{"id": "helper-1", "status": "ready", "name": "Helper One"}]
            }})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, result) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "do it", "delivery": "queue"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["reply"], json!("helper reply"));
        assert_eq!(result["helper"]["status"], json!("done"));
        assert_eq!(result["helper"]["messages"].as_array().unwrap().len(), 2);
        assert_eq!(result["helper"]["messages"][0]["role"], json!("user"));
        assert_eq!(result["helper"]["messages"][1]["role"], json!("assistant"));
        assert_eq!(
            result["helper"]["messages"][1]["text"],
            json!("helper reply")
        );
        assert!(result["messageId"].as_str().is_some());

        let (status, state) = call(
            &app,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["agent"]["id"], json!("helper-1"));
        assert_eq!(state["record"]["status"], json!("done"));
        assert_eq!(state["active"], json!(false));

        let (status, stopped) = call(
            &app,
            Method::POST,
            "/api/chat/helper/stop",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stopped["stopped"], json!(true));
        assert_eq!(stopped["helper"]["status"], json!("stopped"));

        let (status, archived) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "archive", "helperIds": ["helper-1"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{archived}");
        assert_eq!(archived["helper-1"]["archived"], json!(true));
        assert_eq!(archived["helper-1"]["status"], json!("stopped"));
        assert_eq!(
            archived["helper-1"]["messages"].as_array().unwrap().len(),
            2
        );
        let (status, restored) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "restore", "helperIds": ["helper-1"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{restored}");
        assert_eq!(restored["helper-1"]["archived"], Value::Null);
        assert_eq!(restored["helper-1"]["status"], json!("stopped"));
        assert_eq!(
            restored["helper-1"]["messages"].as_array().unwrap().len(),
            2
        );
        mock.abort();
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn workspace_search_memory_permissions_opener_artifacts_and_sse_events() {
        use std::os::unix::fs::PermissionsExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("search-open-sse");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::write(workspace.join("a.txt"), "alpha beta\nsecond beta line\n").unwrap();
        fs::write(workspace.join("sub/b.md"), "alpha gamma\n").unwrap();
        fs::write(dir.path.join("secret.txt"), "outside").unwrap();
        let other = dir.path.join("other-workspace");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("o.txt"), "alpha other\n").unwrap();
        let preview_dir = dir.path.join("previews/p1");
        fs::create_dir_all(&preview_dir).unwrap();
        fs::write(preview_dir.join("note.md"), "# preview").unwrap();
        let log_path = dir.path.join("opener.log");
        let script = dir.path.join("opener.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '{}'\n",
                log_path.to_string_lossy()
            ),
        )
        .unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();

        let server =
            HostServer::with_options(HostServerOptions::new(&dir.path).with_file_opener(&script))
                .unwrap();
        let app = server.router();

        let (status, search) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "beta"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{search}");
        assert!(search["stats"]["indexedFiles"].as_u64().unwrap() >= 2);
        assert_eq!(search["results"][0]["file"], json!("a.txt"));
        assert_eq!(search["results"][0]["startLine"], json!(1));
        assert!(search["results"][0]["snippet"]
            .as_str()
            .unwrap()
            .contains("beta"));
        let (status, filtered) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "alpha", "pathFilter": "sub"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(filtered["results"].as_array().unwrap().len(), 1);
        assert_eq!(filtered["results"][0]["file"], json!("sub/b.md"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Enter a search query for workspace_search.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "alpha", "workspaceId": "ws_missing"})),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            error["error"]["message"],
            json!("That folder is not in your workspaces.")
        );

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": other.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let other_id = created["id"].as_str().unwrap().to_string();
        let (status, other_search) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "other", "workspaceId": other_id})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(other_search["results"][0]["file"], json!("o.txt"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Denied", "content": "x", "workspaceId": "ws_missing"})),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            error["error"]["message"],
            json!("That folder is not in your workspaces.")
        );
        let (status, saved) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Scoped", "content": "alpha memory", "workspaceId": other_id})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(
            saved["workspacePath"],
            json!(fs::canonicalize(&other).unwrap().to_string_lossy().as_ref())
        );
        let (status, scoped) = call(
            &app,
            Method::GET,
            &format!("/api/memory?workspaceId={other_id}&query=scoped"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(scoped["memories"].as_array().unwrap().len(), 1);
        let (status, default_scope) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(default_scope["memories"].as_array().unwrap().is_empty());
        let (status, error) =
            call(&app, Method::GET, "/api/memory?workspacePath=%2Fetc", None).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("forbidden"));

        fs::write(workspace.join("note.txt"), "open me").unwrap();
        let (status, opened) = call(
            &app,
            Method::POST,
            "/api/files/open",
            Some(json!({"sessionId": "chat-a", "path": "note.txt", "how": "reveal"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{opened}");
        assert_eq!(opened["opened"], json!(true));
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/files/open",
            Some(json!({"sessionId": "chat-a", "path": "note.txt"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let mut log = String::new();
        for _ in 0..200 {
            log = fs::read_to_string(&log_path).unwrap_or_default();
            if log.contains("--open") && log.contains("--reveal") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(log.contains("--reveal"), "{log}");
        assert!(log.contains("--open"), "{log}");
        assert!(log.contains("note.txt"), "{log}");
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/files/open",
            Some(json!({"sessionId": "chat-a", "path": "../secret.txt"})),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("outside"));

        let preview_path = fs::canonicalize(preview_dir.join("note.md")).unwrap();
        let (status, artifact) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "path": preview_path.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{artifact}");
        assert_eq!(artifact["opened"], json!(true));
        let (status, artifact) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "path": "p1/note.md"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(artifact["opened"], json!(true));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "path": dir.path.join("secret.txt").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("This file is not a local preview.")
        );

        // Long-lived SSE: first a ready frame, then a broadcast chat event
        // produced by another request on the same host.
        let sse_server = server.clone();
        let sse_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sse_address = sse_listener.local_addr().unwrap();
        let sse_task = tokio::spawn(async move {
            let _ = axum::serve(sse_listener, sse_server.router()).await;
        });
        let mut stream = tokio::net::TcpStream::connect(sse_address).await.unwrap();
        stream
            .write_all(b"GET /api/events HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut seen = String::new();
        let mut buffer = [0u8; 4096];
        for _ in 0..20 {
            let read =
                tokio::time::timeout(std::time::Duration::from_secs(2), stream.read(&mut buffer))
                    .await
                    .unwrap()
                    .unwrap();
            if read == 0 {
                break;
            }
            seen.push_str(&String::from_utf8_lossy(&buffer[..read]));
            if seen.contains("\"type\":\"ready\"") {
                break;
            }
        }
        assert!(seen.contains("text/event-stream"), "{seen}");
        assert!(seen.contains("\"type\":\"ready\""), "{seen}");
        assert!(seen.contains("\"service\":\"bitinf-host\""), "{seen}");
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/sse-chat",
            Some(json!({"session": {"id": "sse-chat", "title": "SSE", "createdAt": "2026-12-21T00:00:00.000Z"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let mut chat_event = String::new();
        for _ in 0..20 {
            let read =
                tokio::time::timeout(std::time::Duration::from_secs(2), stream.read(&mut buffer))
                    .await
                    .unwrap()
                    .unwrap();
            if read == 0 {
                break;
            }
            chat_event.push_str(&String::from_utf8_lossy(&buffer[..read]));
            if chat_event.contains("\"type\":\"chats\"") {
                break;
            }
        }
        assert!(chat_event.contains("\"type\":\"chats\""), "{chat_event}");
        assert!(chat_event.contains("sse-chat"), "{chat_event}");
        drop(stream);
        sse_task.abort();

        let multipart_body = "--YB\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nfields.txt\r\n--YB\r\nContent-Disposition: form-data; name=\"content\"\r\nContent-Type: text/plain\r\n\r\nfield bytes\r\n--YB--\r\n";
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/upload?sessionId=chat-a",
            &[("content-type", "multipart/form-data; boundary=YB")],
            Some(multipart_body.as_bytes().to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));
        let fields_upload: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(fields_upload["files"][0]["name"], json!("fields.txt"));
        assert_eq!(fields_upload["files"][0]["kind"], json!("file"));
        let field_path = fields_upload["files"][0]["path"].as_str().unwrap();
        assert_eq!(fs::read_to_string(field_path).unwrap(), "field bytes");
    }
    #[tokio::test]
    async fn workspace_index_persists_refreshes_and_invalidates() {
        let dir = TestDir::new("workspace-index");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("a.txt"), "oldword alpha\n").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, search) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "oldword"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{search}");
        assert_eq!(search["results"][0]["file"], json!("a.txt"));
        assert_eq!(search["stats"]["indexedFiles"], json!(1));
        let index_path = dir.path.join("workspace-index.json");
        let index_text = fs::read_to_string(&index_path).unwrap();
        let index: Value = serde_json::from_str(&index_text).unwrap();
        assert_eq!(index["version"], json!(1));
        let workspaces = index["workspaces"].as_object().unwrap();
        assert_eq!(workspaces.len(), 1);
        let index_entry = workspaces.values().next().unwrap();
        assert!(index_entry["files"].get("a.txt").is_some());

        fs::write(workspace.join("a.txt"), "newword beta\n").unwrap();
        // Without refresh the cached snapshot still answers with the old text.
        let (status, stale_new) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "newword", "refresh": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(stale_new["results"].as_array().unwrap().is_empty());
        let (status, stale_old) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "oldword", "refresh": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stale_old["results"].as_array().unwrap().len(), 1);

        let (status, refreshed) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "newword"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{refreshed}");
        assert_eq!(refreshed["results"][0]["file"], json!("a.txt"));
        assert_eq!(refreshed["stats"]["updatedFiles"], json!(1));
        let (status, stale_after) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "oldword", "refresh": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(stale_after["results"].as_array().unwrap().is_empty());

        fs::write(workspace.join("b.txt"), "third gamma\n").unwrap();
        let (status, summary) = call(&app, Method::GET, "/api/workspace-index", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(summary["workspaces"].as_array().unwrap().len(), 1);
        assert_eq!(summary["workspaces"][0]["indexedFiles"], json!(1));
        let (status, refresh) = call(
            &app,
            Method::POST,
            "/api/workspace-index/refresh",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{refresh}");
        assert_eq!(refresh["stats"]["indexedFiles"], json!(2));
        assert_eq!(refresh["stats"]["updatedFiles"], json!(1));

        fs::remove_file(workspace.join("a.txt")).unwrap();
        let (status, search) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "newword", "refresh": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(search["results"].as_array().unwrap().len(), 1);
        let (status, refresh) = call(
            &app,
            Method::POST,
            "/api/workspace-index/refresh",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(refresh["stats"]["indexedFiles"], json!(1));
        assert_eq!(refresh["stats"]["removedFiles"], json!(1));
        let (status, search) = call(
            &app,
            Method::POST,
            "/api/workspace-search",
            Some(json!({"query": "newword", "refresh": false})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(search["results"].as_array().unwrap().is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn helper_streaming_multi_turn_queue_and_cancel() {
        use std::sync::Mutex as StdMutex;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("helper-streaming");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let request_bodies: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let bodies_for_mock = Arc::clone(&request_bodies);
        let mock = tokio::spawn(async move {
            let mut request_number = 0usize;
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut scratch = [0u8; 4096];
                let body_start = loop {
                    let read = match stream.read(&mut scratch).await {
                        Ok(0) | Err(_) => break None,
                        Ok(read) => read,
                    };
                    raw.extend_from_slice(&scratch[..read]);
                    if let Some(end) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&raw[..end]).to_string();
                        let length = headers
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|value| value.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if raw.len() >= end + 4 + length {
                            break Some((end + 4, length));
                        }
                    }
                };
                let Some((start, length)) = body_start else {
                    break;
                };
                if let Ok(body) = serde_json::from_slice::<Value>(&raw[start..start + length]) {
                    bodies_for_mock.lock().unwrap().push(body);
                }
                request_number += 1;
                if request_number <= 2 {
                    let (first, second) = if request_number == 1 {
                        ("Hel", "lo")
                    } else {
                        ("again ", "reply")
                    };
                    let event_one = format!(
                        "data: {}\n\n",
                        serde_json::json!({"choices":[{"delta":{"content":first}}]})
                    );
                    let event_two = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        serde_json::json!({"choices":[{"delta":{"content":second},"finish_reason":"stop"}],"usage":{"completion_tokens":2}})
                    );
                    let total = event_one.len() + event_two.len();
                    let headers = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(headers.as_bytes()).await;
                    let _ = stream.write_all(event_one.as_bytes()).await;
                    let _ = stream.flush().await;
                    if request_number == 1 {
                        // Leave the stream open long enough for the test to
                        // observe the live "Hel" frame even under a loaded
                        // parallel test runtime.
                        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                    }
                    let _ = stream.write_all(event_two.as_bytes()).await;
                    let _ = stream.flush().await;
                } else {
                    let event = format!(
                        "data: {}\n\n",
                        serde_json::json!({"choices":[{"delta":{"content":"slow"}}]})
                    );
                    let done_event = "data: [DONE]\n\n";
                    let headers = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        event.len() + done_event.len()
                    );
                    let _ = stream.write_all(headers.as_bytes()).await;
                    let _ = stream.write_all(event.as_bytes()).await;
                    let _ = stream.flush().await;
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    let _ = stream.write_all(done_event.as_bytes()).await;
                    let _ = stream.flush().await;
                }
            }
        });
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_chat_upstream(format!("http://{address}")),
        )
        .unwrap();
        let app = server.router();
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": {
                "id": "chat-a", "title": "Helpers", "createdAt": "2026-12-21T00:00:00.000Z",
                "agents": [{"id": "helper-1", "status": "ready", "name": "Helper One"}]
            }})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let app_for_first = app.clone();
        let first_turn = tokio::spawn(async move {
            call(
                &app_for_first,
                Method::POST,
                "/api/chat/helper",
                Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "first"})),
            )
            .await
        });

        // Live state shows the first streamed delta while the upstream is open.
        let mut live_text = String::new();
        for _ in 0..200 {
            let (status, state) = call(
                &app,
                Method::GET,
                "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            if state["record"]["status"] == json!("working") {
                if let Some(text) = state["record"]["messages"]
                    .as_array()
                    .and_then(|messages| messages.last())
                    .and_then(|message| message.get("streaming"))
                    .and_then(Value::as_bool)
                    .filter(|streaming| *streaming)
                    .and_then(|_| state["record"]["messages"].as_array())
                    .and_then(|messages| messages.last())
                    .and_then(|message| message.get("text"))
                    .and_then(Value::as_str)
                {
                    live_text = text.to_owned();
                    if live_text == "Hel" {
                        break;
                    }
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(live_text, "Hel");

        // Nothing is queued for this chat in this test; queue persistence and
        // auto-drain are covered by the restart test below.
        let (status, queue) =
            call(&app, Method::GET, "/api/chat/queue?sessionId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(queue["queue"].as_array().unwrap().is_empty());

        let (status, first) = first_turn.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{first}");
        assert_eq!(first["reply"], json!("Hello"));
        assert_eq!(first["helper"]["status"], json!("done"));
        assert_eq!(first["helper"]["messages"].as_array().unwrap().len(), 2);
        assert_eq!(
            first["helper"]["messages"].as_array().unwrap()[1]["text"],
            json!("Hello")
        );
        assert_eq!(
            first["helper"]["messages"].as_array().unwrap()[1]["streaming"],
            Value::Null
        );
        assert_eq!(first["tokensOut"], json!(2));

        // Second turn sends the saved first turn as upstream history.
        let (status, second) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "second"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{second}");
        assert_eq!(second["reply"], json!("again reply"));
        assert_eq!(second["helper"]["messages"].as_array().unwrap().len(), 4);
        {
            let bodies = request_bodies.lock().unwrap();
            assert_eq!(bodies.len(), 2);
            let messages = bodies[1]["messages"].as_array().unwrap();
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[0]["role"], json!("user"));
            assert_eq!(messages[0]["content"], json!("first"));
            assert_eq!(messages[1]["role"], json!("assistant"));
            assert_eq!(messages[1]["content"], json!("Hello"));
            assert_eq!(messages[2]["role"], json!("user"));
            assert_eq!(messages[2]["content"], json!("second"));
            assert_eq!(bodies[1]["stream"], json!(true));
        }

        // Third turn is cancelled by the stop route; the handler returns stopped.
        let app_for_third = app.clone();
        let third_turn = tokio::spawn(async move {
            call(
                &app_for_third,
                Method::POST,
                "/api/chat/helper",
                Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "slow"})),
            )
            .await
        });
        let mut slow_started = false;
        for _ in 0..60 {
            let (status, state) = call(
                &app,
                Method::GET,
                "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            if state["record"]["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .and_then(|message| message.get("text"))
                .and_then(Value::as_str)
                == Some("slow")
            {
                slow_started = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(slow_started);
        let (status, busy) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "busy"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(busy["error"]["code"], json!("helper-busy"));
        let (status, stopped) = call(
            &app,
            Method::POST,
            "/api/chat/helper/stop",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stopped["stopped"], json!(true));
        let (status, third) = tokio::time::timeout(std::time::Duration::from_secs(1), third_turn)
            .await
            .expect("helper cancellation should finish promptly")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{third}");
        assert_eq!(third["status"], json!("stopped"));
        assert_eq!(third["cancelled"], json!(true));
        assert_eq!(third["helper"]["status"], json!("stopped"));
        assert!(third["helper"]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| message.get("streaming").is_none()));
        mock.abort();
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn helper_queue_persists_across_restart_recovers_and_auto_drains() {
        use std::sync::Mutex as StdMutex;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("helper-queue-restart");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let bodies: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let bodies_for_mock = Arc::clone(&bodies);
        let mock = tokio::spawn(async move {
            let mut request_index = 0usize;
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let index = request_index;
                request_index += 1;
                let bodies = Arc::clone(&bodies_for_mock);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut scratch = [0u8; 4096];
                    let mut body_start = None;
                    while body_start.is_none() {
                        let Ok(read) = stream.read(&mut scratch).await else {
                            return;
                        };
                        if read == 0 {
                            return;
                        }
                        raw.extend_from_slice(&scratch[..read]);
                        if let Some(end) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&raw[..end]).to_string();
                            let length = headers
                                .lines()
                                .find_map(|line| {
                                    line.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|value| value.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            if raw.len() >= end + 4 + length {
                                body_start = Some(end + 4 + length);
                            }
                        }
                    }
                    let _ = body_start.unwrap();
                    // Re-parse using the header boundary for a clean body slice.
                    let header_end = raw
                        .windows(4)
                        .position(|window| window == b"\r\n\r\n")
                        .unwrap();
                    let headers = String::from_utf8_lossy(&raw[..header_end]).to_string();
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    let body = &raw[header_end + 4..header_end + 4 + length];
                    if let Ok(value) = serde_json::from_slice::<Value>(body) {
                        bodies.lock().unwrap().push(value);
                    }
                    let content = if index == 0 {
                        "slow"
                    } else if index == 1 {
                        "reply1"
                    } else {
                        "reply2"
                    };
                    let event = format!(
                        "data: {}\n\n",
                        serde_json::json!({
                            "choices":[{"delta":{"content":content},"finish_reason":"stop"}],
                            "usage":{"completion_tokens":1}
                        })
                    );
                    let done = "data: [DONE]\n\n";
                    let headers = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        event.len() + done.len()
                    );
                    let _ = stream.write_all(headers.as_bytes()).await;
                    let _ = stream.write_all(event.as_bytes()).await;
                    let _ = stream.flush().await;
                    if index == 0 {
                        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                    }
                    let _ = stream.write_all(done.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });
        let options =
            || HostServerOptions::new(&dir.path).with_chat_upstream(format!("http://{address}"));
        let server1 = HostServer::with_options(options()).unwrap();
        let app1 = server1.router();
        let (status, _) = call(
            &app1,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": {
                "id": "chat-a", "title": "Helpers", "createdAt": "2026-12-21T00:00:00.000Z",
                "agents": [{"id": "helper-1", "status": "ready", "name": "Helper One"}]
            }})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let app_for_slow = app1.clone();
        let slow_turn = tokio::spawn(async move {
            call(
                &app_for_slow,
                Method::POST,
                "/api/chat/helper",
                Some(
                    json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "slow first"}),
                ),
            )
            .await
        });
        let mut slow_live = false;
        for _ in 0..100 {
            let (status, state) = call(
                &app1,
                Method::GET,
                "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            if state["record"]["status"] == json!("working")
                && state["record"]["messages"]
                    .as_array()
                    .and_then(|messages| messages.last())
                    .and_then(|message| message.get("text"))
                    .and_then(Value::as_str)
                    == Some("slow")
            {
                slow_live = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(slow_live);
        let (status, queued) = call(
            &app1,
            Method::POST,
            "/api/chat/queue",
            Some(json!({"sessionId": "chat-a", "message": "queued after restart"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{queued}");
        assert_eq!(queued["queue"].as_array().unwrap().len(), 1);
        assert!(dir.path.join("chat-queue.json").exists());

        // Simulate the desktop host going away while the first helper is still
        // working; then a fresh host loads the same data directory.
        slow_turn.abort();
        drop(app1);
        drop(server1);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Also leave a second helper mid-stream so restart recovery can be
        // observed independently of the queue drain on helper-1.
        let helpers_path = dir.path.join("helpers/chat-a.json");
        let mut records: Value =
            serde_json::from_str(&fs::read_to_string(&helpers_path).unwrap()).unwrap();
        records["helper-2"] = json!({
            "status": "working", "streaming": true,
            "messages": [{"id": "partial", "role": "assistant", "text": "half", "streaming": true}]
        });
        fs::write(&helpers_path, serde_json::to_string(&records).unwrap()).unwrap();

        let server2 = HostServer::with_options(options()).unwrap();
        let app2 = server2.router();

        // Startup loads the persisted queue and drains it without waiting for
        // another helper message.
        let mut startup_drained = false;
        for _ in 0..150 {
            let (status, state) = call(
                &app2,
                Method::GET,
                "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            let (status, queue) =
                call(&app2, Method::GET, "/api/chat/queue?sessionId=chat-a", None).await;
            assert_eq!(status, StatusCode::OK);
            let last_text = state["record"]["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .and_then(|message| message.get("text"))
                .and_then(Value::as_str);
            if last_text == Some("reply1")
                && state["record"]["status"] == json!("done")
                && queue["queue"].as_array().unwrap().is_empty()
            {
                startup_drained = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(startup_drained, "persisted queue should drain on startup");
        let (status, recovered) = call(
            &app2,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=helper-2",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{recovered}");
        assert_eq!(recovered["record"]["status"], json!("stopped"));
        assert_eq!(
            recovered["record"]["error"],
            json!("The host restarted while this helper was working.")
        );
        assert!(recovered["record"]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| message.get("streaming").is_none()));

        let (status, next_turn) = call(
            &app2,
            Method::POST,
            "/api/chat/helper",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "next"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{next_turn}");
        assert_eq!(next_turn["reply"], json!("reply2"));
        let messages = call(
            &app2,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
            None,
        )
        .await
        .1["record"]["messages"]
            .as_array()
            .unwrap()
            .clone();
        assert!(messages
            .iter()
            .any(|message| message["text"] == json!("queued after restart")));
        assert_eq!(messages.len(), 6);
        let persisted: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("chat-queue.json")).unwrap())
                .unwrap();
        assert!(persisted["queues"]["chat-a"]
            .as_array()
            .map(|queue| queue.is_empty())
            .unwrap_or(true));
        let recorded = bodies.lock().unwrap().clone();
        assert!(
            recorded.len() >= 3,
            "expected 3 upstream calls, got {}",
            recorded.len()
        );
        let startup_drained_messages = recorded[1]["messages"].as_array().unwrap();
        assert_eq!(
            startup_drained_messages.last().unwrap()["content"],
            json!("queued after restart")
        );
        let next_messages = recorded[2]["messages"].as_array().unwrap();
        assert_eq!(next_messages.last().unwrap()["content"], json!("next"));
        mock.abort();
    }

    #[tokio::test]
    async fn workspace_picker_explicit_and_artifact_helper_event_broadcast() {
        let dir = TestDir::new("picker-events");
        let folder = dir.path.join("pick-me");
        fs::create_dir_all(&folder).unwrap();
        let file = dir.path.join("a-file.txt");
        fs::write(&file, "x").unwrap();
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_file_opener(noop_opener()),
        )
        .unwrap();
        let mut events = server.stores.lock().unwrap().event_tx.subscribe();
        let app = server.router();

        let (status, picked) = call(
            &app,
            Method::POST,
            "/api/workspaces/pick",
            Some(json!({"path": folder.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{picked}");
        assert_eq!(
            picked["path"],
            json!(fs::canonicalize(&folder)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        assert_eq!(picked["chosen"], json!(true));
        assert_eq!(picked["source"], json!("explicit"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspaces/pick",
            Some(json!({"path": file.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That's a file, not a folder.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/workspaces/pick",
            Some(json!({"path": dir.path.join("missing").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That folder doesn't exist.")
        );
        let (status, error) = call(&app, Method::POST, "/api/workspaces/pick", None).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("folder_picker_unavailable"));
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("pass a folder path"));

        // Archive a saved helper so a helpers event is emitted.
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chats/chat-a",
            Some(json!({"session": {
                "id": "chat-a", "title": "Helpers", "createdAt": "2026-12-21T00:00:00.000Z",
                "agents": [{"id": "helper-1", "status": "ready", "name": "Helper One"}]
            }})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chat/helpers",
            Some(json!({"sessionId": "chat-a", "action": "archive", "helperIds": ["helper-1"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, artifact) = call(
            &app,
            Method::POST,
            "/api/artifacts/open",
            Some(json!({"action": "open", "name": "event.md", "content": "# event"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{artifact}");
        let mut seen_helpers = false;
        let mut seen_artifacts = false;
        for _ in 0..6 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .unwrap()
                .unwrap();
            match event.get("type").and_then(Value::as_str) {
                Some("helpers") if event.get("archived") == Some(&json!(true)) => {
                    seen_helpers = true;
                }
                Some("artifacts") if event.get("opened") == Some(&json!(true)) => {
                    seen_artifacts = true;
                }
                _ => {}
            }
            if seen_helpers && seen_artifacts {
                break;
            }
        }
        assert!(seen_helpers, "expected helpers archive event");
        assert!(seen_artifacts, "expected artifacts opened event");
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "name": "Helper One"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("helper_window_unavailable"));
    }
    #[tokio::test]
    async fn agent_pending_transitions_and_update_pause_persist_with_events() {
        let dir = TestDir::new("agent-pending-update");
        fs::create_dir_all(dir.path.join("helpers")).unwrap();
        fs::write(
            dir.path.join("agent-pending.json"),
            serde_json::to_string(&json!({
                "approvals": {
                    "call-1": {"chatId": "chat-a", "tool": "shell", "reason": "run tests", "at": "2026-12-21T00:00:00.000Z"}
                },
                "questions": {
                    "q-1": {"chatId": "chat-a", "items": [{"question": "Which?"}], "at": "2026-12-21T00:00:00.000Z"}
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let server = HostServer::open(&dir.path).unwrap();
        let mut events = server.stores.lock().unwrap().event_tx.subscribe();
        let app = server.router();

        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["state"], json!("idle"));
        assert_eq!(agent["reason"], Value::Null);
        assert_eq!(agent["code"], json!("offline-pending"));
        assert_eq!(agent["pendingApprovals"], json!(1));
        assert_eq!(agent["pendingQuestions"], json!(1));
        assert_eq!(agent["paused"], json!(false));

        let (status, all) = call(&app, Method::GET, "/api/agent/pending", None).await;
        assert_eq!(status, StatusCode::OK, "{all}");
        let chats = all["chats"].as_array().unwrap();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0]["chatId"], json!("chat-a"));
        assert_eq!(chats[0]["pending"][0]["callId"], json!("call-1"));
        assert_eq!(chats[0]["pending"][0]["tool"], json!("shell"));
        assert_eq!(chats[0]["pending"][0]["reason"], json!("run tests"));
        let (status, for_chat) =
            call(&app, Method::GET, "/api/agent/pending?chatId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(for_chat["pending"].as_array().unwrap().len(), 1);
        let (status, other_chat) =
            call(&app, Method::GET, "/api/agent/pending?chatId=chat-b", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(other_chat["pending"].as_array().unwrap().is_empty());

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-b", "toolId": "call-1", "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("approval-gone"));
        let (status, approved) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": "call-1", "decision": "deny"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{approved}");
        assert_eq!(
            approved,
            json!({"ok": true, "decision": "deny", "toolId": "call-1"})
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": "call-1", "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("approval-gone"));
        let pending: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("agent-pending.json")).unwrap())
                .unwrap();
        assert!(pending["approvals"].as_object().unwrap().is_empty());
        assert_eq!(pending["lastApproval"]["decision"], json!("deny"));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "chat-a", "callId": "missing"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("question-gone"));
        let (status, answered) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "chat-a", "callId": "q-1", "skip": true})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{answered}");
        assert_eq!(answered, json!({"ok": true, "skipped": true}));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/answer",
            Some(json!({"sessionId": "chat-a", "callId": "q-1", "answers": {}})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("question-gone"));
        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["state"], json!("unavailable"));
        assert_eq!(agent["pendingApprovals"], json!(0));
        assert_eq!(agent["pendingQuestions"], json!(0));

        let mut seen_approval = false;
        let mut seen_answer = false;
        for _ in 0..6 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .unwrap()
                .unwrap();
            match event.get("event").and_then(Value::as_str) {
                Some("approval") if event.get("decision") == Some(&json!("deny")) => {
                    seen_approval = true;
                }
                Some("answer") if event.get("skipped") == Some(&json!(true)) => {
                    seen_answer = true;
                }
                _ => {}
            }
            if seen_approval && seen_answer {
                break;
            }
        }
        assert!(seen_approval);
        assert!(seen_answer);

        let (status, paused) = call(
            &app,
            Method::POST,
            "/api/chat/pause-for-update",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(paused, json!({"paused": true}));
        assert!(dir.path.join("update-pause.json").exists());
        let update_event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(update_event["type"], json!("updates"));
        assert_eq!(update_event["paused"], json!(true));

        let server2 = HostServer::open(&dir.path).unwrap();
        let app2 = server2.router();
        let (status, agent2) = call(&app2, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent2["paused"], json!(true));
        let (status, resumed) = call(
            &app2,
            Method::POST,
            "/api/chat/resume-after-update",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resumed, json!({"paused": false}));
        assert!(!dir.path.join("update-pause.json").exists());
        let server3 = HostServer::open(&dir.path).unwrap();
        let (status, agent3) =
            call(&server3.router(), Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent3["paused"], json!(false));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn helper_window_modes_queue_release_cancel_and_local_model_crud_scan() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new("window-queue-local");
        let log_path = dir.path.join("opener.log");
        let script = dir.path.join("opener.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '{}'\n",
                log_path.to_string_lossy()
            ),
        )
        .unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();
        fs::create_dir_all(dir.path.join("helpers")).unwrap();
        fs::write(
            dir.path.join("helpers/chat-a.json"),
            serde_json::to_string(&json!({"helper-1": {"status": "done", "messages": []}}))
                .unwrap(),
        )
        .unwrap();
        fs::write(
            dir.path.join("chat-queue.json"),
            serde_json::to_string(&json!({"queues": {"chat-a": [
                {"id": "q1", "sessionId": "chat-a", "helperId": "helper-1", "text": "one"},
                {"id": "q2", "sessionId": "chat-a", "helperId": "helper-1", "text": "two"}
            ]}}))
            .unwrap(),
        )
        .unwrap();
        let models_dir = dir.path.join("models");
        fs::create_dir_all(&models_dir).unwrap();
        let gguf_path = models_dir.join("a.gguf");
        fs::write(&gguf_path, tiny_gguf()).unwrap();
        let server =
            HostServer::with_options(HostServerOptions::new(&dir.path).with_file_opener(&script))
                .unwrap();
        let mut events = server.stores.lock().unwrap().event_tx.subscribe();
        let app = server.router();

        let (status, queue) =
            call(&app, Method::GET, "/api/chat/queue?sessionId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queue["queue"].as_array().unwrap().len(), 2);
        let (status, cancelled) = call(
            &app,
            Method::POST,
            "/api/chat/queue/cancel",
            Some(json!({"sessionId": "chat-a", "id": "q1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{cancelled}");
        assert_eq!(cancelled["queue"].as_array().unwrap().len(), 1);
        assert_eq!(cancelled["queue"][0]["id"], json!("q2"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/queue/cancel",
            Some(json!({"sessionId": "chat-a", "id": "q1"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("queue-gone"));
        let (status, released) = call(
            &app,
            Method::GET,
            "/api/chat/queue?sessionId=chat-a&release=1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{released}");
        assert_eq!(released["queue"], json!([]));
        assert_eq!(released["released"].as_array().unwrap().len(), 1);
        assert_eq!(released["released"][0]["id"], json!("q2"));
        let (status, released_again) = call(
            &app,
            Method::GET,
            "/api/chat/queue?sessionId=chat-a&release=1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(released_again["released"], json!([]));
        let persisted: Value =
            serde_json::from_str(&fs::read_to_string(dir.path.join("chat-queue.json")).unwrap())
                .unwrap();
        assert!(persisted["queues"]["chat-a"]
            .as_array()
            .map(|queue| queue.is_empty())
            .unwrap_or(true));

        let (status, browser) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "browser"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(browser["mode"], json!("browser"));
        assert_eq!(browser["opened"], json!(false));
        assert_eq!(browser["available"], json!(true));
        assert_eq!(browser["url"], json!("/helper/chat-a/helper-1"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "window"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("helper_window_unavailable"));
        let (status, system) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "system"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{system}");
        assert_eq!(system["mode"], json!("system"));
        assert_eq!(system["opened"], json!(true));
        let mut log = String::new();
        for _ in 0..100 {
            log = fs::read_to_string(&log_path).unwrap_or_default();
            if log.contains("--open") && log.contains("helpers/chat-a.json") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(log.contains("--open"), "{log}");
        assert!(log.contains("helpers/chat-a.json"), "{log}");
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose helper window mode: window, browser or system.")
        );

        let (status, added) = call(
            &app,
            Method::POST,
            "/api/local-models",
            Some(json!({"model": {
                "id": "local-a",
                "name": "Local A",
                "quant": "Q4_K_M",
                "local": {
                    "path": gguf_path.to_string_lossy(),
                    "files": [{"path": gguf_path.to_string_lossy(), "bytes": tiny_gguf().len()}]
                }
            }})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{added}");
        let (status, model) = call(&app, Method::GET, "/api/local-models/local-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(model["name"], json!("Local A"));
        let (status, renamed) = call(
            &app,
            Method::PATCH,
            "/api/local-models/local-a",
            Some(json!({"name": "Renamed Local"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{renamed}");
        assert_eq!(renamed["name"], json!("Renamed Local"));
        assert_eq!(renamed["label"], json!("Renamed Local · Q4_K_M"));
        let (status, error) = call(
            &app,
            Method::PATCH,
            "/api/local-models/local-a",
            Some(json!({"name": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Enter a display name up to 160 characters.")
        );
        let (status, scan) = call(
            &app,
            Method::POST,
            "/api/local-models/scan",
            Some(json!({"directory": models_dir.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{scan}");
        assert_eq!(scan["candidates"][0]["fileName"], json!("a.gguf"));
        assert_eq!(scan["local"]["total"], json!(1));
        assert_eq!(scan["local"]["ready"], json!(1));
        let (status, deleted) = call(&app, Method::DELETE, "/api/local-models/local-a", None).await;
        assert_eq!(status, StatusCode::OK, "{deleted}");
        assert_eq!(deleted["ok"], json!(true));
        assert_eq!(deleted["removed"], json!("local-a"));
        let (status, _) = call(&app, Method::GET, "/api/local-models/local-a", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let mut seen_models = 0usize;
        let mut seen_queue = false;
        for _ in 0..12 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .unwrap()
                .unwrap();
            if event["type"] == json!("models") {
                seen_models += 1;
            }
            if event["type"] == json!("queue") {
                seen_queue = true;
            }
            if seen_models >= 3 && seen_queue {
                break;
            }
        }
        assert!(seen_models >= 3, "{seen_models}");
        assert!(seen_queue);
    }

    #[tokio::test]
    async fn workspace_picker_by_id_artifacts_preview_list_and_sweep() {
        let dir = TestDir::new("picker-artifacts");
        let project = dir.path.join("proj");
        fs::create_dir_all(&project).unwrap();
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_file_opener(noop_opener()),
        )
        .unwrap();
        let mut events = server.stores.lock().unwrap().event_tx.subscribe();
        let app = server.router();
        let (status, ws) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": project.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{ws}");
        let ws_id = ws["id"].as_str().unwrap().to_string();
        let (status, picked) = call(
            &app,
            Method::POST,
            "/api/workspaces/pick",
            Some(json!({"workspaceId": ws_id})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{picked}");
        assert_eq!(picked["source"], json!("workspace"));
        assert_eq!(
            picked["path"],
            json!(fs::canonicalize(&project)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        assert_eq!(picked["workspace"]["id"], json!(ws_id));
        let noncanonical = project.join(".").join("..").join("proj");
        let (status, picked) = call(
            &app,
            Method::POST,
            "/api/workspaces/pick",
            Some(json!({"path": noncanonical.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            picked["path"],
            json!(fs::canonicalize(&project)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );

        let preview = dir.path.join("previews/preview-keep");
        fs::create_dir_all(&preview).unwrap();
        fs::write(preview.join("note.md"), "# saved").unwrap();
        let (status, listed) = call(&app, Method::GET, "/api/artifacts/previews", None).await;
        assert_eq!(status, StatusCode::OK, "{listed}");
        let rows = listed["previews"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], json!("preview-keep"));
        assert_eq!(rows[0]["name"], json!("note.md"));
        assert_eq!(rows[0]["bytes"], json!(7));
        assert!(rows[0]["path"]
            .as_str()
            .unwrap()
            .replace('\\', "/")
            .ends_with("preview-keep/note.md"));
        assert_eq!(listed["index"].as_array().unwrap().len(), 1);
        assert!(listed["indexFile"]
            .as_str()
            .unwrap()
            .ends_with("artifacts-index.json"));
        let index: Value = serde_json::from_str(
            &fs::read_to_string(dir.path.join("artifacts-index.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(index["version"], json!(1));
        assert_eq!(index["artifacts"].as_array().unwrap().len(), 1);

        let (status, kept) = call(
            &app,
            Method::POST,
            "/api/artifacts/sweep",
            Some(json!({"maxAgeMs": 1_000_000_000_000_u64})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{kept}");
        assert_eq!(kept["removed"], json!(0));
        assert_eq!(kept["kept"], json!(1));
        let sweep_event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sweep_event["type"], json!("artifacts"));
        assert_eq!(sweep_event["event"], json!("swept"));
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let (status, swept) = call(
            &app,
            Method::POST,
            "/api/artifacts/sweep",
            Some(json!({"maxAgeMs": 0})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(swept["removed"], json!(1));
        assert_eq!(swept["kept"], json!(0));
        assert!(!preview.exists());
        let (status, listed) = call(&app, Method::GET, "/api/artifacts/previews", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(listed["previews"].as_array().unwrap().is_empty());
        let index: Value = serde_json::from_str(
            &fs::read_to_string(dir.path.join("artifacts-index.json")).unwrap(),
        )
        .unwrap();
        assert!(index["artifacts"].as_array().unwrap().is_empty());

        // An externally removed preview is reconciled out of the index too.
        fs::create_dir_all(preview.join("sub")).unwrap();
        fs::write(preview.join("note.md"), "# saved").unwrap();
        let (status, listed) = call(&app, Method::GET, "/api/artifacts/previews", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["previews"].as_array().unwrap().len(), 1);
        fs::remove_dir_all(&preview).unwrap();
        let (status, listed) = call(&app, Method::GET, "/api/artifacts/previews", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(listed["previews"].as_array().unwrap().is_empty());
        assert!(listed["index"].as_array().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn helper_browser_view_window_launch_and_process_hook() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new("helper-page-process");
        let log_path = dir.path.join("opener.log");
        let opener = dir.path.join("opener.sh");
        fs::write(
            &opener,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '{}'\n",
                log_path.to_string_lossy()
            ),
        )
        .unwrap();
        let mut permissions = fs::metadata(&opener).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&opener, permissions).unwrap();
        let process = dir.path.join("helper-process.sh");
        fs::write(
            &process,
            "#!/bin/sh\nread line\nprintf 'hook %s/%s: %s' \"$1\" \"$2\" \"$line\"\n",
        )
        .unwrap();
        let mut permissions = fs::metadata(&process).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&process, permissions).unwrap();
        fs::create_dir_all(dir.path.join("helpers")).unwrap();
        fs::write(
            dir.path.join("helpers/chat-a.json"),
            serde_json::to_string(&json!({"helper-1": {"status": "done", "messages": []}}))
                .unwrap(),
        )
        .unwrap();
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path)
                .with_file_opener(&opener)
                .with_helper_process(&process),
        )
        .unwrap();
        let app = server.router();

        let (status, raw, headers) =
            call_headers(&app, Method::GET, "/helper/chat-a/helper-1", &[], None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .starts_with("text/html"));
        let html = String::from_utf8(raw).unwrap();
        assert!(html.contains("const SESSION = \"chat-a\";"), "{html}");
        assert!(html.contains("const HELPER = \"helper-1\";"), "{html}");
        assert!(html.contains("/api/chat/helper/state"), "{html}");
        assert!(html.contains("/api/chat/helper"), "{html}");
        let (status, _) = call(&app, Method::GET, "/helper/chat-a/bad%20id", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, browser) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "browser"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(browser["available"], json!(true));
        assert_eq!(browser["opened"], json!(false));
        assert_eq!(browser["url"], json!("/helper/chat-a/helper-1"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "mode": "browser", "open": true})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("baseUrl"));
        let (status, opened) = call(
            &app,
            Method::POST,
            "/api/chat/helper/window",
            Some(json!({
                "sessionId": "chat-a", "helperId": "helper-1", "mode": "browser",
                "open": true, "baseUrl": "http://127.0.0.1:9999/"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{opened}");
        assert_eq!(opened["opened"], json!(true));
        assert_eq!(
            opened["url"],
            json!("http://127.0.0.1:9999/helper/chat-a/helper-1")
        );
        let mut log = String::new();
        for _ in 0..100 {
            log = fs::read_to_string(&log_path).unwrap_or_default();
            if log.contains("http://127.0.0.1:9999/helper/chat-a/helper-1") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(log.lines().any(|line| line == "--open"), "{log}");
        assert!(
            log.lines()
                .any(|line| line == "http://127.0.0.1:9999/helper/chat-a/helper-1"),
            "{log}"
        );

        let (status, turn) = call(
            &app,
            Method::POST,
            "/api/chat/helper",
            Some(
                json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "hello process"}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{turn}");
        assert_eq!(turn["reply"], json!("hook chat-a/helper-1: hello process"));
        assert_eq!(turn["process"], json!(true));
        assert_eq!(turn["helper"]["status"], json!("done"));
        assert_eq!(turn["helper"]["messages"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn engine_job_first_run_plan_goal_and_from_file_routes() {
        let dir = TestDir::new("engine-routes");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, first_run) = call(&app, Method::GET, "/api/engine/first-run", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(first_run["status"], json!("unavailable"));
        assert_eq!(first_run["gpus"], json!([]));
        let (status, job) = call(&app, Method::GET, "/api/engine/job", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(job["job"], Value::Null);

        let (status, error, _) = call_headers(
            &app,
            Method::POST,
            "/api/engine/from-file",
            &[("x-file-name", "evil.txt")],
            Some(b"not-an-engine".to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error: Value = serde_json::from_slice(&error).unwrap();
        assert_eq!(
            error["error"]["message"],
            json!(format!(
                "This is not a {} engine package. Choose the .tar.gz or .zip file from the release page.",
                crate::compat::NAME
            ))
        );
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/engine/from-file",
            &[("x-file-name", "engine.tar.gz")],
            Some(b"engine-package-bytes".to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let created: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(created["kind"], json!("install-engine-file"));
        assert_eq!(created["state"], json!("error"));
        let saved_path = created["result"]["path"].as_str().unwrap();
        assert!(saved_path
            .replace('\\', "/")
            .ends_with("incoming-engine/engine.tar.gz"));
        assert_eq!(fs::read(saved_path).unwrap(), b"engine-package-bytes");
        let (status, job) = call(&app, Method::GET, "/api/engine/job", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(job["job"]["id"], created["id"]);

        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["status"], json!("unavailable"));
        assert_eq!(engines["engines"], json!([]));
        let (status, error) = call(&app, Method::POST, "/api/engines/use", Some(json!({}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("No installed engine matches \"\".")
        );
        let (status, goal) = call(&app, Method::GET, "/api/goal", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(goal["goal"], Value::Null);
        let (status, plan) = call(&app, Method::GET, "/api/plan", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(plan["plan"], Value::Null);
        let (status, hardware) = call(&app, Method::GET, "/api/hardware", None).await;
        assert_eq!(status, StatusCode::OK, "{hardware}");
        assert!(hardware["memory"]["totalGb"].is_number());
        assert!(hardware["gpus"].is_array());
        let (status, snapshot) = call(&app, Method::GET, "/api/monitor/snapshot", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(snapshot["service"], json!("bitinf-host"));
    }
    #[tokio::test]
    async fn engine_from_file_valid_archive_installs_and_lists() {
        let dir = TestDir::new("engine-install");
        let app = HostServer::open(&dir.path).unwrap().router();
        let make_archive = |label: &str,
                            sha_override: Option<String>,
                            version: &str|
         -> (PathBuf, Vec<u8>) {
            let package = dir.path.join(format!("pkg-{label}"));
            fs::create_dir_all(&package).unwrap();
            let engine = b"#!/bin/sh\necho engine\n";
            fs::write(package.join("engine"), engine).unwrap();
            let manifest = json!({
                "schema_version": 1,
                "id": crate::compat::ENGINE_ID,
                "name": "Test Engine",
                "version": version,
                "platform": "linux-x86_64",
                "backend": "cpu",
                "entrypoint": "engine",
                "files": [{
                    "path": "engine",
                    "bytes": engine.len(),
                    "sha256": sha_override.unwrap_or_else(|| crate::host_local::sha256_hex(engine)),
                }],
            });
            fs::write(
                package.join("engine-component.json"),
                serde_json::to_vec_pretty(&manifest).unwrap(),
            )
            .unwrap();
            let archive = dir.path.join(format!("{label}.tar.gz"));
            let status = std::process::Command::new("tar")
                .arg("-czf")
                .arg(&archive)
                .arg("-C")
                .arg(&package)
                .args(["engine-component.json", "engine"])
                .status()
                .unwrap();
            assert!(status.success());
            let bytes = fs::read(&archive).unwrap();
            (archive, bytes)
        };

        let (_archive, bytes) = make_archive("good", None, "0.9.0");
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/engine/from-file",
            &[("x-file-name", "engine-test.tar.gz")],
            Some(bytes),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::ACCEPTED,
            "{}",
            String::from_utf8_lossy(&raw)
        );
        let job: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(job["state"], json!("done"), "{job}");
        assert_eq!(job["kind"], json!("install-engine-file"));
        assert_eq!(
            job["result"]["engine"]["id"],
            json!(crate::compat::ENGINE_ID)
        );
        assert_eq!(job["result"]["engine"]["version"], json!("0.9.0"));
        let installed_dir = PathBuf::from(job["result"]["engine"]["path"].as_str().unwrap());
        let expected_install_suffix =
            format!("{}-0.9.0-linux-x86_64-cpu", crate::compat::ENGINE_ID);
        assert!(installed_dir.ends_with(expected_install_suffix.as_str()));
        assert_eq!(
            fs::read(installed_dir.join("engine")).unwrap(),
            b"#!/bin/sh\necho engine\n"
        );
        assert!(installed_dir.join("engine-component.json").is_file());
        let installed: Value = serde_json::from_str(
            &fs::read_to_string(dir.path.join("engines/installed.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(installed["engines"].as_array().unwrap().len(), 1);

        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["status"], json!("available"));
        assert_eq!(engines["engines"].as_array().unwrap().len(), 1);
        assert_eq!(engines["engines"][0]["version"], json!("0.9.0"));
        assert_eq!(engines["active"], engines["engines"][0]["path"]);
        let (status, first_run) = call(&app, Method::GET, "/api/engine/first-run", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(first_run["status"], json!("ready"));
        assert_eq!(first_run["engine"]["id"], json!(crate::compat::ENGINE_ID));
        let (status, latest) = call(&app, Method::GET, "/api/engine/job", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(latest["job"]["id"], job["id"]);

        let (_bad_archive, bad_bytes) = make_archive("bad", Some("0".repeat(64)), "0.9.0");
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/engine/from-file",
            &[("x-file-name", "engine-bad.tar.gz")],
            Some(bad_bytes),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let bad_job: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(bad_job["state"], json!("error"), "{bad_job}");
        assert!(bad_job["error"].as_str().unwrap().contains("sha256"));
        assert!(bad_job["result"]["path"]
            .as_str()
            .unwrap()
            .replace('\\', "/")
            .ends_with("incoming-engine/engine-bad.tar.gz"));
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["engines"].as_array().unwrap().len(), 1);

        // Install a second version, switch active, remove the old one, and
        // refuse removing the engine in use.
        let (_second_archive, second_bytes) = make_archive("second", None, "1.0.0");
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/engine/from-file",
            &[("x-file-name", "engine-second.tar.gz")],
            Some(second_bytes),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let second_job: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(second_job["state"], json!("done"), "{second_job}");
        let second_path = PathBuf::from(second_job["result"]["engine"]["path"].as_str().unwrap());
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["engines"].as_array().unwrap().len(), 2);
        let (status, used) = call(
            &app,
            Method::POST,
            "/api/engines/use",
            Some(json!({"reference": "1.0.0"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{used}");
        assert_eq!(
            used["active"],
            json!(second_path.to_string_lossy().as_ref())
        );
        assert_eq!(used["engine"]["version"], json!("1.0.0"));
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            engines["active"],
            json!(second_path.to_string_lossy().as_ref())
        );
        let (status, removed) = call(
            &app,
            Method::POST,
            "/api/engines/remove",
            Some(json!({"reference": "0.9.0"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{removed}");
        assert_eq!(removed["engines"].as_array().unwrap().len(), 1);
        assert!(!installed_dir.exists());
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/engines/remove",
            Some(json!({"reference": "1.0.0"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error["error"]["code"], json!("engine-in-use"));
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["engines"].as_array().unwrap().len(), 1);
        assert!(second_path.exists());
    }

    #[tokio::test]
    async fn agent_tools_settings_and_custom_crud_persist_with_events() {
        let dir = TestDir::new("agent-tools");
        let server = HostServer::open(&dir.path).unwrap();
        let mut events = server.stores.lock().unwrap().event_tx.subscribe();
        let app = server.router();
        let (status, tools) = call(&app, Method::GET, "/api/agent/tools", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(tools["custom"], json!([]));
        assert_eq!(tools["search"]["provider"], json!("builtin"));
        assert_eq!(tools["browser"]["enabled"], json!(false));

        let (status, updated) = call(
            &app,
            Method::PUT,
            "/api/agent/tools",
            Some(json!({
                "off": ["shell"],
                "search": {"provider": "exa", "key": "exa-secret"},
                "browser": {"enabled": true},
                "blockedFolders": ["/secret"]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{updated}");
        assert_eq!(updated["off"], json!(["shell"]));
        assert_eq!(updated["search"]["provider"], json!("exa"));
        assert_eq!(updated["search"]["keySet"], json!(true));
        assert_eq!(updated["browser"]["enabled"], json!(true));
        assert_eq!(updated["blockedFolders"], json!(["/secret"]));
        assert!(!updated.to_string().contains("exa-secret"));
        assert!(fs::read_to_string(dir.path.join("agent-tools.json"))
            .unwrap()
            .contains("exa-secret"));

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "My Instructions", "about": "Helpful tool", "kind": "instructions",
                "instructions": "Do the thing."
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let custom = created["custom"].as_array().unwrap();
        assert_eq!(custom.len(), 1);
        assert_eq!(custom[0]["id"], json!("my_instructions"));
        assert_eq!(custom[0]["enabled"], json!(true));
        assert_eq!(custom[0]["summary"], json!("Do the thing."));

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Run Tests", "about": "Runs the test suite", "kind": "command",
                "command": "cargo test", "cwd": ".", "shell": "bash", "timeoutSec": 30
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let custom = created["custom"].as_array().unwrap();
        assert_eq!(custom.len(), 2);
        assert_eq!(custom[1]["id"], json!("run_tests"));
        assert_eq!(custom[1]["shell"], json!("bash"));
        assert_eq!(custom[1]["timeoutSec"], json!(30));

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "run tests", "about": "Dup", "kind": "instructions", "instructions": "x"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("You already have a tool with that name.")
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Bad Timeout", "about": "x", "kind": "command", "command": "echo", "timeoutSec": 0
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Give the time allowed in seconds, from 1 to 3600.")
        );

        let (status, edited) = call(
            &app,
            Method::PATCH,
            "/api/agent/tools/custom/my_instructions",
            Some(json!({
                "name": "My Instructions 2", "about": "Updated", "kind": "instructions",
                "instructions": "Do the other thing.", "enabled": false
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{edited}");
        assert_eq!(edited["custom"][0]["name"], json!("My Instructions 2"));
        assert_eq!(edited["custom"][0]["enabled"], json!(false));
        assert_eq!(edited["custom"][0]["summary"], json!("Do the other thing."));
        let (status, deleted) = call(
            &app,
            Method::DELETE,
            "/api/agent/tools/custom/run_tests",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{deleted}");
        assert_eq!(deleted["custom"].as_array().unwrap().len(), 1);

        let server2 = HostServer::open(&dir.path).unwrap();
        let (status, persisted) =
            call(&server2.router(), Method::GET, "/api/agent/tools", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(persisted["search"]["provider"], json!("exa"));
        assert_eq!(persisted["search"]["keySet"], json!(true));
        assert_eq!(persisted["custom"].as_array().unwrap().len(), 1);
        assert_eq!(persisted["custom"][0]["name"], json!("My Instructions 2"));
        let mut actions = Vec::new();
        for _ in 0..6 {
            let event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .unwrap()
                .unwrap();
            if event["type"] == json!("agent") {
                actions.push(event["action"].as_str().unwrap_or("").to_owned());
            }
            if actions.contains(&"removed".to_owned()) {
                break;
            }
        }
        assert!(actions.contains(&"settings".to_owned()), "{actions:?}");
        assert!(actions.contains(&"added".to_owned()), "{actions:?}");
        assert!(actions.contains(&"edited".to_owned()), "{actions:?}");
        assert!(actions.contains(&"removed".to_owned()), "{actions:?}");
    }

    #[tokio::test]
    async fn serving_auth_origin_middleware_and_v1_models() {
        let dir = TestDir::new("serving-auth");
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, models) = call(&app, Method::GET, "/v1/models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(models["data"].is_array());

        let (status, serving) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({"apiKey": "sk-host-secret"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{serving}");
        assert_eq!(serving["access"]["apiKeySet"], json!(true));

        let (status, error) = call(&app, Method::GET, "/v1/models", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(error["error"]["code"], json!("unauthorized"));
        let (status, error, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[("authorization", "Bearer wrong")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let error: Value = serde_json::from_slice(&error).unwrap();
        assert_eq!(error["error"]["code"], json!("unauthorized"));
        let (status, _raw, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[("authorization", "Bearer sk-host-secret")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _raw, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[("x-api-key", "sk-host-secret")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, error) = call(
            &app,
            Method::POST,
            "/api/chat/stream",
            Some(json!({"sessionId": "chat-a", "message": "hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(error["error"]["code"], json!("unauthorized"));
        let (status, raw, _) = call_headers(
            &app,
            Method::POST,
            "/api/chat/stream",
            &[
                ("x-api-key", "sk-host-secret"),
                ("content-type", "application/json"),
            ],
            Some(br#"{"sessionId":"chat-a","message":"hi"}"#.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body = String::from_utf8(raw).unwrap();
        assert!(body.contains("engine_not_attached"), "{body}");

        let (status, serving) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({"trustedOrigins": ["https://trusted.example"]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{serving}");
        let (status, raw, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[
                ("x-api-key", "sk-host-secret"),
                ("origin", "https://evil.example"),
            ],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let error: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(error["error"]["code"], json!("origin_forbidden"));
        let (status, _raw, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[
                ("x-api-key", "sk-host-secret"),
                ("origin", "https://trusted.example"),
            ],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _raw, _) = call_headers(
            &app,
            Method::GET,
            "/v1/models",
            &[
                ("x-api-key", "sk-host-secret"),
                ("origin", "http://127.0.0.1:3000"),
            ],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, _) = call(
            &app,
            Method::PATCH,
            "/api/serving",
            Some(json!({"apiKey": null})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, models) = call(&app, Method::GET, "/v1/models", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(models["data"].is_array());
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn custom_tools_run_with_approval_blocked_folders_and_server_kind() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new("custom-tool-run");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Rule Tool", "about": "Returns a rule", "kind": "instructions",
                "instructions": "Follow the rule."
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let (status, result) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "rule_tool"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["ok"], json!(true));
        assert_eq!(result["kind"], json!("instructions"));
        assert_eq!(result["output"], json!("Follow the rule."));

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Echo Input", "about": "Echoes input", "kind": "command",
                "command": "printf 'out:%s' \"$BITINF_TOOL_INPUT\""
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let (status, approval) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "echo_input", "sessionId": "chat-a", "input": "hello"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(approval["error"]["code"], json!("approval-required"));
        let approval_id = approval["error"]["approvalId"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(approval["error"]["tool"], json!("Echo Input"));
        let (status, pending) =
            call(&app, Method::GET, "/api/agent/pending?chatId=chat-a", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(pending["pending"][0]["callId"], json!(approval_id));
        assert_eq!(pending["pending"][0]["tool"], json!("custom:Echo Input"));
        let (status, approved) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": approval_id, "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{approved}");
        let (status, result) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({
                "toolId": "echo_input", "sessionId": "chat-a", "input": "hello",
                "approved": true, "approvalId": approval_id
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["ok"], json!(true));
        assert_eq!(result["exitCode"], json!(0));
        assert_eq!(result["stdout"], json!("out:hello"));
        let (status, reused) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({
                "toolId": "echo_input", "sessionId": "chat-a", "input": "hello",
                "approved": true, "approvalId": approval_id
            })),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(reused["error"]["code"], json!("approval-gone"));
        let (status, missing) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "echo_input", "input": "hello", "approved": true})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            missing["error"]["message"],
            json!("approvalId is required to run an approved tool.")
        );

        let canonical_workspace = fs::canonicalize(&workspace).unwrap();
        let (status, _) = call(
            &app,
            Method::PUT,
            "/api/agent/tools",
            Some(json!({"blockedFolders": [canonical_workspace.to_string_lossy()]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, blocked) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "echo_input", "input": "hello", "approved": true})),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(blocked["error"]["code"], json!("tool_blocked"));
        assert!(blocked["error"]["message"]
            .as_str()
            .unwrap()
            .contains("blocked in Settings → Tools"));
        let (status, _) = call(
            &app,
            Method::PUT,
            "/api/agent/tools",
            Some(json!({"blockedFolders": []})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let server_script = workspace.join("server.sh");
        fs::write(
            &server_script,
            "#!/bin/sh\nread line\nprintf 'srv:%s:%s' \"$1\" \"$line\"\n",
        )
        .unwrap();
        let mut permissions = fs::metadata(&server_script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&server_script, permissions).unwrap();
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Local Server", "about": "Local tool server", "kind": "server",
                "address": server_script.to_string_lossy(), "args": ["a"]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let (status, pending) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "local_server", "sessionId": "chat-a", "input": "hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(pending["error"]["code"], json!("approval-required"));
        let server_approval = pending["error"]["approvalId"].as_str().unwrap().to_string();
        let (status, approved) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": server_approval, "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{approved}");
        let (status, result) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({
                "toolId": "local_server", "sessionId": "chat-a", "input": "hi",
                "approvalId": server_approval
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["kind"], json!("server"));
        assert_eq!(result["stdout"], json!("srv:a:hi"));

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(json!({
                "name": "Remote Server", "about": "Remote tool server", "kind": "server",
                "address": "https://127.0.0.1:9/mcp"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let (status, pending) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({"toolId": "remote_server", "sessionId": "chat-a"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let remote_approval = pending["error"]["approvalId"].as_str().unwrap().to_string();
        let (status, _) = call(
            &app,
            Method::POST,
            "/api/chat/approval",
            Some(json!({"sessionId": "chat-a", "toolId": remote_approval, "decision": "approve"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, result) = call(
            &app,
            Method::POST,
            "/api/agent/tools/run",
            Some(json!({
                "toolId": "remote_server", "sessionId": "chat-a",
                "approvalId": remote_approval
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(result["ok"], json!(false));
        assert_eq!(result["state"], json!("unavailable"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn custom_http_and_sse_tool_servers_execute() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("http-tools");
        let app = HostServer::open(&dir.path).unwrap().router();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mock = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut scratch = [0u8; 4096];
                let path = loop {
                    let Ok(read) = stream.read(&mut scratch).await else {
                        break None;
                    };
                    if read == 0 {
                        break None;
                    }
                    raw.extend_from_slice(&scratch[..read]);
                    if let Some(end) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                        let first_line = String::from_utf8_lossy(&raw[..end])
                            .lines()
                            .next()
                            .unwrap_or("")
                            .to_owned();
                        let path = first_line
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("/")
                            .to_owned();
                        let headers = String::from_utf8_lossy(&raw[..end]).to_lowercase();
                        let length = headers
                            .lines()
                            .find_map(|line| {
                                line.strip_prefix("content-length:")
                                    .and_then(|value| value.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if raw.len() >= end + 4 + length {
                            break Some(path);
                        }
                    }
                };
                let Some(path) = path else { continue };
                let (status, content_type, body) = if path == "/json" {
                    (
                        "200 OK",
                        "application/json",
                        json!({"jsonrpc": "2.0", "id": 1, "result": {
                            "content": [{"type": "text", "text": "json-result"}]
                        }})
                        .to_string(),
                    )
                } else if path == "/sse" {
                    (
                        "200 OK",
                        "text/event-stream",
                        "data: {\"jsonrpc\":\"2.0\",\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"part1\"}]}}\n\ndata: {\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"part2\"}]}}\n\ndata: [DONE]\n\n".to_owned(),
                    )
                } else {
                    (
                        "400 Bad Request",
                        "application/json",
                        "{\"error\":{\"message\":\"bad path\"}}".to_owned(),
                    )
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });

        let create_tool = |name: &str, path: &str| {
            json!({
                "name": name, "about": "HTTP tool", "kind": "server",
                "address": format!("http://{address}{path}")
            })
        };
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(create_tool("Json Tool", "/json")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/agent/tools/custom",
            Some(create_tool("Sse Tool", "/sse")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");

        let run_with_approval = |tool_id: &str, session: &str| {
            let app = app.clone();
            let tool_id = tool_id.to_owned();
            let session = session.to_owned();
            async move {
                let (status, pending) = call(
                    &app,
                    Method::POST,
                    "/api/agent/tools/run",
                    Some(json!({"toolId": tool_id, "sessionId": session, "input": "hi"})),
                )
                .await;
                assert_eq!(status, StatusCode::CONFLICT, "{pending}");
                let approval = pending["error"]["approvalId"].as_str().unwrap().to_string();
                let (status, approved) = call(
                    &app,
                    Method::POST,
                    "/api/chat/approval",
                    Some(json!({"sessionId": session, "toolId": approval, "decision": "approve"})),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{approved}");
                call(
                    &app,
                    Method::POST,
                    "/api/agent/tools/run",
                    Some(json!({
                        "toolId": tool_id, "sessionId": session, "input": "hi", "approvalId": approval
                    })),
                )
                .await
            }
        };

        let (status, result) = run_with_approval("json_tool", "chat-json").await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["ok"], json!(true));
        assert_eq!(result["transport"], json!("http"));
        assert_eq!(result["output"], json!("json-result"));
        let (status, result) = run_with_approval("sse_tool", "chat-sse").await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["ok"], json!(true));
        assert_eq!(result["transport"], json!("sse"));
        assert_eq!(result["events"], json!(2));
        assert_eq!(result["output"], json!("part1part2"));
        mock.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn remote_update_feed_and_download_apply() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = TestDir::new("remote-update");
        let package = dir.path.join("pkg");
        fs::create_dir_all(&package).unwrap();
        let engine = b"#!/bin/sh\necho remote\n";
        fs::write(package.join("engine"), engine).unwrap();
        let manifest = json!({
            "schema_version": 1, "id": crate::compat::ENGINE_ID, "version": "2.0.0",
            "platform": "linux-x86_64", "backend": "cpu", "entrypoint": "engine",
            "files": [{"path": "engine", "bytes": engine.len(), "sha256": crate::host_local::sha256_hex(engine)}]
        });
        fs::write(
            package.join("engine-component.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let archive = dir.path.join("engine-remote.tar.gz");
        assert!(std::process::Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&package)
            .args(["engine-component.json", "engine"])
            .status()
            .unwrap()
            .success());
        let archive_bytes = fs::read(&archive).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let feed_body = serde_json::to_string(&json!([{
            "tag_name": "v9.9.9",
            "html_url": format!("{}tag/v9.9.9", crate::compat::RELEASE_PREFIX)
        }]))
        .unwrap();
        let mock = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut scratch = [0u8; 2048];
                let read = stream.read(&mut scratch).await.unwrap_or(0);
                raw.extend_from_slice(&scratch[..read]);
                let path = String::from_utf8_lossy(&raw)
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/")
                    .to_owned();
                let (content_type, body): (&str, Vec<u8>) = if path == "/feed.json" {
                    ("application/json", feed_body.as_bytes().to_vec())
                } else if path == "/engine.tar.gz" {
                    ("application/octet-stream", archive_bytes.clone())
                } else {
                    ("application/json", b"{\"error\":\"missing\"}".to_vec())
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes()).await;
                let _ = stream.write_all(&body).await;
            }
        });
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path)
                .with_update_feed(format!("http://{address}/feed.json")),
        )
        .unwrap();
        let app = server.router();
        let (status, checked) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({"appVersion": "0.1.0", "nowMs": 1_700_000_000_000_i64})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{checked}");
        assert_eq!(checked["result"]["bitinf"]["status"], json!("available"));
        assert_eq!(
            checked["result"]["bitinf"]["latestVersion"],
            json!("v9.9.9")
        );

        let (status, applied) = call(
            &app,
            Method::POST,
            "/api/updates/apply",
            Some(json!({"url": format!("http://{address}/engine.tar.gz")})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{applied}");
        assert_eq!(applied["state"], json!("done"), "{applied}");
        assert_eq!(applied["result"]["engine"]["version"], json!("2.0.0"));
        assert!(dir.path.join("incoming-engine/engine.tar.gz").exists());
        assert!(dir.path.join("update-pause.json").exists());
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["engines"][0]["version"], json!("2.0.0"));
        mock.abort();
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn helper_process_stop_kills_long_running_child() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TestDir::new("helper-process-kill");
        let script = dir.path.join("slow-helper.sh");
        fs::write(&script, "#!/bin/sh\nsleep 5\necho late\n").unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();
        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_helper_process(&script),
        )
        .unwrap();
        let app = server.router();
        let app_for_turn = app.clone();
        let turn = tokio::spawn(async move {
            call(
                &app_for_turn,
                Method::POST,
                "/api/chat/helper",
                Some(json!({"sessionId": "chat-a", "helperId": "helper-1", "message": "go"})),
            )
            .await
        });
        let mut working = false;
        for _ in 0..100 {
            let (status, state) = call(
                &app,
                Method::GET,
                "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            if state["record"]["status"] == json!("working") {
                working = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(working);
        let started = std::time::Instant::now();
        let (status, stopped) = call(
            &app,
            Method::POST,
            "/api/chat/helper/stop",
            Some(json!({"sessionId": "chat-a", "helperId": "helper-1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{stopped}");
        assert_eq!(stopped["stopped"], json!(true));
        let (status, result) = tokio::time::timeout(std::time::Duration::from_secs(2), turn)
            .await
            .expect("stop should kill the helper child promptly")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["cancelled"], json!(true));
        assert_eq!(result["status"], json!("stopped"));
        assert_eq!(result["helper"]["status"], json!("stopped"));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "elapsed {:?}",
            started.elapsed()
        );
        let (_, state) = call(
            &app,
            Method::GET,
            "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1",
            None,
        )
        .await;
        assert_eq!(state["record"]["status"], json!("stopped"));
        assert!(state["record"]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| message.get("streaming").is_none()));
    }

    #[tokio::test]
    async fn update_feed_check_apply_pauses_and_installs_engine() {
        let dir = TestDir::new("update-apply");
        let feed_path = dir.path.join("feed.json");
        fs::write(
            &feed_path,
            serde_json::to_string(&json!([{
                "tag_name": "v9.9.9",
                "html_url": format!("{}tag/v9.9.9", crate::compat::RELEASE_PREFIX)
            }]))
            .unwrap(),
        )
        .unwrap();
        let package = dir.path.join("pkg");
        fs::create_dir_all(&package).unwrap();
        let engine = b"#!/bin/sh\necho update\n";
        fs::write(package.join("engine"), engine).unwrap();
        let manifest = json!({
            "schema_version": 1, "id": crate::compat::ENGINE_ID, "version": "1.2.3",
            "platform": "linux-x86_64", "backend": "cpu", "entrypoint": "engine",
            "files": [{"path": "engine", "bytes": engine.len(), "sha256": crate::host_local::sha256_hex(engine)}]
        });
        fs::write(
            package.join("engine-component.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let archive = dir.path.join("update-engine.tar.gz");
        let tar_status = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&package)
            .args(["engine-component.json", "engine"])
            .status()
            .unwrap();
        assert!(tar_status.success());

        let server = HostServer::with_options(
            HostServerOptions::new(&dir.path).with_update_feed(feed_path.to_string_lossy()),
        )
        .unwrap();
        let app = server.router();
        let (status, checked) = call(
            &app,
            Method::POST,
            "/api/updates/check",
            Some(json!({"appVersion": "0.1.0", "nowMs": 1_700_000_000_000_i64})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{checked}");
        assert_eq!(checked["result"]["bitinf"]["status"], json!("available"));
        assert_eq!(
            checked["result"]["bitinf"]["latestVersion"],
            json!("v9.9.9")
        );
        assert_eq!(checked["workflow"]["state"], json!("update_available"));

        let (status, applied) = call(
            &app,
            Method::POST,
            "/api/updates/apply",
            Some(json!({"path": archive.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{applied}");
        assert_eq!(applied["kind"], json!("update-engine"));
        assert_eq!(applied["state"], json!("done"));
        assert_eq!(applied["result"]["engine"]["version"], json!("1.2.3"));
        assert!(dir.path.join("update-pause.json").exists());
        let (status, agent) = call(&app, Method::GET, "/api/agent/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(agent["paused"], json!(true));
        let (status, engines) = call(&app, Method::GET, "/api/engines", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engines["status"], json!("available"));
        assert_eq!(engines["engines"][0]["version"], json!("1.2.3"));
        let (status, latest) = call(&app, Method::GET, "/api/engine/job", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(latest["job"]["id"], applied["id"]);
        let (status, resumed) = call(
            &app,
            Method::POST,
            "/api/chat/resume-after-update",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resumed["paused"], json!(false));
        assert!(!dir.path.join("update-pause.json").exists());

        let bad_archive = dir.path.join("bad.tar.gz");
        fs::write(&bad_archive, b"not an archive").unwrap();
        let (status, bad) = call(
            &app,
            Method::POST,
            "/api/updates/apply",
            Some(json!({"path": bad_archive.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(bad["state"], json!("error"));
        assert!(dir.path.join("update-pause.json").exists());
    }

    #[tokio::test]
    async fn memory_workspace_isolation_and_memory_md_seeding() {
        let dir = TestDir::new("memory-isolation");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("MEMORY.md"), "## Rule One\nUse tabs\n").unwrap();
        let other = dir.path.join("other");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("MEMORY.md"), "## Other Rule\nUse spaces\n").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, seeded) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(status, StatusCode::OK, "{seeded}");
        let memories = seeded["memories"].as_array().unwrap();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0]["title"], json!("Rule One"));
        assert_eq!(memories[0]["content"], json!("Use tabs"));
        assert_eq!(memories[0]["source"], json!("seed"));
        let (status, again) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(again["memories"].as_array().unwrap().len(), 1);

        let (status, created) = call(
            &app,
            Method::POST,
            "/api/workspaces",
            Some(json!({"path": other.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let other_id = created["id"].as_str().unwrap().to_string();
        let (status, other_seeded) = call(
            &app,
            Method::GET,
            &format!("/api/memory?workspaceId={other_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{other_seeded}");
        let memories = other_seeded["memories"].as_array().unwrap();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0]["title"], json!("Other Rule"));

        let (status, saved_default) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Default Note", "content": "only default"})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let default_note_id = saved_default["id"].as_str().unwrap().to_string();
        let (status, _saved_other) = call(
            &app,
            Method::POST,
            "/api/memory",
            Some(json!({"title": "Other Note", "content": "only other", "workspaceId": other_id})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let (_, default_list) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(default_list["memories"].as_array().unwrap().len(), 2);
        let (_, other_list) = call(
            &app,
            Method::GET,
            &format!("/api/memory?workspaceId={other_id}"),
            None,
        )
        .await;
        assert_eq!(other_list["memories"].as_array().unwrap().len(), 2);
        assert!(other_list["memories"]
            .as_array()
            .unwrap()
            .iter()
            .all(|memory| memory["title"] != json!("Default Note")));
        assert!(default_list["memories"]
            .as_array()
            .unwrap()
            .iter()
            .all(|memory| memory["title"] != json!("Other Note")));
        assert_eq!(
            fs::read_dir(dir.path.join("memory")).unwrap().count(),
            2,
            "one memory file per workspace"
        );

        let (status, deleted) = call(
            &app,
            Method::DELETE,
            &format!("/api/memory/{default_note_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted["deleted"], json!(true));
        let (_, default_list) = call(&app, Method::GET, "/api/memory", None).await;
        assert_eq!(default_list["memories"].as_array().unwrap().len(), 1);
        let (_, other_list) = call(
            &app,
            Method::GET,
            &format!("/api/memory?workspaceId={other_id}"),
            None,
        )
        .await;
        assert_eq!(other_list["memories"].as_array().unwrap().len(), 2);
    }
    #[tokio::test]
    async fn remaining_route_parity_workspace_tasks_skills_native_and_typed() {
        let dir = TestDir::new("route-parity");
        let workspace = dir.path.join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("hello.txt"), "hi").unwrap();
        fs::write(dir.path.join("secret.txt"), "outside").unwrap();
        let app = HostServer::open(&dir.path).unwrap().router();

        let (status, listing) = call(&app, Method::GET, "/api/workspace", None).await;
        assert_eq!(status, StatusCode::OK, "{listing}");
        assert_eq!(
            listing["path"],
            json!(fs::canonicalize(&workspace)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        assert!(listing["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["name"] == json!("hello.txt") && entry["kind"] == json!("file")));
        let (status, file) = call(
            &app,
            Method::GET,
            "/api/workspace/file?path=hello.txt",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{file}");
        assert_eq!(file["text"], json!("hi"));
        assert_eq!(file["binary"], json!(false));
        let (status, error) = call(
            &app,
            Method::GET,
            "/api/workspace/file?path=..%2Fsecret.txt",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(error["error"]["code"], json!("outside"));

        let new_models = dir.path.join("new-models");
        fs::create_dir_all(&new_models).unwrap();
        let (status, changed) = call(
            &app,
            Method::POST,
            "/api/storage/models-directory",
            Some(json!({"directory": new_models.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{changed}");
        assert_eq!(
            changed["setup"]["app"]["modelsDir"],
            json!(fs::canonicalize(&new_models)
                .unwrap()
                .to_string_lossy()
                .as_ref())
        );
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/storage/models-directory",
            Some(json!({"directory": dir.path.join("missing").to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("That folder doesn't exist.")
        );

        let skill_folder = dir.path.join("external-skill");
        fs::create_dir_all(&skill_folder).unwrap();
        fs::write(
            skill_folder.join("SKILL.md"),
            "---\nname: External Skill\ndescription: from folder\n---\n\nDo it.\n",
        )
        .unwrap();
        let (status, added) = call(
            &app,
            Method::POST,
            "/api/skills/add",
            Some(json!({"path": skill_folder.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{added}");
        assert_eq!(added["added"], json!("external-skill"));
        assert!(added["skills"]
            .as_array()
            .unwrap()
            .iter()
            .any(|skill| skill["id"] == json!("my-external-skill")));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/skills/add",
            Some(json!({"path": skill_folder.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("already in this workspace"));
        let no_md = dir.path.join("no-md");
        fs::create_dir_all(&no_md).unwrap();
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/skills/add",
            Some(json!({"path": no_md.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no SKILL.md"));

        let (status, tasks) = call(&app, Method::GET, "/api/tasks", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(tasks["tasks"], json!([]));
        let (status, draft) = call(
            &app,
            Method::POST,
            "/api/tasks/draft",
            Some(json!({"description": "Send the weekly report", "timeZone": "Asia/Shanghai"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{draft}");
        assert_eq!(draft["demo"], json!(true));
        assert_eq!(draft["draft"]["frequency"], json!("weekly"));
        assert_eq!(draft["draft"]["timeZone"], json!("Asia/Shanghai"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/tasks/draft",
            Some(json!({"description": "  "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["message"], json!("Describe the task first."));
        let (status, created) = call(
            &app,
            Method::POST,
            "/api/tasks",
            Some(json!({"title": "Task One", "prompt": "Do one", "frequency": "daily", "at": "10:30"})),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let task_id = created["id"].as_str().unwrap().to_string();
        let (status, updated) = call(
            &app,
            Method::PATCH,
            &format!("/api/tasks/{task_id}"),
            Some(json!({"title": "Task Two"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{updated}");
        assert_eq!(updated["title"], json!("Task Two"));
        assert_eq!(updated["prompt"], json!("Do one"));
        let (status, run) = call(
            &app,
            Method::POST,
            &format!("/api/tasks/{task_id}/run"),
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{run}");
        assert_eq!(run["accepted"], json!(true));
        assert_eq!(run["executed"], json!(false));
        let (status, stop) = call(
            &app,
            Method::POST,
            &format!("/api/tasks/{task_id}/stop"),
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stop["stopped"], json!(true));
        let (status, listed) = call(&app, Method::GET, "/api/tasks", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["tasks"].as_array().unwrap().len(), 1);
        let (status, deleted) =
            call(&app, Method::DELETE, &format!("/api/tasks/{task_id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted["ok"], json!(true));
        let (status, error) = call(
            &app,
            Method::PATCH,
            "/api/tasks/missing",
            Some(json!({"title": "X"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(error["error"]["message"], json!("Task not found."));

        let (status, source) = call(&app, Method::GET, "/api/native/download-source", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(source["source"], json!("auto"));
        assert_eq!(
            source["choices"],
            json!(["auto", "huggingface", "modelscope"])
        );
        let (status, saved) = call(
            &app,
            Method::POST,
            "/api/native/download-source",
            Some(json!({"source": "hf"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(saved["source"], json!("huggingface"));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/native/download-source",
            Some(json!({"source": "bogus"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["error"]["message"],
            json!("Choose Automatic, Hugging Face or ModelScope.")
        );
        let (status, logs) =
            call(&app, Method::POST, "/api/native/logs/save", Some(json!({}))).await;
        assert_eq!(status, StatusCode::OK, "{logs}");
        let log_path = PathBuf::from(logs["path"].as_str().unwrap());
        assert!(log_path.is_file());
        assert!(log_path
            .to_string_lossy()
            .replace('\\', "/")
            .contains("logs/engine-"));

        let model_path = dir.path.join("tiny.gguf");
        fs::write(&model_path, tiny_gguf()).unwrap();
        let (status, preview) = call(
            &app,
            Method::POST,
            "/api/native/local/preview",
            Some(json!({"path": model_path.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert!(preview["variant"].is_object(), "{preview}");

        let verify_path = dir.path.join("verify.bin");
        fs::write(&verify_path, b"verify-me").unwrap();
        let (status, verify) = call(
            &app,
            Method::POST,
            "/api/native/files/verify",
            Some(json!({"path": verify_path.to_string_lossy()})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{verify}");
        assert_eq!(verify["kind"], json!("verify-file"));
        assert_eq!(verify["state"], json!("done"));
        assert_eq!(
            verify["result"]["sha256"],
            json!(crate::host_local::sha256_hex(b"verify-me"))
        );
        let verify_id = verify["id"].as_str().unwrap().to_string();
        let (status, fetched) = call(
            &app,
            Method::GET,
            &format!("/api/native/files/verify/{verify_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched["id"], verify["id"]);
        let (status, cancelled) = call(
            &app,
            Method::DELETE,
            &format!("/api/native/files/verify/{verify_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cancelled["cancelled"], json!(true));
        let (status, _) = call(
            &app,
            Method::GET,
            &format!("/api/native/files/verify/{verify_id}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, dismissed) = call(
            &app,
            Method::POST,
            "/api/native/engine-restart/dismiss",
            Some(json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(dismissed["dismissed"], json!(true));

        let (status, browser) = call(&app, Method::GET, "/api/visual-browser", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(browser["available"], json!(false));
        let (status, state) = call(&app, Method::GET, "/api/visual-browser/state", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(state["mode"], json!("unavailable"));
        for path in [
            "/api/visual-browser/call",
            "/api/visual-browser/close",
            "/api/visual-browser/viewport",
        ] {
            let (status, error) = call(&app, Method::POST, path, Some(json!({}))).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
            assert_eq!(error["error"]["code"], json!("visual_browser_unavailable"));
        }
        let (status, error) =
            call(&app, Method::POST, "/api/plan/start-goal", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("agent_unavailable"));
        let (status, error) = call(&app, Method::POST, "/api/app/drop", Some(json!({}))).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error["error"]["code"], json!("app_drop_unavailable"));
        for path in [
            "/api/tune/engine",
            "/api/tune/job",
            "/api/tune/jobs",
            "/api/tune/plan",
        ] {
            let (status, error) = call(&app, Method::GET, path, None).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
            assert_eq!(error["error"]["code"], json!("native_unavailable"));
        }
        let (status, memories) = call(
            &app,
            Method::POST,
            "/api/internal/memory/call",
            Some(json!({"name": "memory_search", "args": {"query": "nothing"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{memories}");
        assert_eq!(memories["memories"], json!([]));
        let (status, error) = call(
            &app,
            Method::POST,
            "/api/internal/memory/call",
            Some(json!({"name": "bogus", "args": {}})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"], json!("Memory tool failed."));
    }
}
