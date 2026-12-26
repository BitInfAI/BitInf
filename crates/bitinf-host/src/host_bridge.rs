//! Clean bridge from the host stores to the Rust `bitinf-serve` API.
//!
//! The host owns the desktop data (`state.json`, model connections, local
//! model references, chats, runtime instances, update checks). `bitinf-serve`
//! owns the OpenAI/Anthropic-compatible `/v1` HTTP API. This module builds a
//! deterministic [`HostBridgeSnapshot`] and maps its model data into
//! [`bitinf_serve::server::AppState`], so `bitinf host --serve-port ...` can
//! run both APIs in one process without duplicating state.
//!
//! The update workflow/result and chat list are carried in the snapshot for
//! callers that expose them (the host router already serves them at
//! `/api/updates/check` and `/api/chats`); `bitinf-serve` has no update/chat
//! storage routes, so those two stay host-owned.

use axum::Router;
use serde::{Deserialize, Serialize};

use crate::host_server::{HostServer, HostServerError};
use crate::host_store::ChatList;
use crate::updates::UpdateCheckResult;
use crate::workflows::UpdateWorkflow;

/// One model as seen by the bridge.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HostBridgeModel {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// `available`, `installed`, `loaded`, `local` or `remembered`.
    pub state: String,
    pub loaded: bool,
    pub default: bool,
    /// `library`, `local` or `state`.
    pub kind: String,
}

/// Serializable model/update/chat view of one host process.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HostBridgeSnapshot {
    pub models: Vec<HostBridgeModel>,
    pub state_current: Option<String>,
    pub state_loaded: Option<String>,
    pub runtime_revision: u64,
    pub update_workflow: UpdateWorkflow,
    pub update_result: Option<UpdateCheckResult>,
    pub chats: ChatList,
}

impl HostBridgeSnapshot {
    /// Distinct advertised model ids in deterministic order (library order,
    /// then local/remembered ids).
    pub fn model_ids(&self) -> Vec<String> {
        let mut ids = Vec::new();
        for model in &self.models {
            if !ids.contains(&model.id) {
                ids.push(model.id.clone());
            }
        }
        ids
    }

    /// The default model advertised by `bitinf-serve`: the default runtime
    /// instance, then the remembered loaded/current model, then the first
    /// listed model, else `"unknown"`.
    pub fn default_model(&self) -> String {
        if let Some(model) = self.models.iter().find(|model| model.default) {
            return model.id.clone();
        }
        if let Some(id) = self
            .state_loaded
            .clone()
            .or_else(|| self.state_current.clone())
        {
            return id;
        }
        self.models
            .first()
            .map(|model| model.id.clone())
            .unwrap_or_else(|| "unknown".into())
    }

    /// OpenAI-style `GET /v1/models` payload for the snapshot. `bitinf-serve`
    /// renders the same shape from `AppState::with_models(model_ids())`;
    /// callers build that state with `default_model()` and `model_ids()`.
    pub fn openai_models_payload(&self) -> serde_json::Value {
        self.openai_models_payload_with_created(0)
    }

    /// Same payload with the `created` timestamp the serve process started
    /// at, matching `bitinf_serve::server::models_response`.
    pub fn openai_models_payload_with_created(&self, created: u64) -> serde_json::Value {
        let ids = self.model_ids();
        let default = self.default_model();
        let data: Vec<serde_json::Value> = if ids.is_empty() {
            vec![
                serde_json::json!({"id": default, "object": "model", "created": created, "owned_by": "bitinf"}),
            ]
        } else {
            ids.iter()
                .map(|id| {
                    serde_json::json!({"id": id, "object": "model", "created": created, "owned_by": "bitinf"})
                })
                .collect()
        };
        serde_json::json!({"object": "list", "data": data})
    }

    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }
}

/// Clonable adapter pairing a host server with its `bitinf-serve` state.
#[derive(Clone)]
pub struct HostServeBridge {
    server: HostServer,
}

impl HostServeBridge {
    pub fn new(server: HostServer) -> Self {
        Self { server }
    }

    pub fn host(&self) -> &HostServer {
        &self.server
    }

    /// Current model/update/chat snapshot.
    pub fn snapshot(&self) -> Result<HostBridgeSnapshot, HostServerError> {
        self.server.bridge_snapshot()
    }

    /// Snapshot used by the CLI to build a `bitinf-serve` `AppState`.
    pub fn serve_snapshot(&self) -> Result<HostBridgeSnapshot, HostServerError> {
        self.snapshot()
    }

    /// Host API router (desktop `/api/*` endpoints).
    pub fn host_router(&self) -> Router {
        self.server.router()
    }
}
