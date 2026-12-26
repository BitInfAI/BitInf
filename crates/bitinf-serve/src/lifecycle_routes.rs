//! Model lifecycle and engine status API.
//!
//! Routes (wired in [`crate::server::router`]):
//!
//! * `POST /v1/models/load` — load the served model.
//! * `POST /v1/models/unload` — release the served model.
//! * `GET /v1/engine/status` (and `/api/engine/status`) — report engine state.
//!
//! reference `4f07a6b18` exposes `/v1/load`, `/v1/unload` and `GET /v1/status`
//! (`terminal/serve/server.py`); it has no `/v1/models/load`,
//! `/v1/models/unload` or `/v1/engine/status` route. This port keeps the
//! baseline behavior that applies here: a successful load/unload body carries
//! `"status": "loaded" | "unloaded"` plus the engine status fields, a busy
//! engine answers `409 {"error":{"type":"model_busy","message":"a request is
//! running or queued"}}`, and a model different from the served one answers
//! `404` with `model_not_found`.
//!
//! The HTTP layer depends only on the injectable [`LifecycleController`]
//! trait stored on [`AppState::lifecycle`]. With no controller attached (the
//! scaffold / a server without a real engine) all three routes answer
//! `503` with code `engine_not_attached`.

use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};

use crate::server::AppState;

/// Typed engine lifecycle status returned by the status endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Whether the model is currently loaded and ready to serve.
    pub loaded: bool,
    /// Whether an inference turn is running.
    #[serde(default)]
    pub busy: bool,
    /// Number of queued inference requests.
    #[serde(default)]
    pub queued: u32,
    /// The served model id, when the engine reports one.
    #[serde(default)]
    pub model: Option<String>,
    /// Engine/build identity, when the engine reports one.
    #[serde(default)]
    pub engine: Option<String>,
}

/// Request body for load/unload. An empty body and `{}` both mean "use the
/// served model"; a different `model` is rejected by the controller.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleRequest {
    #[serde(default)]
    pub model: Option<String>,
}

/// Successful load/unload body: `status` ("loaded"/"unloaded") plus the
/// engine status fields, mirroring reference's `{"status": result, **v1_status()}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleResponse {
    pub status: String,
    #[serde(flatten)]
    pub engine: EngineStatus,
}

/// Error returned by a lifecycle controller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleError {
    pub status: u16,
    pub error_type: String,
    pub message: String,
    pub code: Option<String>,
}

impl LifecycleError {
    /// 400 `invalid_request_error`.
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            error_type: "invalid_request_error".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    /// 404 model-not-found, matching reference's load/unload model mismatch.
    pub fn model_not_found(model: &str) -> Self {
        Self {
            status: 404,
            error_type: "invalid_request_error".to_owned(),
            message: format!("model not found: {model}"),
            code: Some("model_not_found".to_owned()),
        }
    }

    /// 409 busy, matching reference's `ModelBusy` load/unload response.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: 409,
            error_type: "model_busy".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    /// 503 engine unavailable / not attached.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            error_type: "service_unavailable".to_owned(),
            message: message.into(),
            code: Some("engine_unavailable".to_owned()),
        }
    }

    /// 500 internal lifecycle failure.
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            error_type: "server_error".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    /// The JSON error envelope.
    pub fn envelope(&self) -> LifecycleErrorEnvelope {
        LifecycleErrorEnvelope {
            error: LifecycleErrorBody {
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

/// Typed error envelope: `{"error":{"type","message","code"?}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleErrorEnvelope {
    pub error: LifecycleErrorBody,
}

/// The `error` member of [`LifecycleErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecycleErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Injectable lifecycle controller. Implementations own the real load/unload
/// state machine; the routes only validate the HTTP request and map results.
pub trait LifecycleController: Send + Sync {
    /// Current engine status.
    fn status(&self) -> Result<EngineStatus, LifecycleError>;
    /// Load the model (or reject a mismatched `model`).
    fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError>;
    /// Unload the model (or reject a mismatched `model`).
    fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError>;
}

/// Shared lifecycle controller handle stored on [`AppState`].
pub type LifecycleProvider = Arc<dyn LifecycleController>;

fn no_controller_error() -> Response {
    LifecycleError {
        status: 503,
        error_type: "service_unavailable".to_owned(),
        message: "engine lifecycle controller not attached".to_owned(),
        code: Some("engine_not_attached".to_owned()),
    }
    .into_response()
}

fn parse_lifecycle_request(body: &[u8]) -> Result<LifecycleRequest, LifecycleError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(LifecycleRequest::default());
    }
    let value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|error| LifecycleError::bad_request(format!("invalid JSON body: {error}")))?;
    if !value.is_object() {
        return Err(LifecycleError::bad_request("send a JSON object"));
    }
    serde_json::from_value(value)
        .map_err(|error| LifecycleError::bad_request(format!("invalid request body: {error}")))
}

/// `POST /v1/models/load`.
pub async fn load_model_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let request = match parse_lifecycle_request(&body) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let Some(controller) = state.lifecycle.as_ref() else {
        return no_controller_error();
    };
    match controller.load(request.model.as_deref()) {
        Ok(engine) => (
            StatusCode::OK,
            Json(LifecycleResponse {
                status: "loaded".to_owned(),
                engine,
            }),
        )
            .into_response(),
        Err(error) => error.into_response(),
    }
}

/// `POST /v1/models/unload`.
pub async fn unload_model_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let request = match parse_lifecycle_request(&body) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let Some(controller) = state.lifecycle.as_ref() else {
        return no_controller_error();
    };
    match controller.unload(request.model.as_deref()) {
        Ok(engine) => (
            StatusCode::OK,
            Json(LifecycleResponse {
                status: "unloaded".to_owned(),
                engine,
            }),
        )
            .into_response(),
        Err(error) => error.into_response(),
    }
}

/// `GET /v1/engine/status` (and `/api/engine/status`).
pub async fn engine_status_handler(State(state): State<AppState>) -> Response {
    let Some(controller) = state.lifecycle.as_ref() else {
        return no_controller_error();
    };
    match controller.status() {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(error) => error.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::body::{to_bytes, Body};
    use axum::http::{header, Request};
    use axum::Router;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    use crate::middleware::AuthState;
    use crate::server::router;

    struct MockLifecycle {
        status: Result<EngineStatus, LifecycleError>,
        load: Result<EngineStatus, LifecycleError>,
        unload: Result<EngineStatus, LifecycleError>,
        calls: Mutex<Vec<(&'static str, Option<String>)>>,
    }

    impl MockLifecycle {
        fn success() -> Self {
            let loaded = EngineStatus {
                loaded: true,
                busy: false,
                queued: 1,
                model: Some("qwen-test".to_owned()),
                engine: Some("bitinf-fake".to_owned()),
            };
            let unloaded = EngineStatus {
                loaded: false,
                ..loaded.clone()
            };
            Self {
                status: Ok(loaded.clone()),
                load: Ok(loaded),
                unload: Ok(unloaded),
                calls: Mutex::new(Vec::new()),
            }
        }

        fn failing(error: LifecycleError) -> Self {
            Self {
                status: Err(error.clone()),
                load: Err(error.clone()),
                unload: Err(error),
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl LifecycleController for MockLifecycle {
        fn status(&self) -> Result<EngineStatus, LifecycleError> {
            self.calls.lock().unwrap().push(("status", None));
            self.status.clone()
        }

        fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
            self.calls
                .lock()
                .unwrap()
                .push(("load", model.map(str::to_owned)));
            self.load.clone()
        }

        fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
            self.calls
                .lock()
                .unwrap()
                .push(("unload", model.map(str::to_owned)));
            self.unload.clone()
        }
    }

    fn fixed_state() -> AppState {
        AppState::new("bitinf", "qwen-test", "0.1.0", 1_700_000_000)
    }

    async fn request_json(app: Router, method: &str, uri: &str, body: &str) -> Response {
        app.oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap()
    }

    async fn body_json(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn engine_status_returns_typed_status_on_both_aliases() {
        for path in ["/v1/engine/status", "/api/engine/status"] {
            let controller = Arc::new(MockLifecycle::success());
            let state = fixed_state().with_lifecycle_provider(controller.clone());
            let response = request_json(router(state), "GET", path, "").await;
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
            assert_eq!(
                response.headers().get(header::CONTENT_TYPE).unwrap(),
                "application/json"
            );
            assert_eq!(
                body_json(response).await,
                json!({
                    "loaded": true,
                    "busy": false,
                    "queued": 1,
                    "model": "qwen-test",
                    "engine": "bitinf-fake",
                })
            );
            assert_eq!(controller.calls.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn load_and_unload_return_status_and_controller_receives_model() {
        let controller = Arc::new(MockLifecycle::success());
        let state = fixed_state().with_lifecycle_provider(controller.clone());

        let response = request_json(
            router(state.clone()),
            "POST",
            "/v1/models/load",
            r#"{"model":"qwen-test"}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["status"], "loaded");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["busy"], false);
        assert_eq!(body["queued"], 1);
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["engine"], "bitinf-fake");

        // Empty body means "the served model".
        let response = request_json(router(state.clone()), "POST", "/v1/models/unload", "").await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(body["status"], "unloaded");
        assert_eq!(body["loaded"], false);
        let calls = controller.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![("load", Some("qwen-test".to_owned())), ("unload", None),]
        );
    }

    #[tokio::test]
    async fn lifecycle_routes_return_503_without_a_controller() {
        for (method, path, body) in [
            ("GET", "/v1/engine/status", ""),
            ("GET", "/api/engine/status", ""),
            ("POST", "/v1/models/load", r#"{"model":"qwen-test"}"#),
            ("POST", "/v1/models/unload", "{}"),
        ] {
            let response = request_json(router(fixed_state()), method, path, body).await;
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{method} {path}"
            );
            let body = body_json(response).await;
            assert_eq!(body["error"]["type"], "service_unavailable");
            assert_eq!(body["error"]["code"], "engine_not_attached");
            assert_eq!(
                body["error"]["message"],
                "engine lifecycle controller not attached"
            );
        }
    }

    #[tokio::test]
    async fn lifecycle_invalid_bodies_return_400_without_calling_controller() {
        let controller = Arc::new(MockLifecycle::success());
        let state = fixed_state().with_lifecycle_provider(controller.clone());
        for raw in ["{", "[]", r#"{"model":5}"#] {
            for path in ["/v1/models/load", "/v1/models/unload"] {
                let response = request_json(router(state.clone()), "POST", path, raw).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path} {raw}");
                let body = body_json(response).await;
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert!(body["error"]["message"].is_string());
            }
        }
        assert!(
            controller.calls.lock().unwrap().is_empty(),
            "controller must not run for invalid bodies"
        );
    }

    #[tokio::test]
    async fn lifecycle_controller_errors_map_to_http_statuses() {
        let controller = Arc::new(MockLifecycle::failing(LifecycleError::conflict(
            "a request is running or queued",
        )));
        let state = fixed_state().with_lifecycle_provider(controller);
        let response = request_json(router(state), "POST", "/v1/models/load", "{}").await;
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = body_json(response).await;
        assert_eq!(body["error"]["type"], "model_busy");
        assert_eq!(body["error"]["message"], "a request is running or queued");

        let controller = Arc::new(MockLifecycle::failing(LifecycleError::model_not_found(
            "other-model",
        )));
        let state = fixed_state().with_lifecycle_provider(controller);
        let response = request_json(
            router(state),
            "POST",
            "/v1/models/unload",
            r#"{"model":"other-model"}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = body_json(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "model_not_found");

        let controller = Arc::new(MockLifecycle::failing(LifecycleError::unavailable(
            "engine stopped",
        )));
        let state = fixed_state().with_lifecycle_provider(controller);
        let response = request_json(router(state), "GET", "/v1/engine/status", "").await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_json(response).await;
        assert_eq!(body["error"]["type"], "service_unavailable");
        assert_eq!(body["error"]["code"], "engine_unavailable");

        let controller = Arc::new(MockLifecycle::failing(LifecycleError::internal(
            "checkpoint failed",
        )));
        let state = fixed_state().with_lifecycle_provider(controller);
        let response = request_json(router(state), "GET", "/v1/engine/status", "").await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_json(response).await;
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["message"], "checkpoint failed");
    }

    #[tokio::test]
    async fn lifecycle_routes_sit_behind_the_auth_middleware() {
        let controller = Arc::new(MockLifecycle::success());
        let state = fixed_state()
            .with_lifecycle_provider(controller)
            .with_auth(AuthState::from_keys(["alpha"]));
        let app = router(state);
        for (method, path, body) in [
            ("GET", "/v1/engine/status", ""),
            ("POST", "/v1/models/load", "{}"),
            ("POST", "/v1/models/unload", "{}"),
        ] {
            let response = request_json(app.clone(), method, path, body).await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
            let authorized = Request::builder()
                .method(method)
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "alpha")
                .body(Body::from(body.to_owned()))
                .unwrap();
            let response = app.clone().oneshot(authorized).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
        }
    }
}
