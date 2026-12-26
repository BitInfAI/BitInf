//! Reusable API-key authentication middleware for the serving layer.
//!
//! Reference behavior (reference `4f07a6b18`, `terminal/serve/server.py`):
//!
//! * `Service._authorized` — keyless servers admit everything; keyed servers
//!   accept a `Bearer <token>` `Authorization` header or an `x-api-key`
//!   header whose candidate matches a configured key (see [`crate::auth`]).
//! * The refusal body is the OpenAI-style envelope
//!   `{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}`
//!   with status `401`.
//! * Health, metrics and status endpoints stay reachable without a key so
//!   probes and dashboards keep working while the serving endpoints are
//!   protected.
//!
//! The module is split into a pure decision helper ([`decide_request`]) that
//! can be tested without an HTTP runtime, and an axum [`auth_middleware`] /
//! [`with_auth_layer`] wrapper that turns the decision into a response.

use axum::{
    extract::{Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{from_fn_with_state, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde::{Deserialize, Serialize};

use crate::auth::{authorize_headers, ApiKeyPolicy, AuthDecision, UNAUTHORIZED_MESSAGE};

/// Error `type` field used by the reference server on a refused request.
pub const AUTH_ERROR_TYPE: &str = "authentication_error";

/// Endpoints that remain reachable without credentials by default.
///
/// The paths are matched after [`normalize_path`], so a trailing slash or a
/// query string (for example `/health?verbose=1`) does not turn an exempt
/// path into a protected one.
pub const DEFAULT_EXEMPT_PATHS: &[&str] = &[
    "/health",
    "/api/health",
    "/metrics",
    "/status",
    "/v1/status",
];

/// The outcome of the pure authorization decision for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthOutcome<'a> {
    /// The path is on the exempt list; no credentials were inspected.
    Exempt,
    /// The request is admitted. `Some(key)` is the matched configured key
    /// (the identity used for per-key admission limits); `None` means the
    /// server has no keys configured.
    Allowed(Option<&'a str>),
    /// At least one key is configured and the request presented no matching
    /// bearer token or `x-api-key`.
    Unauthorized,
}

impl<'a> AuthOutcome<'a> {
    /// Whether the request passes the gate (exempt or authenticated).
    pub fn is_allowed(&self) -> bool {
        !matches!(self, AuthOutcome::Unauthorized)
    }

    /// The matched configured key, when the request authenticated with one.
    pub fn matched_key(&self) -> Option<&'a str> {
        match self {
            AuthOutcome::Allowed(Some(key)) => Some(*key),
            _ => None,
        }
    }
}

/// Normalize a request path the way the reference router does: drop the query
/// string/fragment and trailing slashes (the root path stays `/`).
pub fn normalize_path(path: &str) -> &str {
    let end = path.find(['?', '#']).unwrap_or(path.len());
    let trimmed = path[..end].trim_end_matches('/');
    if trimmed.is_empty() {
        "/"
    } else {
        trimmed
    }
}

/// Whether `path` is one of the configured exempt paths.
pub fn is_exempt<S: AsRef<str>>(path: &str, exempt_paths: &[S]) -> bool {
    let normalized = normalize_path(path);
    exempt_paths
        .iter()
        .any(|exempt| normalize_path(exempt.as_ref()) == normalized)
}

/// Pure authorization decision for one request.
///
/// `keys` are the accepted configured keys (in policy order), `exempt_paths`
/// the paths that skip authentication, and the two header arguments are the
/// raw `Authorization` and `x-api-key` header values (or `None` when absent).
///
/// The header extraction and matching are delegated to
/// [`crate::auth::authorize_headers`], so bearer precedence, whitespace
/// handling, constant-time comparison and duplicate-key behavior all stay in
/// one place.
pub fn decide_request<'a>(
    keys: &'a [String],
    exempt_paths: &[String],
    path: &str,
    authorization: Option<&str>,
    x_api_key: Option<&str>,
) -> AuthOutcome<'a> {
    if is_exempt(path, exempt_paths) {
        return AuthOutcome::Exempt;
    }
    match authorize_headers(keys, authorization, x_api_key) {
        AuthDecision::NoKeyRequired => AuthOutcome::Allowed(None),
        AuthDecision::Authorized(key) => AuthOutcome::Allowed(Some(key)),
        AuthDecision::Unauthorized => AuthOutcome::Unauthorized,
    }
}

/// Authentication state applied to a router: accepted keys, the policies
/// parsed from the `api_keys` config block, and the exempt path list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthState {
    keys: Vec<String>,
    policies: Vec<ApiKeyPolicy>,
    exempt_paths: Vec<String>,
}

impl Default for AuthState {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            policies: Vec::new(),
            exempt_paths: default_exempt_paths(),
        }
    }
}

fn default_exempt_paths() -> Vec<String> {
    DEFAULT_EXEMPT_PATHS
        .iter()
        .map(|path| (*path).to_owned())
        .collect()
}

impl AuthState {
    /// Build state from the validated `api_keys` policies. The accepted keys
    /// are taken from `policy.key` in config order.
    pub fn new<I>(policies: I) -> Self
    where
        I: IntoIterator<Item = ApiKeyPolicy>,
    {
        let policies: Vec<ApiKeyPolicy> = policies.into_iter().collect();
        let keys = policies.iter().map(|policy| policy.key.clone()).collect();
        Self {
            keys,
            policies,
            exempt_paths: default_exempt_paths(),
        }
    }

    /// Build state from bare key strings (no admission-limit metadata).
    pub fn from_keys<I, S>(keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            keys: keys.into_iter().map(Into::into).collect(),
            policies: Vec::new(),
            exempt_paths: default_exempt_paths(),
        }
    }

    /// Replace the exempt path list. Passing an empty list protects every
    /// route, including the default health/metrics/status paths.
    pub fn with_exempt_paths<I, S>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exempt_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// The accepted configured keys, in policy order.
    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    /// The validated API-key policies backing this state.
    pub fn policies(&self) -> &[ApiKeyPolicy] {
        &self.policies
    }

    /// The paths that skip authentication.
    pub fn exempt_paths(&self) -> &[String] {
        &self.exempt_paths
    }

    /// Whether no key is configured (the reference server's keyless mode).
    pub fn is_keyless(&self) -> bool {
        self.keys.is_empty()
    }

    /// Look up the admission policy belonging to a matched key.
    pub fn policy_for(&self, key: &str) -> Option<&ApiKeyPolicy> {
        self.policies.iter().find(|policy| policy.key == key)
    }
}

/// The authenticated key identity attached to admitted requests as an axum
/// extension. `None` means the request was admitted in keyless mode or via an
/// exempt path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedApiKey(pub Option<String>);

/// The `error` member of the refusal envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthErrorBody {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

/// The 401 JSON error envelope returned for missing or invalid credentials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthErrorEnvelope {
    pub error: AuthErrorBody,
}

/// Pure refusal payload matching reference's `_authorized` response.
pub fn auth_error_envelope() -> AuthErrorEnvelope {
    AuthErrorEnvelope {
        error: AuthErrorBody {
            error_type: AUTH_ERROR_TYPE.to_owned(),
            message: UNAUTHORIZED_MESSAGE.to_owned(),
        },
    }
}

/// Build the 401 response with the JSON error envelope.
pub fn unauthorized_response() -> Response {
    (StatusCode::UNAUTHORIZED, Json(auth_error_envelope())).into_response()
}

/// Read a header as text. Valid UTF-8 is used as-is; any other bytes are
/// decoded as Latin-1, matching how the reference HTTP server hands header
/// values to `key_matches` (which re-encodes them to the original wire bytes).
fn header_text(headers: &HeaderMap, name: &str) -> Option<String> {
    let value = headers.get(name)?;
    Some(match value.to_str() {
        Ok(text) => text.to_owned(),
        Err(_) => value.as_bytes().iter().map(|&byte| byte as char).collect(),
    })
}

/// Axum middleware enforcing the API-key gate.
///
/// * Keyless state admits every request.
/// * Exempt paths are always admitted (credentials, if any, are not checked).
/// * Protected paths require a valid bearer token or `x-api-key`; otherwise
///   the middleware short-circuits with a 401 JSON envelope.
///
/// Admitted requests carry [`MatchedApiKey`] in their extensions so handlers
/// can apply per-key admission limits via [`AuthState::policy_for`].
pub async fn auth_middleware(
    State(state): State<AuthState>,
    mut request: Request,
    next: Next,
) -> Response {
    let authorization = header_text(request.headers(), header::AUTHORIZATION.as_str());
    let x_api_key = header_text(request.headers(), "x-api-key");
    match decide_request(
        &state.keys,
        &state.exempt_paths,
        request.uri().path(),
        authorization.as_deref(),
        x_api_key.as_deref(),
    ) {
        AuthOutcome::Exempt => {
            request.extensions_mut().insert(MatchedApiKey(None));
            next.run(request).await
        }
        AuthOutcome::Allowed(key) => {
            request
                .extensions_mut()
                .insert(MatchedApiKey(key.map(str::to_owned)));
            next.run(request).await
        }
        AuthOutcome::Unauthorized => unauthorized_response(),
    }
}

/// Apply [`auth_middleware`] to every route in `router`.
///
/// Equivalent to `router.layer(from_fn_with_state(state, auth_middleware))`.
pub fn with_auth_layer<S>(router: Router<S>, state: AuthState) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router.layer(from_fn_with_state(state, auth_middleware))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::HeaderValue,
        routing::get,
        Extension,
    };
    use serde_json::{json, Value};
    use tower::ServiceExt;

    use crate::auth::parse_api_key_policies;

    fn policy_state(json: &str) -> AuthState {
        let parsed = parse_api_key_policies(json, 4).expect("valid api_keys fixture");
        AuthState::new(parsed.policies)
    }

    fn alpha_state() -> AuthState {
        policy_state(r#"{"alpha": {"name": "alpha-key", "max_concurrent": 2}}"#)
    }

    async fn whoami(Extension(identity): Extension<MatchedApiKey>) -> String {
        identity.0.unwrap_or_else(|| "anonymous".to_owned())
    }

    fn app(state: AuthState) -> Router {
        Router::new()
            .route("/health", get(|| async { "healthy" }))
            .route("/metrics", get(|| async { "metrics" }))
            .route("/status", get(|| async { "status" }))
            .route("/v1/status", get(|| async { "v1-status" }))
            .route("/v1/models", get(|| async { "models" }))
            .route("/whoami", get(whoami))
            .layer(from_fn_with_state(state, auth_middleware))
    }

    async fn get_request(app: Router, path: &str) -> Response {
        app.oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn get_with_header(
        app: Router,
        path: &str,
        name: &'static str,
        value: HeaderValue,
    ) -> Response {
        app.oneshot(
            Request::builder()
                .uri(path)
                .header(name, value)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
    }

    async fn body_json(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn bearer(value: &str) -> HeaderValue {
        HeaderValue::from_str(&format!("Bearer {value}")).unwrap()
    }

    #[test]
    fn normalize_and_exempt_paths() {
        assert_eq!(normalize_path("/health"), "/health");
        assert_eq!(normalize_path("/health/"), "/health");
        assert_eq!(normalize_path("/health?verbose=1"), "/health");
        assert_eq!(normalize_path("/metrics/?x=1"), "/metrics");
        assert_eq!(normalize_path("/"), "/");
        assert_eq!(normalize_path(""), "/");

        let exempt = default_exempt_paths();
        for path in [
            "/health",
            "/health/",
            "/health?verbose=1",
            "/api/health",
            "/metrics",
            "/metrics/",
            "/status",
            "/v1/status",
            "/v1/status/",
        ] {
            assert!(is_exempt(path, &exempt), "path {path} should be exempt");
        }
        for path in [
            "/v1/models",
            "/v1/chat/completions",
            "/metrics/prometheus",
            "/healthz",
            "/api/health/deep",
            "/status/live",
            "/v1/status/extra",
            "/",
        ] {
            assert!(!is_exempt(path, &exempt), "path {path} should be protected");
        }
    }

    #[test]
    fn pure_decision_keyless_server_admits_everything() {
        let state = AuthState::default();
        assert!(state.is_keyless());
        for path in ["/v1/models", "/anything"] {
            let outcome = decide_request(&state.keys, &state.exempt_paths, path, None, None);
            assert_eq!(outcome, AuthOutcome::Allowed(None), "path {path}");
            assert!(outcome.is_allowed());
            assert_eq!(outcome.matched_key(), None);
        }
        assert_eq!(
            decide_request(&state.keys, &state.exempt_paths, "/health", None, None),
            AuthOutcome::Exempt
        );
        assert_eq!(
            decide_request(
                &state.keys,
                &state.exempt_paths,
                "/v1/models",
                Some("junk"),
                Some("junk")
            ),
            AuthOutcome::Allowed(None)
        );
    }

    #[test]
    fn pure_decision_requires_a_matching_key() {
        let state = alpha_state();
        let d =
            |auth, key| decide_request(&state.keys, &state.exempt_paths, "/v1/models", auth, key);
        assert_eq!(d(None, None), AuthOutcome::Unauthorized);
        assert_eq!(d(Some("Bearer wrong"), None), AuthOutcome::Unauthorized);
        assert_eq!(d(None, Some("wrong")), AuthOutcome::Unauthorized);
        assert_eq!(
            d(Some("Bearer alpha"), None),
            AuthOutcome::Allowed(Some("alpha"))
        );
        assert_eq!(d(None, Some("alpha")), AuthOutcome::Allowed(Some("alpha")));
        assert_eq!(
            d(Some("Bearer   alpha  "), None),
            AuthOutcome::Allowed(Some("alpha"))
        );
        assert_eq!(
            d(Some("bEaReR alpha"), None),
            AuthOutcome::Allowed(Some("alpha"))
        );
        // A bearer Authorization suppresses the x-api-key fallback even when
        // the bearer token is wrong or empty.
        assert_eq!(
            d(Some("Bearer wrong"), Some("alpha")),
            AuthOutcome::Unauthorized
        );
        assert_eq!(d(Some("Bearer "), Some("alpha")), AuthOutcome::Unauthorized);
        // A non-bearer Authorization falls back to x-api-key.
        assert_eq!(
            d(Some("Basic whatever"), Some("alpha")),
            AuthOutcome::Allowed(Some("alpha"))
        );
        assert_eq!(
            d(Some("Bearer\talpha"), Some("alpha")),
            AuthOutcome::Allowed(Some("alpha"))
        );
        assert_eq!(state.policy_for("alpha").unwrap().name, "alpha-key");
        assert_eq!(state.policy_for("alpha").unwrap().max_concurrent, Some(2));
        assert!(state.policy_for("alpha").is_some());
        assert!(state.policy_for("missing").is_none());
    }

    #[test]
    fn exempt_paths_win_even_with_bad_credentials_and_do_not_inspect_keys() {
        let state = alpha_state();
        let outcome = decide_request(
            &state.keys,
            &state.exempt_paths,
            "/health",
            Some("Bearer wrong"),
            Some("wrong"),
        );
        assert_eq!(outcome, AuthOutcome::Exempt);
        assert!(outcome.is_allowed());
        assert_eq!(outcome.matched_key(), None);

        let outcome = decide_request(&state.keys, &state.exempt_paths, "/metrics?x=1", None, None);
        assert_eq!(outcome, AuthOutcome::Exempt);
    }

    #[test]
    fn custom_exempt_paths_replace_the_defaults() {
        let state = alpha_state().with_exempt_paths(["/public"]);
        assert_eq!(
            decide_request(&state.keys, &state.exempt_paths, "/public/", None, None),
            AuthOutcome::Exempt
        );
        assert_eq!(
            decide_request(&state.keys, &state.exempt_paths, "/health", None, None),
            AuthOutcome::Unauthorized
        );
        assert_eq!(
            decide_request(&state.keys, &state.exempt_paths, "/v1/models", None, None),
            AuthOutcome::Unauthorized
        );

        let locked = alpha_state().with_exempt_paths(Vec::<String>::new());
        assert_eq!(
            decide_request(&locked.keys, &locked.exempt_paths, "/health", None, None),
            AuthOutcome::Unauthorized
        );
    }

    #[test]
    fn state_from_keys_has_keys_but_no_policy_metadata() {
        let state = AuthState::from_keys(["alpha", "beta"]);
        assert_eq!(state.keys(), ["alpha", "beta"]);
        assert!(state.policies().is_empty());
        assert!(!state.is_keyless());
        assert!(state.policy_for("alpha").is_none());
        assert_eq!(
            decide_request(
                &state.keys,
                &state.exempt_paths,
                "/v1/models",
                None,
                Some("beta")
            ),
            AuthOutcome::Allowed(Some("beta"))
        );
    }

    #[test]
    fn refusal_envelope_matches_the_reference_payload() {
        assert_eq!(
            serde_json::to_string(&auth_error_envelope()).unwrap(),
            r#"{"error":{"type":"authentication_error","message":"missing or wrong API key"}}"#
        );
        assert_eq!(
            serde_json::from_str::<AuthErrorEnvelope>(
                r#"{"error":{"type":"authentication_error","message":"missing or wrong API key"}}"#
            )
            .unwrap(),
            auth_error_envelope()
        );
        assert_eq!(AUTH_ERROR_TYPE, "authentication_error");
        assert_eq!(UNAUTHORIZED_MESSAGE, "missing or wrong API key");
    }

    #[tokio::test]
    async fn middleware_admits_requests_when_no_keys_are_configured() {
        let response = get_request(app(AuthState::default()), "/v1/models").await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], b"models");

        let response = get_request(app(AuthState::default()), "/whoami").await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], b"anonymous");
    }

    #[tokio::test]
    async fn middleware_returns_401_json_for_missing_or_wrong_credentials() {
        let response = get_request(app(alpha_state()), "/v1/models").await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body = body_json(response).await;
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "authentication_error",
                    "message": "missing or wrong API key",
                }
            })
        );

        let response = get_with_header(
            app(alpha_state()),
            "/v1/models",
            "x-api-key",
            HeaderValue::from_static("super-secret-xyz"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let text = body_json(response).await.to_string();
        assert!(
            !text.contains("super-secret-xyz"),
            "refusal must not echo the presented key"
        );

        let response = get_with_header(
            app(alpha_state()),
            "/v1/models",
            "authorization",
            bearer("wrong"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            body_json(response).await,
            json!({
                "error": {
                    "type": "authentication_error",
                    "message": "missing or wrong API key",
                }
            })
        );
    }

    #[tokio::test]
    async fn middleware_accepts_bearer_and_x_api_key() {
        let response = get_with_header(
            app(alpha_state()),
            "/v1/models",
            "authorization",
            bearer("alpha"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], b"models");

        let response = get_with_header(
            app(alpha_state()),
            "/v1/models",
            "x-api-key",
            HeaderValue::from_static("alpha"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);

        // Non-bearer Authorization falls back to x-api-key.
        let response = app(alpha_state())
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Basic whatever")
                    .header("x-api-key", "alpha")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        // The matched key is exposed to handlers as an extension.
        let response = get_with_header(
            app(alpha_state()),
            "/whoami",
            "authorization",
            bearer("alpha"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], b"alpha");

        let response = get_with_header(
            app(alpha_state()),
            "/whoami",
            "authorization",
            HeaderValue::from_static("Bearer "),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn middleware_allows_exempt_paths_without_credentials() {
        for (path, expected) in [
            ("/health", "healthy"),
            ("/health?verbose=1", "healthy"),
            ("/metrics", "metrics"),
            ("/status", "status"),
            ("/v1/status", "v1-status"),
        ] {
            let response = get_request(app(alpha_state()), path).await;
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            assert_eq!(&bytes[..], expected.as_bytes(), "path {path}");
        }

        for path in [
            "/v1/models",
            "/metrics/prometheus",
            "/healthz",
            "/v1/status/extra",
        ] {
            // /metrics/prometheus and /healthz are not registered routes, so
            // the protected gate (401) fires before the 404 fallback.
            let response = get_request(app(alpha_state()), path).await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "path {path}");
        }
    }

    #[tokio::test]
    async fn middleware_uses_configured_exempt_paths() {
        let state = AuthState::from_keys(["alpha"]).with_exempt_paths(["/health"]);
        assert_eq!(
            get_request(app(state.clone()), "/health").await.status(),
            StatusCode::OK
        );
        assert_eq!(
            get_request(app(state), "/metrics").await.status(),
            StatusCode::UNAUTHORIZED
        );
    }

    #[tokio::test]
    async fn with_auth_layer_matches_manual_layer_construction() {
        let router = Router::new()
            .route("/v1/models", get(|| async { "models" }))
            .route("/health", get(|| async { "healthy" }));
        let protected = with_auth_layer(router, alpha_state());

        let response = get_request(protected.clone(), "/v1/models").await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let response = get_with_header(
            protected.clone(),
            "/v1/models",
            "x-api-key",
            HeaderValue::from_static("alpha"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);

        let response = get_request(protected, "/health").await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn middleware_handles_non_ascii_configured_keys_on_the_wire() {
        let state = AuthState::from_keys(["clé"]);
        // Same key sent as UTF-8 bytes and as Latin-1 bytes on the wire.
        for value in [
            HeaderValue::from_bytes("Bearer clé".as_bytes()).unwrap(),
            HeaderValue::from_bytes(b"Bearer cl\xe9").unwrap(),
        ] {
            let response =
                get_with_header(app(state.clone()), "/v1/models", "authorization", value).await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        let response = get_with_header(
            app(state),
            "/v1/models",
            "authorization",
            HeaderValue::from_bytes(b"Bearer cl\xe8").unwrap(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
}
