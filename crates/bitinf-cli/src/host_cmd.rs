//! `bitinf host`: run the desktop host JSON API from the file-backed stores.
//!
//! Modes:
//!
//! * plain host API (`bitinf host`): the offline simulated runtime;
//! * `--serve-port PORT`: also start the `bitinf-serve` `/v1` API; its
//!   `GET /v1/models` is intercepted and rebuilt from the live host snapshot;
//! * `--chat-upstream URL`: forward `/api/chat/stream` to an already running
//!   loopback `bitinf serve`;
//! * `--model PATH --tokenizer-dir DIR`: start the in-process local GGUF
//!   engine (`bitinf_serve::local_serve` equivalent `LocalEngine`), serve it
//!   on `--serve-port` (or an internal ephemeral loopback port) and wire
//!   `/api/chat/stream` to it automatically. The host runtime/status/state
//!   show the local model as loaded.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use bitinf_host::host_api::SetupApp;
use bitinf_host::host_bridge::HostServeBridge;
use bitinf_host::host_local::{inspect_local_model, sha256_hex};
use bitinf_host::host_server::{
    HostEmbeddedStatus, HostRuntimeHooks, HostServer, HostServerOptions,
};
use bitinf_host::host_store::{now_iso8601, RuntimeVariant};
use bitinf_serve::engine_bridge::EngineEvent;
use bitinf_serve::lifecycle_routes::{EngineStatus, LifecycleController, LifecycleError};
use bitinf_serve::server::streaming_bridge::EngineEventStream;
use bitinf_serve::server::AppState;
use clap::Args;

use crate::local_serve::LocalEngine;

/// Arguments for `bitinf host`.
#[derive(Args, Debug, Clone)]
pub struct HostArgs {
    /// Address to bind
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Port for the desktop host JSON API
    #[arg(long, default_value_t = 8090)]
    pub port: u16,
    /// Data directory for state.json, model providers, local models and chats
    /// (default: $legacy_HOME, else ~/.legacy)
    #[arg(long, value_name = "DIR")]
    pub data_dir: Option<PathBuf>,
    /// Models directory reported/listed by the host (default: <data-dir>/models)
    #[arg(long, value_name = "DIR")]
    pub models_dir: Option<PathBuf>,
    /// Also start the bitinf-serve /v1 API on this port (or the local model
    /// service port when used with --model)
    #[arg(long)]
    pub serve_port: Option<u16>,
    /// JSON file with an array of RuntimeVariant entries for the simulated runtime
    #[arg(long, value_name = "PATH")]
    pub library: Option<PathBuf>,
    /// Loopback bitinf serve base URL whose /v1/chat/completions backs
    /// /api/chat/stream (for example http://127.0.0.1:8080)
    #[arg(long, value_name = "URL", conflicts_with = "model")]
    pub chat_upstream: Option<String>,
    /// Local GGUF model file served by the in-process Rust inference engine
    /// (requires --tokenizer-dir)
    #[arg(long, value_name = "PATH", requires = "tokenizer_dir")]
    pub model: Option<PathBuf>,
    /// Tokenizer directory for --model
    #[arg(long, value_name = "DIR", requires = "model")]
    pub tokenizer_dir: Option<PathBuf>,
}

fn default_data_dir() -> PathBuf {
    if let Some(value) = std::env::var_os(crate::a5_common::legacy_env("HOME")) {
        return PathBuf::from(value);
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(format!(".{}", crate::a5_common::legacy_name()));
    }
    PathBuf::from(format!(".{}", crate::a5_common::legacy_name()))
}

fn load_library(path: &PathBuf) -> Result<Vec<RuntimeVariant>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    serde_json::from_str::<Vec<RuntimeVariant>>(&text)
        .map_err(|error| format!("{} is not a RuntimeVariant array: {error}", path.display()))
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Build the runtime-library entry for a local model file. Uses the full
/// metadata inspection when it succeeds and otherwise falls back to a
/// path-hashed id and the file name/size (the local engine itself still
/// validates the GGUF when it starts).
fn local_model_variant(path: &Path) -> Result<RuntimeVariant, String> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|error| format!("could not read local model {}: {error}", path.display()))?;
    let metadata = std::fs::metadata(&canonical)
        .map_err(|error| format!("could not read local model {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a model file", canonical.display()));
    }
    let fallback_id = {
        let hash = sha256_hex(canonical.to_string_lossy().as_bytes());
        format!("local-{}", &hash[..24])
    };
    let preview = inspect_local_model(&canonical.to_string_lossy());
    match preview {
        Ok(preview) => {
            let variant = preview.variant;
            let mut other = BTreeMap::new();
            other.insert(
                "layerCount".to_string(),
                serde_json::json!(variant.layer_count),
            );
            Ok(RuntimeVariant {
                id: variant.id,
                family: variant.family,
                name: variant.name,
                quant: variant.quant,
                label: Some(variant.label),
                disk_gb: variant.disk_gb,
                context_max: variant.context_max as f64,
                kv_kb_per_token: Some(variant.kv_kb_per_token),
                experts: variant.experts as f64,
                installed_at: Some(now_iso8601()),
                state: Some("installed".into()),
                other,
            })
        }
        Err(_) => {
            let name = canonical
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("Local model")
                .to_owned();
            let disk_gb = metadata.len() as f64 / 1024.0_f64.powi(3);
            let mut other = BTreeMap::new();
            other.insert("layerCount".to_string(), serde_json::json!(1));
            Ok(RuntimeVariant {
                id: fallback_id,
                family: "Local models".into(),
                name: name.clone(),
                quant: "GGUF".into(),
                label: Some(format!("{name} · GGUF")),
                disk_gb,
                context_max: 131_072.0,
                kv_kb_per_token: Some(24.0),
                experts: 0.0,
                installed_at: Some(now_iso8601()),
                state: Some("installed".into()),
                other,
            })
        }
    }
}

/// Switchable in-process local GGUF engine. The serve router and the host
/// lifecycle hooks hold this holder rather than a fixed `LocalEngine`, so a
/// host unload/stop drops the engine and a host load/restart starts a fresh
/// one on the same model and tokenizer.
struct EmbeddedEngine {
    model_path: PathBuf,
    tokenizer_dir: PathBuf,
    model_id: String,
    current: Mutex<Option<Arc<LocalEngine>>>,
}

impl EmbeddedEngine {
    fn start(model_path: &Path, tokenizer_dir: &Path, model_id: &str) -> Result<Arc<Self>, String> {
        let engine = LocalEngine::start(model_path, tokenizer_dir)?;
        Ok(Arc::new(Self {
            model_path: model_path.to_path_buf(),
            tokenizer_dir: tokenizer_dir.to_path_buf(),
            model_id: model_id.to_owned(),
            current: Mutex::new(Some(Arc::new(engine))),
        }))
    }

    fn current(&self) -> Option<Arc<LocalEngine>> {
        self.current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn status(&self) -> HostEmbeddedStatus {
        let (loaded, busy, queued) = match self.current() {
            Some(engine) => {
                let status = engine.status();
                (status.loaded, status.busy, status.queued as u32)
            }
            None => (false, false, 0),
        };
        HostEmbeddedStatus {
            loaded,
            busy,
            queued,
            model: Some(self.model_id.clone()),
        }
    }

    fn shutdown(&self) -> Result<(), String> {
        let engine = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        match engine {
            Some(engine) => engine.shutdown(),
            None => Ok(()),
        }
    }

    fn load(&self) -> Result<(), String> {
        if self.status().loaded {
            return Ok(());
        }
        let engine = LocalEngine::start(&self.model_path, &self.tokenizer_dir)?;
        *self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Arc::new(engine));
        Ok(())
    }

    fn unload(&self) -> Result<(), String> {
        let status = self.status();
        if !status.loaded {
            return Ok(());
        }
        if status.busy || status.queued > 0 {
            return Err("a request is running or queued".into());
        }
        self.shutdown()
    }

    fn restart(&self) -> Result<(), String> {
        self.shutdown()?;
        self.load()
    }
}

fn embedded_hooks(engine: Arc<EmbeddedEngine>) -> HostRuntimeHooks {
    let unload_engine = Arc::clone(&engine);
    let unload_all_engine = Arc::clone(&engine);
    let load_engine = Arc::clone(&engine);
    let restart_engine = Arc::clone(&engine);
    let status_engine = Arc::clone(&engine);
    HostRuntimeHooks {
        unload_instance: Some(Arc::new(move |variant_id: &str| {
            if variant_id != unload_engine.model_id {
                return Ok(());
            }
            unload_engine.unload()
        })),
        unload_all: Some(Arc::new(move || unload_all_engine.unload())),
        load_instance: Some(Arc::new(move |variant_id: &str| {
            if variant_id != load_engine.model_id {
                return Ok(());
            }
            load_engine.load()
        })),
        restart: Some(Arc::new(move || restart_engine.restart())),
        status: Some(Arc::new(move || Some(status_engine.status()))),
    }
}

/// `bitinf-serve` lifecycle controller over the switchable embedded engine.
struct SharedLocalLifecycle {
    engine: Arc<EmbeddedEngine>,
}

impl SharedLocalLifecycle {
    fn new(engine: Arc<EmbeddedEngine>) -> Self {
        Self { engine }
    }

    fn check_model(&self, model: Option<&str>) -> Result<(), LifecycleError> {
        match model {
            Some(requested) if requested != self.engine.model_id => {
                Err(LifecycleError::model_not_found(requested))
            }
            _ => Ok(()),
        }
    }

    fn snapshot(&self) -> EngineStatus {
        let status = self.engine.status();
        EngineStatus {
            loaded: status.loaded,
            busy: status.busy,
            queued: status.queued,
            model: Some(self.engine.model_id.clone()),
            engine: Some("bitinf-local".into()),
        }
    }
}

impl LifecycleController for SharedLocalLifecycle {
    fn status(&self) -> Result<EngineStatus, LifecycleError> {
        Ok(self.snapshot())
    }

    fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        self.engine.load().map_err(|error| {
            LifecycleError::internal(format!("local engine could not load: {error}"))
        })?;
        Ok(self.snapshot())
    }

    fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        self.engine.unload().map_err(|error| {
            if error.contains("running or queued") {
                LifecycleError::conflict(error)
            } else {
                LifecycleError::internal(format!("local engine could not unload: {error}"))
            }
        })?;
        Ok(self.snapshot())
    }
}

/// `bitinf-serve` state backed by the switchable in-process local GGUF engine.
fn local_serve_state(engine: Arc<EmbeddedEngine>) -> AppState {
    let provider_engine = Arc::clone(&engine);
    let model_id = engine.model_id.clone();
    AppState::starting_now("bitinf", model_id.clone(), env!("CARGO_PKG_VERSION"))
        .with_models(vec![model_id])
        .with_engine_stream(move |request, cancel| match provider_engine.current() {
            Some(local) => local.complete_stream(request, cancel),
            None => {
                let (events, receiver) = tokio::sync::mpsc::unbounded_channel();
                let _ = events.send(Ok(EngineEvent::Error {
                    message: "The local model is not loaded.".into(),
                    code: Some("model_not_loaded".into()),
                }));
                EngineEventStream::from_receiver(receiver, cancel)
            }
        })
        .with_lifecycle_controller(SharedLocalLifecycle::new(engine))
}

/// Intercept `GET /v1/models` so the serve process reads the host's live model
/// list on every request instead of its startup snapshot. Every other serve
/// route falls through to the `bitinf-serve` router.
async fn live_models(
    State((host, created)): State<(HostServer, u64)>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() == Method::GET && request.uri().path() == "/v1/models" {
        return match host.bridge_snapshot() {
            Ok(snapshot) => {
                axum::Json(snapshot.openai_models_payload_with_created(created)).into_response()
            }
            Err(error) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({
                    "error": {"message": error.to_string(), "type": "server_error"}
                })),
            )
                .into_response(),
        };
    }
    next.run(request).await
}

/// Run `bitinf host`. Errors map to exit code 2 with a readable message.
pub fn run(args: HostArgs) -> ExitCode {
    match host(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bitinf: {message}");
            ExitCode::from(2)
        }
    }
}

fn host(args: HostArgs) -> Result<(), String> {
    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let models_dir = args
        .models_dir
        .clone()
        .unwrap_or_else(|| data_dir.join("models"));
    let setup_app = SetupApp {
        version: env!("CARGO_PKG_VERSION").to_string(),
        models_dir: models_dir.to_string_lossy().into_owned(),
        data_dir: data_dir.to_string_lossy().into_owned(),
        models_dir_notice: String::new(),
    };
    let serving_port = args.serve_port.unwrap_or(8080);
    let mut options = HostServerOptions::new(&data_dir)
        .with_setup_app(setup_app)
        .with_serving(&args.host, serving_port);
    if let Some(library) = &args.library {
        let hardware = options.runtime_hardware.clone();
        options = options.with_runtime(hardware, load_library(library)?);
    }
    if let Some(upstream) = &args.chat_upstream {
        options = options.with_chat_upstream(upstream.clone());
    }
    let local_model = match (&args.model, &args.tokenizer_dir) {
        (Some(model), Some(tokenizer_dir)) => {
            let variant = local_model_variant(model)?;
            let engine =
                EmbeddedEngine::start(model, tokenizer_dir, &variant.id).map_err(|error| {
                    format!("could not start local model {}: {error}", model.display())
                })?;
            options = options.with_runtime_hooks(embedded_hooks(Arc::clone(&engine)));
            Some((engine, variant))
        }
        _ => None,
    };
    let server = HostServer::with_options(options).map_err(|error| {
        format!(
            "could not open host stores in {}: {error}",
            data_dir.display()
        )
    })?;
    if let Some((engine, variant)) = &local_model {
        if let Err(error) = server.register_local_model_loaded(variant.clone()) {
            let _ = engine.shutdown();
            return Err(format!(
                "could not register the local model in the host: {error}"
            ));
        }
    }
    let started = unix_secs();
    let serve_target: Option<(String, axum::Router)> =
        if let Some((engine, _variant)) = &local_model {
            let state = local_serve_state(Arc::clone(engine));
            let router = bitinf_serve::server::router(state).layer(
                axum::middleware::from_fn_with_state((server.clone(), started), live_models),
            );
            let addr = match args.serve_port {
                Some(port) => format!("127.0.0.1:{port}"),
                None => "127.0.0.1:0".into(),
            };
            Some((addr, router))
        } else if args.serve_port.is_some() {
            let snapshot = HostServeBridge::new(server.clone())
                .serve_snapshot()
                .map_err(|error| format!("could not build the serve bridge: {error}"))?;
            let state = AppState::starting_now(
                "bitinf",
                snapshot.default_model(),
                env!("CARGO_PKG_VERSION"),
            )
            .with_models(snapshot.model_ids());
            let router = bitinf_serve::server::router(state).layer(
                axum::middleware::from_fn_with_state((server.clone(), started), live_models),
            );
            Some((
                format!("{}:{}", args.host, args.serve_port.unwrap_or(8080)),
                router,
            ))
        } else {
            None
        };
    let has_local_model = local_model.is_some();
    let runtime = tokio::runtime::Runtime::new()
        .map_err(|error| format!("could not start runtime: {error}"))?;
    let host_addr = format!("{}:{}", args.host, args.port);
    let exit = runtime.block_on(async move {
        let host_listener = tokio::net::TcpListener::bind(&host_addr)
            .await
            .map_err(|error| format!("could not bind http://{host_addr}: {error}"))?;
        eprintln!("bitinf: host API on http://{host_addr}");
        let bound_serve = match serve_target {
            Some((serve_addr, serve_router)) => {
                let serve_listener = tokio::net::TcpListener::bind(&serve_addr)
                    .await
                    .map_err(|error| format!("could not bind http://{serve_addr}: {error}"))?;
                let local_addr = serve_listener
                    .local_addr()
                    .map_err(|error| format!("could not read serve address: {error}"))?;
                if has_local_model {
                    let base = format!("http://127.0.0.1:{}", local_addr.port());
                    server
                        .set_chat_upstream(Some(base.clone()))
                        .map_err(|error| format!("could not wire the chat stream: {error}"))?;
                    server
                        .set_serving_port(local_addr.port())
                        .map_err(|error| format!("could not update the serving port: {error}"))?;
                    eprintln!("bitinf: local model service on {base}");
                }
                eprintln!("bitinf: serve API on http://{local_addr}");
                Some((serve_listener, serve_router))
            }
            None => None,
        };
        match bound_serve {
            Some((serve_listener, serve_router)) => {
                tokio::select! {
                    result = async {
                        tokio::try_join!(
                            server.serve(host_listener),
                            axum::serve(serve_listener, serve_router)
                        )
                    } => result
                        .map(|_| ())
                        .map_err(|error| format!("server error: {error}")),
                    _ = tokio::signal::ctrl_c() => {
                        eprintln!("bitinf: shutdown requested");
                        Ok(())
                    }
                }
            }
            None => {
                tokio::select! {
                    result = server.serve(host_listener) => result
                        .map_err(|error| format!("server error: {error}")),
                    _ = tokio::signal::ctrl_c() => {
                        eprintln!("bitinf: shutdown requested");
                        Ok(())
                    }
                }
            }
        }
    });
    let shutdown = match &local_model {
        Some((engine, _)) => engine
            .shutdown()
            .map_err(|error| format!("local engine shutdown failed: {error}")),
        None => Ok(()),
    };
    match (exit, shutdown) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Err(exit), Err(shutdown)) => Err(format!("{exit}; {shutdown}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn parses_host_defaults() {
        let cli = crate::Cli::try_parse_from(["bitinf", "host"]).expect("parse host defaults");
        let crate::Command::Host(args) = cli.command.expect("host subcommand") else {
            panic!("expected host subcommand");
        };
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8090);
        assert!(args.data_dir.is_none());
        assert!(args.models_dir.is_none());
        assert!(args.serve_port.is_none());
        assert!(args.library.is_none());
        assert!(args.model.is_none());
        assert!(args.tokenizer_dir.is_none());
        assert!(args.chat_upstream.is_none());
    }

    #[test]
    fn parses_host_flags() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "host",
            "--host",
            "127.0.0.1",
            "--port",
            "9090",
            "--data-dir",
            "/tmp/host-data",
            "--models-dir",
            "/tmp/models",
            "--serve-port",
            "9091",
            "--library",
            "/tmp/library.json",
            "--chat-upstream",
            "http://127.0.0.1:8080",
        ])
        .expect("parse host flags");
        let crate::Command::Host(args) = cli.command.expect("host subcommand") else {
            panic!("expected host subcommand");
        };
        assert_eq!(args.port, 9090);
        assert_eq!(
            args.data_dir.as_deref(),
            Some(std::path::Path::new("/tmp/host-data"))
        );
        assert_eq!(
            args.models_dir.as_deref(),
            Some(std::path::Path::new("/tmp/models"))
        );
        assert_eq!(args.serve_port, Some(9091));
        assert_eq!(
            args.library.as_deref(),
            Some(std::path::Path::new("/tmp/library.json"))
        );
        assert_eq!(args.chat_upstream.as_deref(), Some("http://127.0.0.1:8080"));
    }

    #[test]
    fn parses_host_model_and_rejects_half_configuration() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "host",
            "--model",
            "/tmp/tiny.gguf",
            "--tokenizer-dir",
            "/tmp/tokenizer",
        ])
        .expect("parse host model flags");
        let crate::Command::Host(args) = cli.command.expect("host subcommand") else {
            panic!("expected host subcommand");
        };
        assert_eq!(
            args.model.as_deref(),
            Some(std::path::Path::new("/tmp/tiny.gguf"))
        );
        assert_eq!(
            args.tokenizer_dir.as_deref(),
            Some(std::path::Path::new("/tmp/tokenizer"))
        );
        assert!(
            crate::Cli::try_parse_from(["bitinf", "host", "--model", "/tmp/tiny.gguf"]).is_err()
        );
        assert!(crate::Cli::try_parse_from([
            "bitinf",
            "host",
            "--tokenizer-dir",
            "/tmp/tokenizer"
        ])
        .is_err());
        assert!(crate::Cli::try_parse_from([
            "bitinf",
            "host",
            "--model",
            "/tmp/tiny.gguf",
            "--tokenizer-dir",
            "/tmp/tokenizer",
            "--chat-upstream",
            "http://127.0.0.1:8080"
        ])
        .is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn host_model_streams_real_local_engine_frames() {
        use bitinf_host::host_upstream::post_json;
        use std::time::Duration;

        let fixture = crate::local_serve::test_fixture::TinyModel::new_advancing("host-live");
        let data_dir = fixture.dir.join("host-data");
        let models_dir = fixture.dir.join("host-models");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();
        let variant = local_model_variant(&fixture.gguf_path).unwrap();
        let setup_app = SetupApp {
            version: "test".into(),
            models_dir: models_dir.to_string_lossy().into_owned(),
            data_dir: data_dir.to_string_lossy().into_owned(),
            models_dir_notice: String::new(),
        };
        let engine =
            EmbeddedEngine::start(&fixture.gguf_path, &fixture.tokenizer_dir, &variant.id).unwrap();
        let server = HostServer::with_options(
            HostServerOptions::new(&data_dir)
                .with_setup_app(setup_app)
                .with_runtime_hooks(embedded_hooks(Arc::clone(&engine))),
        )
        .unwrap();
        server.register_local_model_loaded(variant.clone()).unwrap();
        let state = local_serve_state(Arc::clone(&engine));
        let serve_router = bitinf_serve::server::router(state);
        let serve_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let serve_port = serve_listener.local_addr().unwrap().port();
        let serve_task = tokio::spawn(async move {
            let _ = axum::serve(serve_listener, serve_router).await;
        });
        server
            .set_chat_upstream(Some(format!("http://127.0.0.1:{serve_port}")))
            .unwrap();
        let host_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host_port = host_listener.local_addr().unwrap().port();
        let host_server = server.clone();
        let host_task = tokio::spawn(async move {
            let _ = host_server.serve(host_listener).await;
        });

        let base = format!("http://127.0.0.1:{host_port}");
        let base_for_first_stream = base.clone();
        let response = tokio::task::spawn_blocking(move || {
            post_json(
                &base_for_first_stream,
                "/api/chat/stream",
                &serde_json::json!({"sessionId": "live", "message": "hello"}),
                Duration::from_secs(30),
            )
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status, 200, "{:?}", response);
        assert!(response
            .content_type
            .as_deref()
            .unwrap_or("")
            .starts_with("text/event-stream"));
        let text = String::from_utf8(response.body).unwrap();
        assert!(text.contains("\"type\":\"start\""), "{text}");
        assert!(text.contains("\"type\":\"delta\""), "{text}");
        assert!(text.contains("\"text\":\"x\""), "{text}");
        assert!(text.contains("\"type\":\"done\""), "{text}");
        assert!(text.contains("\"usageSource\":\"reported\""), "{text}");
        assert!(text.contains("\"tokensOut\":5"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        // The host runtime/bridge shows the local model as the loaded default.
        let snapshot = server.bridge_snapshot().unwrap();
        assert_eq!(snapshot.default_model(), variant.id);
        let model = snapshot
            .models
            .iter()
            .find(|model| model.id == variant.id)
            .unwrap();
        assert!(model.loaded);
        assert!(model.default);
        assert_eq!(model.state, "loaded");
        assert_eq!(snapshot.state_loaded.as_deref(), Some(variant.id.as_str()));

        // Host stop reaches the embedded engine and clears host state.
        let base_for_stop = base.clone();
        let stop = tokio::task::spawn_blocking(move || {
            post_json(
                &base_for_stop,
                "/api/engine/stop",
                &serde_json::json!({}),
                Duration::from_secs(30),
            )
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(stop.status, 200, "{:?}", stop);
        let stop_body: serde_json::Value = serde_json::from_slice(&stop.body).unwrap();
        assert_eq!(stop_body["status"], "stopped");
        assert!(!engine.status().loaded);
        let stopped = server.bridge_snapshot().unwrap();
        let model = stopped
            .models
            .iter()
            .find(|model| model.id == variant.id)
            .unwrap();
        assert!(!model.loaded);
        assert!(!model.default);
        assert_eq!(stopped.state_loaded, None);

        // Host restart starts a fresh LocalEngine and re-attaches the variant.
        let base_for_restart = base.clone();
        let restart = tokio::task::spawn_blocking(move || {
            post_json(
                &base_for_restart,
                "/api/engine/restart",
                &serde_json::json!({}),
                Duration::from_secs(30),
            )
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(restart.status, 200, "{:?}", restart);
        let restart_body: serde_json::Value = serde_json::from_slice(&restart.body).unwrap();
        assert_eq!(restart_body["variantId"], variant.id);
        assert!(engine.status().loaded);
        let restarted = server.bridge_snapshot().unwrap();
        let model = restarted
            .models
            .iter()
            .find(|model| model.id == variant.id)
            .unwrap();
        assert!(model.loaded);
        assert!(model.default);
        assert_eq!(restarted.state_loaded.as_deref(), Some(variant.id.as_str()));

        // The restarted engine really serves tokens again through the host.
        let base_for_stream = base.clone();
        let response = tokio::task::spawn_blocking(move || {
            post_json(
                &base_for_stream,
                "/api/chat/stream",
                &serde_json::json!({"sessionId": "live-2", "message": "hello"}),
                Duration::from_secs(30),
            )
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status, 200);
        let text = String::from_utf8(response.body).unwrap();
        assert!(text.contains("\"text\":\"x\""), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");

        let base_for_final_stop = base.clone();
        let stop = tokio::task::spawn_blocking(move || {
            post_json(
                &base_for_final_stop,
                "/api/engine/stop",
                &serde_json::json!({}),
                Duration::from_secs(30),
            )
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(stop.status, 200);
        assert!(!engine.status().loaded);

        host_task.abort();
        serve_task.abort();
        engine.shutdown().unwrap();
    }
}
