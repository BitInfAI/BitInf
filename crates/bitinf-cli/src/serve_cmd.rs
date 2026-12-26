//! `bitinf serve`: HTTP server with an optional real engine.
//!
//! Without engine flags the server keeps the scaffold behavior
//! (`POST /v1/chat/completions` answers 503). Two engine sources are
//! available, both requiring `--tokenizer-dir`:
//!
//! * `--config PATH`: an upstream run-config JSON loaded through
//!   `EngineService::from_json_path`; the started `EngineWorker` is attached
//!   with `AppState::with_engine_worker`.
//! * `--model PATH`: a local GGUF model served in-process by the worker thread
//!   in [`crate::local_serve`]; its streaming provider is attached with
//!   `AppState::with_engine_stream`.
//!
//! In both modes a matching lifecycle controller is attached with
//! `AppState::with_lifecycle_controller` for the model load/unload/status
//! routes. The engine is shut down when the server exits (error or Ctrl-C).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bitinf_serve::engine_service::{EngineService, EngineServiceError, EngineWorker};
use bitinf_serve::lifecycle_routes::{EngineStatus, LifecycleController, LifecycleError};
use bitinf_serve::server::{serve_with_state, AppState};
use clap::Args;

use crate::local_serve::{LocalEngine, LocalLifecycle};

const SERVICE_NAME: &str = "bitinf";
const SERVICE_MODEL: &str = "unknown";
const SERVICE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Arguments for `bitinf serve`.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Address to bind
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Port to bind
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    #[arg(
        long,
        help = crate::legacy_tokens::SERVE_CONFIG_HELP,
        value_name = "PATH",
        requires = "tokenizer_dir",
        conflicts_with = "model"
    )]
    pub config: Option<PathBuf>,
    /// Local GGUF model file served by the in-process engine (requires --tokenizer-dir; conflicts with --config)
    #[arg(
        long,
        value_name = "PATH",
        requires = "tokenizer_dir",
        conflicts_with = "config"
    )]
    pub model: Option<PathBuf>,
    /// Pack directory for a packed local model (optional; auto-detected near --model when omitted)
    #[arg(long, value_name = "DIR", requires = "model")]
    pub pack: Option<PathBuf>,
    /// Tokenizer directory for --config or --model
    #[arg(long, value_name = "PATH")]
    pub tokenizer_dir: Option<PathBuf>,
}

/// Engine selected by the CLI flags.
enum EngineHandle {
    /// Upstream run config served by an external engine process.
    Config(Arc<EngineWorker>),
    /// Local GGUF model served in-process.
    Local(Arc<LocalEngine>),
}

/// Run `bitinf serve`. Errors map to exit code 2 with a readable message.
pub fn run(args: ServeArgs) -> ExitCode {
    match serve(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bitinf: {message}");
            ExitCode::from(2)
        }
    }
}

/// Start the selected engine when its paths are given.
///
/// Returns `Ok(None)` for the default 503 scaffold when neither `--config` nor
/// `--model` is provided. A bare `--tokenizer-dir` is rejected.
fn setup_engine(args: &ServeArgs) -> Result<Option<EngineHandle>, String> {
    let tokenizer_dir = args.tokenizer_dir.as_deref();
    match (args.config.as_deref(), args.model.as_deref()) {
        (Some(config), None) => {
            let Some(tokenizer_dir) = tokenizer_dir else {
                return Err("--config requires --tokenizer-dir PATH".to_string());
            };
            let service =
                EngineService::from_json_path(config, tokenizer_dir).map_err(|error| {
                    format!("could not load engine config {}: {error}", config.display())
                })?;
            let worker = service.spawn_worker().map_err(|error| {
                format!("could not start engine from {}: {error}", config.display())
            })?;
            Ok(Some(EngineHandle::Config(Arc::new(worker))))
        }
        (None, Some(model)) => {
            let Some(tokenizer_dir) = tokenizer_dir else {
                return Err("--model requires --tokenizer-dir DIR".to_string());
            };
            let engine = LocalEngine::start_with_pack(model, tokenizer_dir, args.pack.as_deref())?;
            Ok(Some(EngineHandle::Local(Arc::new(engine))))
        }
        (None, None) => {
            if tokenizer_dir.is_some() {
                return Err("--tokenizer-dir requires --config PATH or --model PATH".to_string());
            }
            Ok(None)
        }
        (Some(_), Some(_)) => Err("--config and --model are mutually exclusive".to_string()),
    }
}

/// Lifecycle controller backed by the worker `bitinf serve` owns.
///
/// `EngineWorker::spawn` starts the engine and waits for `READY`, so the model
/// is loaded from the moment the state is built and `load` for that model is
/// an idempotent success. `unload` stops the worker through
/// `EngineWorker::shutdown`; the current worker API cannot start a replacement
/// engine in place, so a later `load` reports a typed conflict instead of
/// pretending the model came back. The worker exposes no busy/queue or
/// engine-identity introspection, so `busy` is false, `queued` is 0 and
/// `engine` is `None`.
struct WorkerLifecycle {
    worker: Arc<EngineWorker>,
    model: String,
    loaded: AtomicBool,
}

impl WorkerLifecycle {
    fn check_model(&self, model: Option<&str>) -> Result<(), LifecycleError> {
        match model {
            Some(requested) if requested != self.model => {
                Err(LifecycleError::model_not_found(requested))
            }
            _ => Ok(()),
        }
    }

    fn snapshot(&self) -> EngineStatus {
        EngineStatus {
            loaded: self.loaded.load(Ordering::SeqCst),
            busy: false,
            queued: 0,
            model: Some(self.model.clone()),
            engine: None,
        }
    }
}

impl LifecycleController for WorkerLifecycle {
    fn status(&self) -> Result<EngineStatus, LifecycleError> {
        Ok(self.snapshot())
    }

    fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        if self.loaded.load(Ordering::SeqCst) {
            return Ok(self.snapshot());
        }
        Err(LifecycleError::conflict(
            "engine worker was stopped by unload and cannot be started again in place; restart bitinf serve",
        ))
    }

    fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        if !self.loaded.load(Ordering::SeqCst) {
            return Ok(self.snapshot());
        }
        match self.worker.shutdown() {
            Ok(()) | Err(EngineServiceError::WorkerClosed) => {
                self.loaded.store(false, Ordering::SeqCst);
                Ok(self.snapshot())
            }
            Err(error) => Err(LifecycleError::internal(format!(
                "engine worker could not unload: {error}"
            ))),
        }
    }
}

/// Derive the served model id for a local `--model` path from its file stem.
fn local_model_name(model: Option<&Path>) -> String {
    model
        .and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| SERVICE_MODEL.to_owned())
}

/// Model id advertised by `/health`, `/api/engine/status` and `/v1/models`.
fn served_model_name(args: &ServeArgs) -> String {
    if args.model.is_some() {
        local_model_name(args.model.as_deref())
    } else {
        SERVICE_MODEL.to_owned()
    }
}

/// Build the server state, attaching the engine provider and lifecycle
/// controller when an engine exists. Without an engine the state keeps the
/// 503 chat/lifecycle scaffold.
fn server_state(engine: Option<&EngineHandle>, model: &str) -> AppState {
    let state = AppState::starting_now(SERVICE_NAME, model, SERVICE_VERSION);
    let registry =
        bitinf_serve::mcp::registry_from_env().or_else(bitinf_serve::mcp::registry_from_http_env);
    let state = match registry {
        Some(registry) => state.with_tool_registry(registry),
        None => state,
    };
    match engine {
        Some(EngineHandle::Config(worker)) => {
            let lifecycle = WorkerLifecycle {
                worker: Arc::clone(worker),
                model: model.to_owned(),
                loaded: AtomicBool::new(true),
            };
            state
                .with_engine_worker(Arc::clone(worker))
                .with_lifecycle_controller(lifecycle)
        }
        Some(EngineHandle::Local(engine)) => {
            let provider_engine = Arc::clone(engine);
            state
                .with_engine_stream(move |request, cancel| {
                    provider_engine.complete_stream(request, cancel)
                })
                .with_lifecycle_controller(LocalLifecycle::new(
                    Arc::clone(engine),
                    model.to_owned(),
                ))
        }
        None => state,
    }
}

fn serve(args: ServeArgs) -> Result<(), String> {
    let engine = setup_engine(&args)?;
    let runtime = tokio::runtime::Runtime::new()
        .map_err(|error| format!("could not start runtime: {error}"))?;
    let addr = format!("{}:{}", args.host, args.port);
    let model_name = served_model_name(&args);
    let state = server_state(engine.as_ref(), &model_name);

    let server_result = runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .map_err(|error| format!("could not bind http://{addr}: {error}"))?;
        eprintln!("bitinf: serving on http://{addr}");
        tokio::select! {
            result = serve_with_state(listener, state) => {
                result.map_err(|error| format!("server error: {error}"))
            }
            _ = tokio::signal::ctrl_c() => {
                eprintln!("bitinf: shutdown requested");
                Ok(())
            }
        }
    });

    // Always stop the engine worker after the server future ends, whether it
    // failed, returned, or was interrupted by Ctrl-C.
    let shutdown_result = match engine {
        // `unload` stops the worker on purpose; a server exit after that has
        // nothing left to stop.
        Some(EngineHandle::Config(worker)) => match worker.shutdown() {
            Ok(()) | Err(EngineServiceError::WorkerClosed) => Ok(()),
            Err(error) => Err(format!("engine shutdown failed: {error}")),
        },
        Some(EngineHandle::Local(engine)) => engine
            .shutdown()
            .map_err(|error| format!("local engine shutdown failed: {error}")),
        None => Ok(()),
    };

    match (server_result, shutdown_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(server), Ok(())) => Err(server),
        (Ok(()), Err(shutdown)) => Err(shutdown),
        (Err(server), Err(shutdown)) => Err(format!("{server}; {shutdown}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitinf_serve::engine_bridge::{EngineEvent, EngineRequest};
    use bitinf_serve::engine_service::CancellationToken;
    use clap::Parser;

    const FAKE_ENGINE: &str = r#"#!/usr/bin/env python3
import sys

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

emit("INFO model=fake depth=2")
emit("READY 4096 stop hold")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    fields = line.split()
    command = fields[0]
    if command == "GEN":
        for token in ("0", "1", "2", "2", "3"):
            emit("T " + token)
        emit("DONE 5 5 1.0 2.0 stop")
    elif command == "PING":
        emit("INFO pong=1")
    elif command == "QUIT":
        break
"#;

    const CRASH_ENGINE: &str = r#"#!/usr/bin/env python3
import sys
sys.stderr.write("fake engine could not load fixture\n")
sys.stderr.flush()
sys.exit(3)
"#;

    fn serve_args(config: Option<PathBuf>, tokenizer_dir: Option<PathBuf>) -> ServeArgs {
        ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 8080,
            config,
            model: None,
            pack: None,
            tokenizer_dir,
        }
    }

    #[test]
    fn parses_serve_defaults() {
        let cli = crate::Cli::try_parse_from(["bitinf", "serve"]).expect("parse serve defaults");
        let crate::Command::Serve(args) = cli.command.expect("serve subcommand") else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8080);
        assert!(args.config.is_none());
        assert!(args.model.is_none());
        assert!(args.tokenizer_dir.is_none());
    }

    #[test]
    fn parses_serve_config_and_tokenizer_flags() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--config",
            "/tmp/run.json",
            "--tokenizer-dir",
            "/tmp/tokenizer",
        ])
        .expect("parse serve flags");
        let crate::Command::Serve(args) = cli.command.expect("serve subcommand") else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.host, "0.0.0.0");
        assert_eq!(args.port, 9090);
        assert_eq!(args.config.as_deref(), Some(Path::new("/tmp/run.json")));
        assert_eq!(
            args.tokenizer_dir.as_deref(),
            Some(Path::new("/tmp/tokenizer"))
        );
    }

    #[test]
    fn parses_serve_pack_flag() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "serve",
            "--model",
            "/tmp/tiny.gguf",
            "--tokenizer-dir",
            "/tmp/tokenizer",
            "--pack",
            "/tmp/tiny-pack",
        ])
        .expect("parse pack flags");
        let crate::Command::Serve(args) = cli.command.expect("serve subcommand") else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.pack.as_deref(), Some(Path::new("/tmp/tiny-pack")));
    }

    #[test]
    fn parses_serve_model_and_tokenizer_flags() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "serve",
            "--model",
            "/tmp/tiny.gguf",
            "--tokenizer-dir",
            "/tmp/tokenizer",
        ])
        .expect("parse model flags");
        let crate::Command::Serve(args) = cli.command.expect("serve subcommand") else {
            panic!("expected serve subcommand");
        };
        assert_eq!(args.model.as_deref(), Some(Path::new("/tmp/tiny.gguf")));
        assert!(args.config.is_none());
        assert_eq!(
            args.tokenizer_dir.as_deref(),
            Some(Path::new("/tmp/tokenizer"))
        );
    }

    #[test]
    fn rejects_half_configured_engine_flags() {
        assert!(
            crate::Cli::try_parse_from(["bitinf", "serve", "--config", "/tmp/run.json"]).is_err()
        );
        assert!(
            crate::Cli::try_parse_from(["bitinf", "serve", "--model", "/tmp/tiny.gguf"]).is_err()
        );
        assert!(crate::Cli::try_parse_from([
            "bitinf",
            "serve",
            "--config",
            "/tmp/run.json",
            "--model",
            "/tmp/tiny.gguf",
            "--tokenizer-dir",
            "/tmp/tokenizer",
        ])
        .is_err());
        // A bare --tokenizer-dir parses; setup_engine reports the readable error.
        let cli =
            crate::Cli::try_parse_from(["bitinf", "serve", "--tokenizer-dir", "/tmp/tokenizer"])
                .expect("parse bare tokenizer dir");
        let crate::Command::Serve(args) = cli.command.expect("serve subcommand") else {
            panic!("expected serve subcommand");
        };
        let error = setup_engine(&args)
            .err()
            .expect("bare tokenizer dir is rejected");
        assert!(
            error.contains("--tokenizer-dir requires --config PATH or --model PATH"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn default_state_keeps_503_scaffold() {
        let worker = setup_engine(&serve_args(None, None)).expect("no engine is not an error");
        assert!(worker.is_none());
        let state = server_state(None, SERVICE_MODEL);
        assert!(state.engine_events.is_none());
        assert!(state.engine_stream.is_none());
        assert!(state.lifecycle.is_none());
    }

    struct Fixture {
        dir: PathBuf,
        config_path: PathBuf,
        tokenizer_dir: PathBuf,
    }

    impl Fixture {
        #[cfg(unix)]
        fn new(engine_source: &str) -> Self {
            use std::os::unix::fs::PermissionsExt;

            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir()
                .join(format!("bitinf-serve-cmd-{}-{unique}", std::process::id()));
            fs::create_dir_all(&dir).expect("create fixture dir");

            let engine_path = dir.join("fake_engine.py");
            fs::write(&engine_path, engine_source).expect("write fake engine");
            let mut permissions = fs::metadata(&engine_path)
                .expect("fake engine metadata")
                .permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(&engine_path, permissions).expect("make fake engine executable");

            let tokenizer_dir = dir.join("tokenizer");
            fs::create_dir_all(&tokenizer_dir).expect("create tokenizer dir");
            // One GPT-2 byte token per character: "hello" -> [0, 1, 2, 2, 3].
            let vocab = serde_json::json!({
                "h": 0,
                "e": 1,
                "l": 2,
                "o": 3,
                "Ã": 4,
                "©": 5
            });
            fs::write(
                tokenizer_dir.join("vocab.json"),
                serde_json::to_string(&vocab).expect("serialize vocab"),
            )
            .expect("write vocab");
            fs::write(tokenizer_dir.join("merges.txt"), "").expect("write merges");
            fs::write(
                tokenizer_dir.join("token_type.json"),
                serde_json::to_string(&vec![0_i64; 6]).expect("serialize token types"),
            )
            .expect("write token types");

            let config = serde_json::json!({
                "exe": engine_path.to_string_lossy(),
                "tokenizer": tokenizer_dir.to_string_lossy(),
                "args": []
            });
            let config_path = dir.join("run.json");
            fs::write(
                &config_path,
                serde_json::to_string(&config).expect("serialize config"),
            )
            .expect("write config");

            Self {
                dir,
                config_path,
                tokenizer_dir,
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn attaches_fake_engine_worker_stream_and_shuts_worker_down() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let args = serve_args(
            Some(fixture.config_path.clone()),
            Some(fixture.tokenizer_dir.clone()),
        );

        let handle = setup_engine(&args)
            .expect("load fake engine config")
            .expect("worker");
        let EngineHandle::Config(worker) = &handle else {
            panic!("expected config engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        // The streaming path and lifecycle controller are attached; the legacy
        // sync provider stays empty.
        assert!(state.engine_events.is_none());
        assert!(state.lifecycle.is_some());
        let provider = state
            .engine_stream
            .as_ref()
            .expect("streaming provider attached");

        let request = EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        };
        let mut stream = provider(request, CancellationToken::new());
        let mut events = Vec::new();
        while let Some(item) = stream.recv().await {
            events.push(item.expect("streamed event"));
        }

        let text: String = events
            .iter()
            .filter_map(|event| match event {
                EngineEvent::Token { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hello");
        assert!(matches!(
            events.last(),
            Some(EngineEvent::Done {
                finish,
                completion_tokens: 5,
                ..
            }) if finish == "stop"
        ));

        worker.shutdown().expect("shutdown worker");
        // The worker thread and its engine are gone; nothing is left running.
        assert!(worker.shutdown().is_err());
    }

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &'static str,
        path: &'static str,
        body: &'static str,
    ) -> (u16, serde_json::Value) {
        let (status, raw) = tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            use std::net::TcpStream;
            use std::time::Duration;

            let mut stream = TcpStream::connect(addr).expect("connect to server");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("read timeout");
            let request = format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(request.as_bytes())
                .expect("write request");
            let mut response = String::new();
            stream.read_to_string(&mut response).expect("read response");
            let (head, payload) = response
                .split_once("\r\n\r\n")
                .unwrap_or_else(|| panic!("malformed HTTP response: {response:?}"));
            let status = head
                .split_whitespace()
                .nth(1)
                .expect("status code")
                .parse::<u16>()
                .expect("numeric status");
            (status, payload.to_owned())
        })
        .await
        .expect("http client task");
        let json = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("response is not JSON ({error}): {raw:?}"));
        (status, json)
    }

    async fn http_raw(
        addr: std::net::SocketAddr,
        method: &'static str,
        path: &'static str,
        body: String,
    ) -> (u16, String, String) {
        let (status, content_type, payload) = tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            use std::net::TcpStream;
            use std::time::Duration;

            let mut stream = TcpStream::connect(addr).expect("connect to server");
            stream
                .set_read_timeout(Some(Duration::from_secs(300)))
                .expect("read timeout");
            let request = format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(request.as_bytes())
                .expect("write request");
            let mut response = String::new();
            stream.read_to_string(&mut response).expect("read response");
            let (head, payload) = response
                .split_once("\r\n\r\n")
                .unwrap_or_else(|| panic!("malformed HTTP response: {response:?}"));
            let status = head
                .split_whitespace()
                .nth(1)
                .expect("status code")
                .parse::<u16>()
                .expect("numeric status");
            let content_type = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-type")
                        .then(|| value.trim().to_ascii_lowercase())
                })
                .unwrap_or_default();
            (status, content_type, payload.to_owned())
        })
        .await
        .expect("http client task");
        (status, content_type, payload)
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lifecycle_routes_load_unload_and_status_with_fake_engine() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let args = serve_args(
            Some(fixture.config_path.clone()),
            Some(fixture.tokenizer_dir.clone()),
        );
        let handle = setup_engine(&args)
            .expect("load fake engine config")
            .expect("worker");
        let EngineHandle::Config(worker) = &handle else {
            panic!("expected config engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        assert!(state.lifecycle.is_some());
        assert!(state.engine_stream.is_some());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        // Status before any lifecycle call: the worker started READY.
        let (status, body) = http_json(addr, "GET", "/v1/engine/status", "").await;
        assert_eq!(status, 200, "status body: {body}");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["busy"], false);
        assert_eq!(body["queued"], 0);
        assert_eq!(body["model"], SERVICE_MODEL);

        // Loading the served model while the worker is up is idempotent.
        let (status, body) = http_json(addr, "POST", "/v1/models/load", "{}").await;
        assert_eq!(status, 200, "load body: {body}");
        assert_eq!(body["status"], "loaded");
        assert_eq!(body["loaded"], true);

        // A different model is rejected with the typed 404.
        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/models/load",
            r#"{"model":"not-the-served-model"}"#,
        )
        .await;
        assert_eq!(status, 404, "mismatch body: {body}");
        assert_eq!(body["error"]["code"], "model_not_found");

        // Unload stops the worker and status reflects it.
        let (status, body) = http_json(addr, "POST", "/v1/models/unload", "{}").await;
        assert_eq!(status, 200, "unload body: {body}");
        assert_eq!(body["status"], "unloaded");
        assert_eq!(body["loaded"], false);

        let (status, body) = http_json(addr, "GET", "/api/engine/status", "").await;
        assert_eq!(status, 200, "status body: {body}");
        assert_eq!(body["loaded"], false);

        // Unloading again is idempotent.
        let (status, body) = http_json(addr, "POST", "/v1/models/unload", "").await;
        assert_eq!(status, 200, "second unload body: {body}");
        assert_eq!(body["status"], "unloaded");

        // A stopped worker cannot be restarted in place: typed 409 conflict.
        let (status, body) = http_json(addr, "POST", "/v1/models/load", "{}").await;
        assert_eq!(status, 409, "load after unload body: {body}");
        assert_eq!(body["error"]["type"], "model_busy");

        server.abort();
        let _ = server.await;
        // The worker already stopped on unload; a second shutdown reports closed.
        assert!(worker.shutdown().is_err());
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn local_model_serves_chat_and_lifecycle_routes() {
        let fixture = crate::local_serve::test_fixture::TinyModel::new("serve");
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 8080,
            config: None,
            model: Some(fixture.gguf_path.clone()),
            tokenizer_dir: Some(fixture.tokenizer_dir.clone()),
            pack: None,
        };
        let handle = setup_engine(&args)
            .expect("start local engine")
            .expect("engine");
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        assert!(state.engine_stream.is_some());
        assert!(state.engine_events.is_none());
        assert!(state.lifecycle.is_some());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let (status, body) = http_json(addr, "GET", "/v1/engine/status", "").await;
        assert_eq!(status, 200, "status body: {body}");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["busy"], false);
        assert_eq!(body["engine"], "bitinf-local");

        // ChatML fallback prompt is tokenized by the fixture tokenizer and the
        // tiny greedy model emits the "o" token three times.
        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"unknown","messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#,
        )
        .await;
        assert_eq!(status, 200, "chat body: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "ooo");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["completion_tokens"], 3);

        let (status, body) = http_json(addr, "POST", "/v1/models/unload", "{}").await;
        assert_eq!(status, 200, "unload body: {body}");
        assert_eq!(body["status"], "unloaded");
        assert_eq!(body["loaded"], false);

        let (status, body) = http_json(addr, "GET", "/v1/engine/status", "").await;
        assert_eq!(status, 200, "status body: {body}");
        assert_eq!(body["loaded"], false);

        let (status, body) = http_json(addr, "POST", "/v1/models/load", "{}").await;
        assert_eq!(status, 409, "load after unload body: {body}");
        assert_eq!(body["error"]["type"], "model_busy");

        server.abort();
        let _ = server.await;
        assert!(engine.shutdown().is_ok());
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn local_model_serves_anthropic_and_responses_dialects() {
        let fixture = crate::local_serve::test_fixture::TinyModel::new("dialects");
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 8080,
            config: None,
            model: Some(fixture.gguf_path.clone()),
            tokenizer_dir: Some(fixture.tokenizer_dir.clone()),
            pack: None,
        };
        let handle = setup_engine(&args)
            .expect("start local engine")
            .expect("engine");
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"unknown","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
        )
        .await;
        assert_eq!(status, 200, "chat body: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "oo");

        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/messages",
            r#"{"model":"unknown","max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(status, 200, "anthropic body: {body}");
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["content"][0]["text"], "oo");

        let (status, body) = http_json(
            addr,
            "POST",
            "/v1/responses",
            r#"{"model":"unknown","input":"hi","max_output_tokens":2}"#,
        )
        .await;
        assert_eq!(status, 200, "responses body: {body}");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(body["output"][0]["content"][0]["text"], "oo");

        server.abort();
        let _ = server.await;
        assert!(engine.shutdown().is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF and tokenizer files"]
    async fn live_local_model_serves_chat_anthropic_and_responses_json_and_sse() {
        let model_path = PathBuf::from(std::env::var("BITINF_REAL_MODEL").unwrap_or_else(|_| {
            "/tmp/bitinf-real-model/qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string()
        }));
        let tokenizer_dir = PathBuf::from(
            std::env::var("BITINF_REAL_TOKENIZER")
                .unwrap_or_else(|_| "/tmp/bitinf-real-model/tokenizer".to_string()),
        );
        if !model_path.is_file() {
            eprintln!(
                "skipping live serve test: model file not present at {}",
                model_path.display()
            );
            return;
        }
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 0,
            config: None,
            model: Some(model_path.clone()),
            tokenizer_dir: Some(tokenizer_dir.clone()),
            pack: None,
        };
        let load_started = std::time::Instant::now();
        let handle = setup_engine(&args)
            .expect("start real local engine")
            .expect("engine");
        eprintln!("serve load: {} ms", load_started.elapsed().as_millis());
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let user = "What is 2+2? Answer in one short sentence.";

        // OpenAI chat JSON.
        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 24,
            "temperature": 0,
            "stream": false
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        let chat_json: serde_json::Value =
            serde_json::from_str(&raw).unwrap_or_else(|error| panic!("chat json: {error}: {raw}"));
        eprintln!(
            "chat json: status={status} content_type={content_type} elapsed_ms={} body={raw}",
            started.elapsed().as_millis()
        );
        assert_eq!(status, 200);
        assert_eq!(
            chat_json["choices"][0]["message"]["content"],
            "2+2 equals 4."
        );
        assert_eq!(chat_json["choices"][0]["finish_reason"], "stop");
        assert_eq!(chat_json["usage"]["prompt_tokens"], 42);
        assert_eq!(chat_json["usage"]["completion_tokens"], 7);

        // OpenAI chat SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 24,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        eprintln!(
            "chat sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("data: [DONE]"), "{raw}");
        assert!(raw.contains("\"finish_reason\":\"stop\""), "{raw}");
        let mut content = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(data).expect("chat sse json");
            if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
                content.push_str(delta);
            }
        }
        assert_eq!(content, "2+2 equals 4.");

        // Anthropic Messages JSON.
        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 24,
            "temperature": 0,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        let anthropic_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("anthropic json: {error}: {raw}"));
        eprintln!(
            "anthropic json: status={status} content_type={content_type} elapsed_ms={} body={raw}",
            started.elapsed().as_millis()
        );
        assert_eq!(status, 200);
        assert_eq!(anthropic_json["content"][0]["type"], "text");
        assert_eq!(anthropic_json["content"][0]["text"], "2+2 equals 4.");

        // Anthropic Messages SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 24,
            "temperature": 0,
            "stream": true,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        eprintln!(
            "anthropic sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("event: message_stop"), "{raw}");
        let mut content = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "content_block_delta" {
                if let Some(delta) = value["delta"]["text"].as_str() {
                    content.push_str(delta);
                }
            }
        }
        assert_eq!(content, "2+2 equals 4.");

        // OpenAI Responses JSON.
        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 24,
            "temperature": 0
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        let responses_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("responses json: {error}: {raw}"));
        eprintln!(
            "responses json: status={status} content_type={content_type} elapsed_ms={} body={raw}",
            started.elapsed().as_millis()
        );
        assert_eq!(status, 200);
        assert_eq!(
            responses_json["output"][0]["content"][0]["type"],
            "output_text"
        );
        assert_eq!(
            responses_json["output"][0]["content"][0]["text"],
            "2+2 equals 4."
        );

        // OpenAI Responses SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 24,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        eprintln!(
            "responses sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("response.completed"), "{raw}");
        let mut content = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "response.output_text.delta" {
                if let Some(delta) = value["delta"].as_str() {
                    content.push_str(delta);
                }
            }
        }
        assert_eq!(content, "2+2 equals 4.");

        // Long-ish chat prompt (>= 512 tokens) through the HTTP stack.
        let tokenizer =
            bitinf_control::tokenizer::Tokenizer::from_dir(&tokenizer_dir).expect("tokenizer");
        let mut long_user = String::new();
        let long_ids = loop {
            long_user.push_str("The quick brown fox jumps over the lazy dog. ");
            let ids = tokenizer.encode(&long_user, false).expect("encode long");
            if ids.len() >= 520 {
                break ids;
            }
        };
        assert!(long_ids.len() >= 512);
        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": long_user}],
            "max_tokens": 2,
            "temperature": 0,
            "stream": false
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, _, raw) = http_raw(addr, "POST", "/v1/chat/completions", body).await;
        let long_json: serde_json::Value =
            serde_json::from_str(&raw).unwrap_or_else(|error| panic!("long json: {error}: {raw}"));
        eprintln!(
            "long chat json: status={status} prompt_tokens={} completion_tokens={} elapsed_ms={}",
            long_json["usage"]["prompt_tokens"],
            long_json["usage"]["completion_tokens"],
            started.elapsed().as_millis()
        );
        assert_eq!(status, 200);
        assert!(long_json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 512);
        assert_eq!(long_json["usage"]["completion_tokens"], 2);

        server.abort();
        let _ = server.await;
        assert!(engine.shutdown().is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires the local Qwen3-0.6B Q8_0 GGUF and tokenizer files"]
    async fn live_local_model_serves_qwen3_thinking_chat_anthropic_and_responses_json_and_sse() {
        let model_path =
            PathBuf::from(std::env::var("BITINF_QWEN3_MODEL").unwrap_or_else(|_| {
                "/tmp/bitinf-real-model-qwen3/Qwen3-0.6B-Q8_0.gguf".to_string()
            }));
        let tokenizer_dir = PathBuf::from(
            std::env::var("BITINF_QWEN3_TOKENIZER")
                .unwrap_or_else(|_| "/tmp/bitinf-real-model-qwen3/tokenizer".to_string()),
        );
        if !model_path.is_file() {
            eprintln!(
                "skipping live Qwen3 serve test: model not present at {}",
                model_path.display()
            );
            return;
        }
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 0,
            config: None,
            model: Some(model_path),
            tokenizer_dir: Some(tokenizer_dir),
            pack: None,
        };
        let load_started = std::time::Instant::now();
        let handle = setup_engine(&args)
            .expect("start Qwen3 local engine")
            .expect("engine");
        eprintln!(
            "qwen3 serve load: {} ms",
            load_started.elapsed().as_millis()
        );
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let user = "What is 2+2? Answer in one short sentence.";

        // OpenAI chat JSON (Qwen3 template defaults to thinking enabled).
        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": false
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        let chat_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("qwen3 chat json: {error}: {raw}"));
        eprintln!(
            "qwen3 chat json: status={status} content_type={content_type} elapsed_ms={} usage={} content={:?}",
            started.elapsed().as_millis(),
            chat_json["usage"],
            chat_json["choices"][0]["message"]["content"]
        );
        assert_eq!(status, 200);
        let content = chat_json["choices"][0]["message"]["content"]
            .as_str()
            .expect("chat content string")
            .to_string();
        assert!(!content.is_empty());
        assert!(
            content.contains("<think>"),
            "Qwen3 default template should be thinking mode: {content:?}"
        );
        assert_eq!(chat_json["choices"][0]["finish_reason"], "length");
        assert_eq!(chat_json["usage"]["completion_tokens"], 16);

        // OpenAI chat SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        eprintln!(
            "qwen3 chat sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("data: [DONE]"), "{raw}");
        let mut sse_content = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let value: serde_json::Value = serde_json::from_str(data).expect("qwen3 chat sse json");
            if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
                sse_content.push_str(delta);
            }
        }
        assert_eq!(sse_content, content);

        // Anthropic Messages JSON.
        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 16,
            "temperature": 0,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        let anthropic_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("qwen3 anthropic json: {error}: {raw}"));
        eprintln!(
            "qwen3 anthropic json: status={status} content_type={content_type} elapsed_ms={} content={:?}",
            started.elapsed().as_millis(),
            anthropic_json["content"][0]["text"]
        );
        assert_eq!(status, 200);
        assert_eq!(anthropic_json["content"][0]["text"], content);

        // Anthropic Messages SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 16,
            "temperature": 0,
            "stream": true,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        eprintln!(
            "qwen3 anthropic sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("event: message_stop"), "{raw}");
        let mut content_anthropic = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "content_block_delta" {
                if let Some(delta) = value["delta"]["text"].as_str() {
                    content_anthropic.push_str(delta);
                }
            }
        }
        assert_eq!(content_anthropic, content);

        // OpenAI Responses JSON.
        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 16,
            "temperature": 0
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        let responses_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("qwen3 responses json: {error}: {raw}"));
        eprintln!(
            "qwen3 responses json: status={status} content_type={content_type} elapsed_ms={} text={:?}",
            started.elapsed().as_millis(),
            responses_json["output"][0]["content"][0]["text"]
        );
        assert_eq!(status, 200);
        assert_eq!(responses_json["output"][0]["content"][0]["text"], content);

        // OpenAI Responses SSE.
        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 16,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        eprintln!(
            "qwen3 responses sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        // Qwen3 finishes this short thinking turn on max_output_tokens, so the
        // Responses dialect emits response.incomplete; a completed turn emits
        // response.completed.
        assert!(
            raw.contains("response.completed") || raw.contains("response.incomplete"),
            "{raw}"
        );
        let mut content_responses = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "response.output_text.delta" {
                if let Some(delta) = value["delta"].as_str() {
                    content_responses.push_str(delta);
                }
            }
        }
        assert_eq!(content_responses, content);

        server.abort();
        let _ = server.await;
        assert!(engine.shutdown().is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires the local SmolLM2-135M-Instruct Q4_K_M GGUF and tokenizer files"]
    async fn live_local_model_serves_smollm2_chat_anthropic_and_responses_json_and_sse() {
        let model_path =
            PathBuf::from(std::env::var("BITINF_SMOLLM2_MODEL").unwrap_or_else(|_| {
                "/tmp/bitinf-real-model-smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf".to_string()
            }));
        let tokenizer_dir = PathBuf::from(
            std::env::var("BITINF_SMOLLM2_TOKENIZER")
                .unwrap_or_else(|_| "/tmp/bitinf-real-model-smollm2/tokenizer".to_string()),
        );
        if !model_path.is_file() {
            eprintln!(
                "skipping live SmolLM2 serve test: model not present at {}",
                model_path.display()
            );
            return;
        }
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 0,
            config: None,
            model: Some(model_path),
            tokenizer_dir: Some(tokenizer_dir),
            pack: None,
        };
        let load_started = std::time::Instant::now();
        let handle = setup_engine(&args)
            .expect("start SmolLM2 local engine")
            .expect("engine");
        eprintln!(
            "smollm2 serve load: {} ms",
            load_started.elapsed().as_millis()
        );
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        let state = server_state(Some(&handle), SERVICE_MODEL);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let user = "What is 2+2? Answer in one short sentence.";

        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 24,
            "temperature": 0,
            "stream": false
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        let chat_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("smollm2 chat json: {error}: {raw}"));
        eprintln!(
            "smollm2 chat json: status={status} content_type={content_type} elapsed_ms={} body={raw}",
            started.elapsed().as_millis()
        );
        assert_eq!(status, 200);
        assert_eq!(
            chat_json["choices"][0]["message"]["content"],
            "The answer is 4."
        );
        assert_eq!(chat_json["choices"][0]["finish_reason"], "stop");
        assert_eq!(chat_json["usage"]["prompt_tokens"], 43);
        assert_eq!(chat_json["usage"]["completion_tokens"], 6);

        let body = serde_json::json!({
            "model": "unknown",
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 24,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) =
            http_raw(addr, "POST", "/v1/chat/completions", body).await;
        eprintln!(
            "smollm2 chat sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("data: [DONE]"), "{raw}");
        let mut sse_content = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let value: serde_json::Value =
                serde_json::from_str(data).expect("smollm2 chat sse json");
            if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
                sse_content.push_str(delta);
            }
        }
        assert_eq!(sse_content, "The answer is 4.");

        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 24,
            "temperature": 0,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        let anthropic_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("smollm2 anthropic json: {error}: {raw}"));
        eprintln!(
            "smollm2 anthropic json: status={status} content_type={content_type} elapsed_ms={} content={:?}",
            started.elapsed().as_millis(),
            anthropic_json["content"][0]["text"]
        );
        assert_eq!(status, 200);
        assert_eq!(anthropic_json["content"][0]["text"], "The answer is 4.");

        let body = serde_json::json!({
            "model": "unknown",
            "max_tokens": 24,
            "temperature": 0,
            "stream": true,
            "messages": [{"role": "user", "content": user}]
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/messages", body).await;
        eprintln!(
            "smollm2 anthropic sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("event: message_stop"), "{raw}");
        let mut content_anthropic = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "content_block_delta" {
                if let Some(delta) = value["delta"]["text"].as_str() {
                    content_anthropic.push_str(delta);
                }
            }
        }
        assert_eq!(content_anthropic, "The answer is 4.");

        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 24,
            "temperature": 0
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        let responses_json: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("smollm2 responses json: {error}: {raw}"));
        eprintln!(
            "smollm2 responses json: status={status} content_type={content_type} elapsed_ms={} text={:?}",
            started.elapsed().as_millis(),
            responses_json["output"][0]["content"][0]["text"]
        );
        assert_eq!(status, 200);
        assert_eq!(
            responses_json["output"][0]["content"][0]["text"],
            "The answer is 4."
        );

        let body = serde_json::json!({
            "model": "unknown",
            "input": user,
            "max_output_tokens": 24,
            "temperature": 0,
            "stream": true
        })
        .to_string();
        let started = std::time::Instant::now();
        let (status, content_type, raw) = http_raw(addr, "POST", "/v1/responses", body).await;
        eprintln!(
            "smollm2 responses sse: status={status} content_type={content_type} elapsed_ms={} bytes={}",
            started.elapsed().as_millis(),
            raw.len()
        );
        assert_eq!(status, 200);
        assert!(content_type.contains("text/event-stream"), "{content_type}");
        assert!(raw.contains("response.completed"), "{raw}");
        let mut content_responses = String::new();
        for line in raw.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            if value["type"] == "response.output_text.delta" {
                if let Some(delta) = value["delta"].as_str() {
                    content_responses.push_str(delta);
                }
            }
        }
        assert_eq!(content_responses, "The answer is 4.");

        server.abort();
        let _ = server.await;
        assert!(engine.shutdown().is_ok());
    }

    #[test]
    fn reports_missing_config_file() {
        let fixture_dir =
            std::env::temp_dir().join(format!("bitinf-serve-cmd-missing-{}", std::process::id()));
        let args = serve_args(
            Some(fixture_dir.join("does-not-exist.json")),
            Some(fixture_dir.join("tokenizer")),
        );
        let error = setup_engine(&args)
            .err()
            .expect("missing config is an error");
        assert!(
            error.contains("could not load engine config") && error.contains("run config"),
            "unexpected error: {error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reports_bad_tokenizer_dir() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let args = serve_args(
            Some(fixture.config_path.clone()),
            Some(fixture.dir.join("missing-tokenizer")),
        );
        let error = setup_engine(&args)
            .err()
            .expect("bad tokenizer is an error");
        assert!(
            error.contains("could not load engine config") && error.contains("tokenizer"),
            "unexpected error: {error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reports_engine_start_failure() {
        let fixture = Fixture::new(CRASH_ENGINE);
        let args = serve_args(
            Some(fixture.config_path.clone()),
            Some(fixture.tokenizer_dir.clone()),
        );
        let error = setup_engine(&args).err().expect("crash is an error");
        assert!(
            error.contains("could not start engine from")
                && error.contains("fake engine could not load fixture"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn local_serve_reports_model_name_and_accepts_local_and_legacy_completion_models() {
        let fixture = crate::local_serve::test_fixture::TinyModel::new("served-model-name");
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 0,
            config: None,
            model: Some(fixture.gguf_path.clone()),
            pack: None,
            tokenizer_dir: Some(fixture.tokenizer_dir.clone()),
        };
        let handle = setup_engine(&args)
            .expect("start local engine")
            .expect("engine");
        let model_name = served_model_name(&args);
        assert_eq!(model_name, "tiny");
        let state = server_state(Some(&handle), &model_name);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener addr");
        let server = tokio::spawn(async move { serve_with_state(listener, state).await });

        let (status, body) = http_json(addr, "GET", "/health", "").await;
        assert_eq!(status, 200, "health body: {body}");
        assert_eq!(body["model"], model_name);
        let (status, body) = http_json(addr, "GET", "/api/engine/status", "").await;
        assert_eq!(status, 200, "engine status body: {body}");
        assert_eq!(body["model"], model_name);

        for completion_body in [
            r#"{"model":"tiny","prompt":"hi","n_predict":1}"#,
            r#"{"model":"hy4-flash","prompt":"hi","n_predict":1}"#,
        ] {
            let (status, body) = http_json(addr, "POST", "/completion", completion_body).await;
            assert_eq!(status, 200, "completion body: {body}");
        }
        let (status, body) = http_json(
            addr,
            "POST",
            "/completion",
            r#"{"model":"other","prompt":"hi","n_predict":1}"#,
        )
        .await;
        assert_eq!(status, 404, "unknown model body: {body}");

        server.abort();
        let _ = server.await;
        let EngineHandle::Local(engine) = &handle else {
            panic!("expected local engine");
        };
        assert!(engine.shutdown().is_ok());
    }
}
