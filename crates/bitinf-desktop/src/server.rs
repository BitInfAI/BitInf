//! Local HTTP server lifecycle for the desktop shell.
//!
//! Two local modes are supported:
//!
//! * [`LocalServer::start_embedded`] runs `bitinf-serve`'s axum router in a
//!   background thread on a loopback listener. The router serves the embedded
//!   reference Web UI (plus the API scaffold) in-process; no `bitinf` binary is
//!   needed. A oneshot channel asks `axum::serve` to shut down gracefully and
//!   dropping the guard joins the server thread.
//! * [`LocalServer::spawn_bitinf`] starts `bitinf serve --model ... --tokenizer-dir
//!   ...` as a child process for engine-backed chat, waits for `/health`, and
//!   kills/reaps the child when the guard is dropped.
//!
//! Health probes intentionally use a tiny blocking HTTP/1.1 GET over
//! `std::net::TcpStream`: the target is always a loopback HTTP server, and
//! avoiding a TLS/HTTP client dependency keeps the shell's startup path small.

use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use axum::{http::header, response::IntoResponse, routing::get, Router};
use bitinf_serve::server::{router as serve_router, AppState};
use tokio::sync::oneshot;

/// How long the embedded server may take to accept connections.
pub const EMBEDDED_READY_TIMEOUT: Duration = Duration::from_secs(15);
/// How long a spawned `bitinf serve` may take to answer `/health` (model load
/// and engine startup can take a while).
pub const SPAWN_READY_TIMEOUT: Duration = Duration::from_secs(120);

/// Environment variable naming the `bitinf` executable for `--model` mode.
pub const BITINF_BIN_ENV: &str = "BITINF_BIN";

const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_millis(300);
const PROBE_IO_TIMEOUT: Duration = Duration::from_secs(2);

/// Minimal HTTP response returned by [`http_get`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

/// Guard for the local server owned by the shell. Dropping it stops the
/// in-process server or kills/reaps the spawned `bitinf serve`.
pub struct LocalServer {
    kind: ServerKind,
    url: String,
}

enum ServerKind {
    Embedded {
        shutdown: Option<oneshot::Sender<()>>,
        thread: Option<JoinHandle<()>>,
        addr: SocketAddr,
    },
    Child {
        child: Option<Child>,
        addr: SocketAddr,
    },
}

impl LocalServer {
    /// Start the in-process `bitinf-serve` router on `addr`. Port 0 lets the
    /// OS choose a free port; the actual address is reflected in
    /// [`LocalServer::url`].
    pub fn start_embedded(addr: SocketAddr) -> Result<Self, String> {
        if !addr.ip().is_loopback() {
            return Err(format!(
                "embedded server refuses non-loopback bind address {addr}"
            ));
        }
        let std_listener = TcpListener::bind(addr)
            .map_err(|error| format!("could not bind http://{addr}: {error}"))?;
        std_listener
            .set_nonblocking(true)
            .map_err(|error| format!("could not set listener nonblocking: {error}"))?;

        let (ready_tx, ready_rx) = mpsc::channel::<Result<SocketAddr, String>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let thread = thread::Builder::new()
            .name("bitinf-desktop-server".to_owned())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!(
                            "could not start local server runtime: {error}"
                        )));
                        return;
                    }
                };
                runtime.block_on(async move {
                    let listener = match tokio::net::TcpListener::from_std(std_listener) {
                        Ok(listener) => listener,
                        Err(error) => {
                            let _ = ready_tx
                                .send(Err(format!("could not adopt the local listener: {error}")));
                            return;
                        }
                    };
                    let local_addr = match listener.local_addr() {
                        Ok(addr) => addr,
                        Err(error) => {
                            let _ = ready_tx.send(Err(format!(
                                "could not read local listener address: {error}"
                            )));
                            return;
                        }
                    };
                    if ready_tx.send(Ok(local_addr)).is_err() {
                        return;
                    }
                    let app = serve_router(AppState::default()).merge(desktop_routes());
                    let result = axum::serve(listener, app)
                        .with_graceful_shutdown(async move {
                            let _ = shutdown_rx.await;
                        })
                        .await;
                    if let Err(error) = result {
                        eprintln!("bitinf-desktop: local server error: {error}");
                    }
                });
            })
            .map_err(|error| format!("could not start local server thread: {error}"))?;

        let actual_addr = ready_rx
            .recv()
            .map_err(|_| "local server thread stopped before reporting its address".to_owned())??;
        Ok(Self {
            kind: ServerKind::Embedded {
                shutdown: Some(shutdown_tx),
                thread: Some(thread),
                addr: actual_addr,
            },
            url: url_for_addr(actual_addr),
        })
    }

    /// Start `bitinf serve` for a local model. The child inherits stdout and
    /// stderr so engine logs remain visible in the terminal.
    pub fn spawn_bitinf(
        binary: &Path,
        addr: SocketAddr,
        model: &Path,
        tokenizer: &Path,
    ) -> Result<Self, String> {
        if !addr.ip().is_loopback() {
            return Err(format!(
                "spawned server refuses non-loopback bind address {addr}"
            ));
        }
        if !model.is_file() {
            return Err(format!("model file not found: {}", model.display()));
        }
        if !tokenizer.is_dir() {
            return Err(format!(
                "tokenizer directory not found: {}",
                tokenizer.display()
            ));
        }
        let port = if addr.port() == 0 {
            pick_free_port(addr.ip())?
        } else {
            addr.port()
        };
        let actual_addr = SocketAddr::new(addr.ip(), port);

        let child = Command::new(binary)
            .arg("serve")
            .arg("--host")
            .arg(addr.ip().to_string())
            .arg("--port")
            .arg(port.to_string())
            .arg("--model")
            .arg(model)
            .arg("--tokenizer-dir")
            .arg(tokenizer)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("could not start `{} serve`: {error}", binary.display()))?;

        Ok(Self {
            kind: ServerKind::Child {
                child: Some(child),
                addr: actual_addr,
            },
            url: url_for_addr(actual_addr),
        })
    }

    /// The origin the WebView should open.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Loopback address the local server listens on.
    pub fn addr(&self) -> SocketAddr {
        match &self.kind {
            ServerKind::Embedded { addr, .. } | ServerKind::Child { addr, .. } => *addr,
        }
    }

    /// Wait until `/health` answers 200. A spawned child that exits early is
    /// reported immediately instead of waiting out the timeout.
    pub fn wait_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let addr = self.addr();
        let deadline = Instant::now() + timeout;
        loop {
            if let ServerKind::Child {
                child: Some(child), ..
            } = &mut self.kind
            {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        return Err(format!(
                            "bitinf serve exited before becoming ready ({status})"
                        ));
                    }
                    Ok(None) => {}
                    Err(error) => {
                        return Err(format!("could not poll bitinf serve: {error}"));
                    }
                }
            }
            if let Ok(response) = http_get(addr, "/health") {
                if response.status == 200 {
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {}s waiting for http://{addr}/health",
                    timeout.as_secs()
                ));
            }
            thread::sleep(Duration::from_millis(75));
        }
    }
}

impl Drop for LocalServer {
    fn drop(&mut self) {
        match &mut self.kind {
            ServerKind::Embedded {
                shutdown, thread, ..
            } => {
                if let Some(shutdown) = shutdown.take() {
                    let _ = shutdown.send(());
                }
                if let Some(thread) = thread.take() {
                    let _ = thread.join();
                }
            }
            ServerKind::Child { child, .. } => {
                if let Some(mut child) = child.take() {
                    stop_child(&mut child);
                }
            }
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
}

/// Stop a spawned `bitinf serve`. On Unix, send SIGINT first so its own
/// Ctrl+C handler can shut the engine down gracefully, then fall back to
/// `Child::kill` after a grace period. Other platforms use `Child::kill`.
fn stop_child(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    {
        const SIGINT: i32 = 2;
        // SAFETY: `kill(2)` is called with the pid of our own live child and
        // SIGINT; the return value is only checked for success.
        let sent = unsafe { kill(child.id() as i32, SIGINT) } == 0;
        if sent {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => thread::sleep(Duration::from_millis(50)),
                    Err(_) => break,
                }
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Find the `bitinf` executable for `--model` mode: explicit flag, then
/// `BITINF_BIN`, then a sibling of this executable, then `PATH`.
pub fn resolve_bitinf(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return validate_binary(path);
    }
    if let Some(value) = std::env::var_os(BITINF_BIN_ENV) {
        if !value.is_empty() {
            return validate_binary(Path::new(&value));
        }
    }

    let names: &[&str] = if cfg!(windows) {
        &["bitinf.exe", "bitinf"]
    } else {
        &["bitinf"]
    };

    if let Ok(current) = std::env::current_exe() {
        if let Some(dir) = current.parent() {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(format!(
        "could not find the `bitinf` executable for --model; pass --server-bin PATH or set {BITINF_BIN_ENV}"
    ))
}

fn validate_binary(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        Ok(path.to_path_buf())
    } else {
        Err(format!(
            "bitinf executable not found or not a file: {}",
            path.display()
        ))
    }
}

/// Reserve a currently free loopback port. This is only used for `--model`
/// mode (the child needs a concrete port) and for `--check --model` reporting.
pub fn pick_free_port(host: IpAddr) -> Result<u16, String> {
    let listener = TcpListener::bind(SocketAddr::new(host, 0))
        .map_err(|error| format!("could not pick a free port on {host}: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("could not read free port address: {error}"))?
        .port();
    Ok(port)
}

/// Build the loopback origin URL for a server address.
pub fn url_for_addr(addr: SocketAddr) -> String {
    format!("http://{addr}/")
}

/// Desktop-only metadata route added to the embedded server.
fn desktop_routes() -> Router {
    Router::new().route("/api/desktop/version", get(desktop_version))
}

async fn desktop_version() -> impl IntoResponse {
    let body = format!(
        "{{\"app\":\"bitinf-desktop\",\"version\":\"{}\",\"web_ui_assets\":{}}}",
        env!("CARGO_PKG_VERSION"),
        bitinf_serve::web_ui::EMBEDDED_ASSETS.len()
    );
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
}

/// Perform a small blocking HTTP/1.1 GET against a loopback server.
pub fn http_get(addr: SocketAddr, path: &str) -> Result<HttpResponse, String> {
    if !path.starts_with('/') || path.contains(['\r', '\n']) {
        return Err(format!("invalid local probe path {path:?}"));
    }
    let mut stream = TcpStream::connect_timeout(&addr, PROBE_CONNECT_TIMEOUT)
        .map_err(|error| format!("connect to http://{addr}: {error}"))?;
    let _ = stream.set_read_timeout(Some(PROBE_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PROBE_IO_TIMEOUT));
    let request =
        format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: */*\r\nConnection: close\r\n\r\n");
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("write probe request: {error}"))?;
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|error| format!("read probe response: {error}"))?;

    let text = String::from_utf8_lossy(&bytes);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "probe response has no header terminator".to_owned())?;
    let status_line = head
        .lines()
        .next()
        .ok_or_else(|| "probe response has no status line".to_owned())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("probe status line is malformed: {status_line:?}"))?
        .parse::<u16>()
        .map_err(|error| format!("probe status code is malformed: {error}"))?;
    Ok(HttpResponse {
        status,
        body: body.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn loopback(port: u16) -> SocketAddr {
        SocketAddr::new(IpAddr::from([127, 0, 0, 1]), port)
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitinf-desktop-test-{label}-{}-{}",
                std::process::id(),
                TEMP_COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn embedded_server_serves_web_ui_health_and_shuts_down_on_drop() {
        let mut server = LocalServer::start_embedded(loopback(0)).expect("start embedded server");
        server
            .wait_ready(Duration::from_secs(5))
            .expect("embedded server ready");
        let addr = server.addr();
        assert_ne!(addr.port(), 0);
        assert!(server.url().starts_with("http://127.0.0.1:"));

        let index = http_get(addr, "/").expect("GET /");
        assert_eq!(index.status, 200);
        assert!(
            index.body.contains("web/app.js"),
            "index should be the embedded reference web page"
        );

        let health = http_get(addr, "/health").expect("GET /health");
        assert_eq!(health.status, 200);
        assert!(health.body.contains("\"status\":\"ok\""), "{}", health.body);

        let app = http_get(addr, "/web/app.js").expect("GET /web/app.js");
        assert_eq!(app.status, 200);
        assert!(app.body.contains("fetch("));

        let version = http_get(addr, "/api/desktop/version").expect("GET desktop version");
        assert_eq!(version.status, 200);
        assert!(
            version.body.contains("\"app\":\"bitinf-desktop\""),
            "{}",
            version.body
        );
        assert!(
            version
                .body
                .contains(&format!("\"version\":\"{}\"", env!("CARGO_PKG_VERSION"))),
            "{}",
            version.body
        );
        assert!(
            version.body.contains("\"web_ui_assets\":55"),
            "{}",
            version.body
        );

        let missing = http_get(addr, "/web/..%2fCargo.toml").expect("GET traversal");
        assert_eq!(missing.status, 404);

        drop(server);
        assert!(
            http_get(addr, "/health").is_err(),
            "dropping the guard must stop the embedded server"
        );
    }

    #[test]
    fn resolve_bitinf_accepts_an_explicit_existing_file() {
        let temp = TempDir::new("bin");
        let binary = temp.path.join("bitinf");
        std::fs::write(&binary, "not executed").expect("write fake binary");
        assert_eq!(
            resolve_bitinf(Some(&binary)).expect("explicit binary resolves"),
            binary
        );

        let missing = temp.path.join("missing-bitinf");
        let error = resolve_bitinf(Some(&missing)).expect_err("missing binary is an error");
        assert!(error.contains("not found"), "{error}");
    }

    #[test]
    fn spawn_rejects_missing_model_or_tokenizer() {
        let temp = TempDir::new("spawn-missing");
        let binary = temp.path.join("bitinf");
        std::fs::write(&binary, "not executed").expect("write fake binary");
        let model = temp.path.join("model.gguf");
        let tokenizer = temp.path.join("tokenizer");
        std::fs::create_dir_all(&tokenizer).expect("create tokenizer dir");

        let error = LocalServer::spawn_bitinf(&binary, loopback(0), &model, &tokenizer)
            .err()
            .expect("missing model must fail");
        assert!(error.contains("model file not found"), "{error}");

        std::fs::write(&model, "fake model").expect("write model");
        let missing_tokenizer = temp.path.join("missing-tokenizer");
        let error = LocalServer::spawn_bitinf(&binary, loopback(0), &model, &missing_tokenizer)
            .err()
            .expect("missing tokenizer must fail");
        assert!(error.contains("tokenizer directory not found"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn spawn_reports_a_child_that_exits_before_ready_and_reaps_it() {
        use std::os::unix::fs::PermissionsExt;

        let temp = TempDir::new("spawn-exit");
        let binary = temp.path.join("bitinf");
        std::fs::write(
            &binary,
            "#!/bin/sh\necho 'fake bitinf: exiting before ready' >&2\nexit 3\n",
        )
        .expect("write fake bitinf");
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake bitinf");
        let model = temp.path.join("model.gguf");
        std::fs::write(&model, "fake model").expect("write model");
        let tokenizer = temp.path.join("tokenizer");
        std::fs::create_dir_all(&tokenizer).expect("create tokenizer dir");

        let mut server = LocalServer::spawn_bitinf(&binary, loopback(0), &model, &tokenizer)
            .expect("spawn fake bitinf");
        let error = server
            .wait_ready(Duration::from_secs(5))
            .expect_err("exited child must be reported");
        assert!(
            error.contains("exited before becoming ready"),
            "unexpected error: {error}"
        );
        assert!(
            error.contains("3"),
            "exit status should be reported: {error}"
        );

        // Dropping the guard after an early exit must not hang or panic.
        drop(server);
    }
}
