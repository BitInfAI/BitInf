//! `bitinf-desktop`: a native WebView shell around the BitInf Web UI.
//!
//! The shell keeps the reference desktop carrier idea (one UI on a local BitInf
//! server origin) without Tauri, Node, or a build-time CLI:
//!
//! * default: start `bitinf-serve`'s router in-process (the embedded reference
//!   web assets are compiled into that crate) and open a native WebView window
//!   via `wry` + `tao`. Closing the window, Ctrl+C, SIGTERM or SIGHUP stops
//!   the local server and reaps any spawned `bitinf serve`;
//! * `--model PATH --tokenizer DIR`: spawn `bitinf serve` so the engine-backed
//!   API is available, wait for `/health`, then open the native window; the
//!   child is stopped when the window closes;
//! * `--url URL`: open the native window for a server that is already running;
//! * `--browser`: use the system browser instead of the native window. The
//!   same fallback is used when the crate is built without the `native`
//!   feature, on unsupported targets, or when window creation fails at
//!   runtime; browser mode stays in the foreground until Ctrl+C/SIGTERM/SIGHUP;
//! * `--check`: validate arguments, resolve the executable/paths, start and
//!   probe the embedded server, print a report, and exit without a window.
//! * single instance: a non-check launch takes a per-user advisory lock in the
//!   OS temp directory. A second launch reads the URL published by the first,
//!   opens it in the system browser instead of starting a second server or
//!   engine, and writes a focus nonce that unminimizes/focuses the primary
//!   native window. Crashes release the lock automatically (it is a file lock).
//!
//! `wry`/`tao` are optional target-specific dependencies (enabled by the
//! default `native` feature) on macOS, Windows and Linux. `--no-default-features`
//! keeps `--check`, `--help` and browser mode usable on hosts without a WebView
//! toolkit. Linux additionally needs the system WebKitGTK/GTK development
//! libraries; Windows needs the WebView2 runtime.
//!
//! The native window title includes the crate version and uses a small
//! generated RGBA icon (tao ignores window icons on macOS). The main frame gets
//! a small injected "About BitInf" panel (version, license, server origin and
//! upstream project link), and the embedded server exposes `GET /api/desktop/version`.
//! Top-level links to another HTTP(S) origin, and new-window links, are handed
//! to the system browser; non-HTTP schemes remain refused. macOS bundle
//! packaging lives in `scripts/desktop/` and uses the hidden
//! `--print-info-plist` flag.
//!
//! `tao` 0.38 / `wry` 0.58 expose no cross-platform native menu or tray API, so
//! native About/Reload/Quit menus and close-to-tray are not implemented (that
//! needs extra crates such as `muda`/`tray-icon`). Window close always quits
//! and cleans up the server and child process. The reference full Tauri shell
//! (installer, updater, tray, notifications, engine download/control host,
//! Job Objects, helper windows) is not ported.

pub mod cli;
pub mod gui;
pub mod instance;
pub mod opener;
pub mod packaging;
pub mod server;

use std::cell::RefCell;
use std::net::SocketAddr;
use std::rc::Rc;
use std::time::Duration;

use cli::{LaunchPlan, ServerPlan};
use instance::{AcquireOutcome, SingleInstance};
use server::{
    http_get, pick_free_port, resolve_bitinf, url_for_addr, LocalServer, EMBEDDED_READY_TIMEOUT,
    SPAWN_READY_TIMEOUT,
};

/// Number of embedded web assets and their total byte size.
pub fn embedded_asset_summary() -> (usize, usize) {
    let assets = bitinf_serve::web_ui::EMBEDDED_ASSETS;
    (
        assets.len(),
        assets.iter().map(|asset| asset.bytes.len()).sum(),
    )
}

/// Run the desktop shell with already-parsed arguments.
///
/// `--check` prints the headless report and returns without creating a window
/// or starting a model. Otherwise this takes the single-instance lock (a
/// second launch opens the first instance's URL in the system browser) and
/// opens the native WebView, or the system browser with `--browser`/fallback.
/// Local modes stay in the foreground until the window closes or
/// Ctrl+C/SIGTERM/SIGHUP triggers cleanup; `--url` mode returns once the
/// browser command is spawned in browser mode.
pub fn run(args: cli::Args) -> Result<(), String> {
    if args.print_info_plist {
        print!("{}", packaging::info_plist(env!("CARGO_PKG_VERSION")));
        return Ok(());
    }
    let plan = args.plan()?;
    if plan.check {
        let report = check_plan(&plan)?;
        print!("{report}");
        return Ok(());
    }
    let mut instance = match instance::acquire()? {
        AcquireOutcome::Acquired(guard) => guard,
        AcquireOutcome::AlreadyRunning(url) => {
            if let Err(error) = instance::request_focus() {
                eprintln!("bitinf-desktop: could not request focus of the running window: {error}");
            }
            match url {
                Some(url) => {
                    eprintln!(
                        "bitinf-desktop: another instance is already running at {url}; opening it in the system browser"
                    );
                    opener::open_in_browser(&url)?;
                }
                None => {
                    eprintln!(
                        "bitinf-desktop: another instance is already running; not starting a second server or window"
                    );
                }
            }
            return Ok(());
        }
    };
    launch(plan, &mut instance)
}

fn renderer_note(plan: &LaunchPlan) -> &'static str {
    if plan.browser {
        "renderer: system browser (--browser)\n"
    } else if gui::NATIVE_GUI_AVAILABLE {
        "renderer: native WebView (wry + tao)\n"
    } else {
        "renderer: system browser (native WebView unavailable in this build or target)\n"
    }
}

fn launch(plan: LaunchPlan, instance: &mut SingleInstance) -> Result<(), String> {
    let browser = plan.browser;
    match plan.server {
        ServerPlan::External { url } => {
            instance.publish_url(&url)?;
            let focus_path = instance.focus_path().to_path_buf();
            run_ui(&url, browser, None, false, focus_path)
        }
        ServerPlan::Embedded { addr } => {
            let mut server = LocalServer::start_embedded(addr)?;
            server.wait_ready(EMBEDDED_READY_TIMEOUT)?;
            let url = server.url().to_owned();
            instance.publish_url(&url)?;
            let focus_path = instance.focus_path().to_path_buf();
            run_ui(&url, browser, Some(server), true, focus_path)
        }
        ServerPlan::Spawn {
            addr,
            model,
            tokenizer,
            server_bin,
        } => {
            let binary = resolve_bitinf(server_bin.as_deref())?;
            let mut server = LocalServer::spawn_bitinf(&binary, addr, &model, &tokenizer)?;
            server.wait_ready(SPAWN_READY_TIMEOUT)?;
            let url = server.url().to_owned();
            instance.publish_url(&url)?;
            let focus_path = instance.focus_path().to_path_buf();
            run_ui(&url, browser, Some(server), true, focus_path)
        }
    }
}

/// Show `url` in the native WebView, or fall back to the system browser.
///
/// The optional server guard is shared through `Rc<RefCell<...>>` so that a
/// native window creation failure can fall back to the browser without
/// stopping the still-useful server. On a successful native run the event
/// loop exits the process after its cleanup closure has dropped the guard and
/// stopped the server.
fn run_ui(
    url: &str,
    browser: bool,
    server: Option<LocalServer>,
    keep_alive: bool,
    focus_path: std::path::PathBuf,
) -> Result<(), String> {
    let guard = Rc::new(RefCell::new(server));

    if browser || !gui::NATIVE_GUI_AVAILABLE {
        if !browser {
            eprintln!(
                "bitinf-desktop: native WebView is not available in this build or target; falling back to the system browser"
            );
        }
        return run_browser(url, &guard, keep_alive);
    }

    let cleanup_guard = Rc::clone(&guard);
    let cleanup = move || {
        eprintln!("bitinf-desktop: window closed; shutting down");
        drop(cleanup_guard.borrow_mut().take());
    };
    eprintln!("bitinf-desktop: opening {url} in the native WebView");
    match gui::run_window(url, focus_path, cleanup) {
        Ok(()) => {
            // The native event loop exits the process on close; if a future
            // backend returns, fall through and drop the guard cleanly.
            drop(guard.borrow_mut().take());
            Ok(())
        }
        Err(error) => {
            eprintln!(
                "bitinf-desktop: native window unavailable ({error}); falling back to the system browser"
            );
            run_browser(url, &guard, keep_alive)
        }
    }
}

fn run_browser(
    url: &str,
    guard: &Rc<RefCell<Option<LocalServer>>>,
    keep_alive: bool,
) -> Result<(), String> {
    opener::open_in_browser(url)?;
    if keep_alive && guard.borrow().is_some() {
        eprintln!("bitinf-desktop: serving {url}; press Ctrl+C to stop");
        opener::wait_for_shutdown();
        eprintln!("bitinf-desktop: shutting down");
        drop(guard.borrow_mut().take());
    } else {
        eprintln!("bitinf-desktop: external URL mode has no local server to keep running");
    }
    Ok(())
}

/// Headless validation used by `--check` and the tests.
pub fn check_plan(plan: &LaunchPlan) -> Result<String, String> {
    let (asset_count, asset_bytes) = embedded_asset_summary();
    let renderer_note = renderer_note(plan);
    match &plan.server {
        ServerPlan::External { url } => Ok(format!(
            "bitinf-desktop check: ok\n\
             mode: external\n\
             url: {url}\n\
             {renderer_note}\
             ui: {asset_count} embedded assets, {asset_bytes} bytes (not used for --url)\n\
             note: external URL is syntax-checked only; no network probe\n"
        )),
        ServerPlan::Embedded { addr } => {
            // `--check` always binds an ephemeral port so CI runs do not
            // collide with a real server that already owns --port.
            let check_addr = SocketAddr::new(addr.ip(), 0);
            let mut server = LocalServer::start_embedded(check_addr)?;
            server.wait_ready(Duration::from_secs(10))?;
            let actual = server.addr();
            let mut routes = Vec::new();
            for path in ["/", "/health", "/web/app.js", "/api/desktop/version"] {
                let response = http_get(actual, path)?;
                if response.status != 200 {
                    return Err(format!(
                        "embedded route {path} returned HTTP {}",
                        response.status
                    ));
                }
                routes.push(format!("{path} => {}", response.status));
            }
            let url = server.url().to_owned();
            drop(server);
            Ok(format!(
                "bitinf-desktop check: ok\n\
                 mode: embedded\n\
                 url: {url}\n\
                 {renderer_note}\
                 routes: {}\n\
                 ui: {asset_count} embedded assets, {asset_bytes} bytes\n",
                routes.join(", ")
            ))
        }
        ServerPlan::Spawn {
            addr,
            model,
            tokenizer,
            server_bin,
        } => {
            let binary = resolve_bitinf(server_bin.as_deref())?;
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
            let url = url_for_addr(SocketAddr::new(addr.ip(), port));
            Ok(format!(
                "bitinf-desktop check: ok\n\
                 mode: spawn\n\
                 url: {url}\n\
                 {renderer_note}\
                 server: {}\n\
                 model: {}\n\
                 tokenizer: {}\n\
                 ui: {asset_count} embedded assets, {asset_bytes} bytes (served by spawned bitinf serve)\n\
                 note: --check does not start the model or engine\n",
                binary.display(),
                model.display(),
                tokenizer.display()
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use clap::Parser;

    use crate::cli::Args;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitinf-desktop-check-{label}-{}-{}",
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
    fn check_report_for_embedded_mode_verifies_routes() {
        let args = Args::try_parse_from(["bitinf-desktop", "--check"]).expect("check args");
        let plan = args.plan().expect("embedded plan");
        let report = check_plan(&plan).expect("embedded check report");

        assert!(report.starts_with("bitinf-desktop check: ok\n"), "{report}");
        assert!(report.contains("mode: embedded\n"), "{report}");
        assert!(
            report.contains(
                "routes: / => 200, /health => 200, /web/app.js => 200, /api/desktop/version => 200\n"
            ),
            "{report}"
        );
        // The exact byte count depends on the checkout line endings (CRLF on
        // Windows), while the asset count and non-empty payload are stable.
        assert!(report.contains("ui: 55 embedded assets, "), "{report}");
        let ui_line = report
            .lines()
            .find(|line| line.starts_with("ui: "))
            .expect("ui report line");
        let bytes = ui_line
            .split_whitespace()
            .rev()
            .nth(1)
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        assert!(bytes > 1_000_000, "{report}");
        assert!(
            report.contains("url: http://127.0.0.1:"),
            "check should report the ephemeral loopback URL: {report}"
        );
    }

    #[test]
    fn check_report_describes_browser_and_native_renderers() {
        let args = Args::try_parse_from(["bitinf-desktop", "--check", "--browser"])
            .expect("browser check args");
        let report = check_plan(&args.plan().expect("browser plan")).expect("browser report");
        assert!(
            report.contains("renderer: system browser (--browser)\n"),
            "{report}"
        );

        // --window is kept as a compatibility spelling of the default native
        // window; browsers are chosen only with --browser or unavailable builds.
        let args = Args::try_parse_from(["bitinf-desktop", "--check", "--window"])
            .expect("window check args");
        let report = check_plan(&args.plan().expect("window plan")).expect("window report");
        if gui::NATIVE_GUI_AVAILABLE {
            assert!(
                report.contains("renderer: native WebView (wry + tao)\n"),
                "{report}"
            );
        } else {
            assert!(
                report.contains(
                    "renderer: system browser (native WebView unavailable in this build or target)\n"
                ),
                "{report}"
            );
        }
    }

    #[test]
    fn check_report_for_external_url_is_syntax_only() {
        let args = Args::try_parse_from([
            "bitinf-desktop",
            "--url",
            "http://127.0.0.1:9000/ui",
            "--check",
        ])
        .expect("external check args");
        let report = check_plan(&args.plan().expect("external plan")).expect("external report");
        assert!(report.contains("mode: external\n"), "{report}");
        assert!(
            report.contains("url: http://127.0.0.1:9000/ui\n"),
            "{report}"
        );
        assert!(report.contains("not used for --url"), "{report}");
        assert!(report.contains("no network probe"), "{report}");
    }

    #[test]
    fn check_report_for_spawn_mode_resolves_paths_without_starting_engine() {
        let temp = TempDir::new("spawn");
        let binary = temp.path.join("bitinf");
        let model = temp.path.join("model.gguf");
        let tokenizer = temp.path.join("tokenizer");
        std::fs::write(&binary, "not executed").expect("write fake binary");
        std::fs::write(&model, "fake model").expect("write fake model");
        std::fs::create_dir_all(&tokenizer).expect("create tokenizer dir");

        let args = Args::try_parse_from([
            "bitinf-desktop".to_owned(),
            "--model".to_owned(),
            model.display().to_string(),
            "--tokenizer-dir".to_owned(),
            tokenizer.display().to_string(),
            "--server-bin".to_owned(),
            binary.display().to_string(),
            "--port".to_owned(),
            "0".to_owned(),
            "--check".to_owned(),
        ])
        .expect("spawn check args");
        let plan = args.plan().expect("spawn plan");
        let report = check_plan(&plan).expect("spawn check report");
        assert!(report.contains("mode: spawn\n"), "{report}");
        assert!(
            report.contains("does not start the model or engine"),
            "{report}"
        );
        assert!(report.contains("tokenizer: "), "{report}");
        assert!(report.contains("http://127.0.0.1:"), "{report}");
        assert!(
            !report.contains("127.0.0.1:0/"),
            "port 0 should be resolved: {report}"
        );
    }
}
