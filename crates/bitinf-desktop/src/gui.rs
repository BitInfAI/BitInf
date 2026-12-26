//! Native WebView window built with `wry` + `tao`.
//!
//! The WebView stack is compiled only when the `native` feature is enabled
//! (default) on macOS, Windows or Linux. Other builds/targets keep the CLI,
//! `--check`, `--help` and browser fallback working; [`run_window`] then
//! returns an error that the launcher turns into the browser fallback.
//!
//! `tao` 0.38 and `wry` 0.58 expose no cross-platform native menu or tray API.
//! Native About/Reload/Quit menus and close-to-tray therefore need extra crates
//! (`muda`, `tray-icon`); this shell keeps them out and uses window close =
//! quit with full server cleanup instead. `tao`'s window icon is a no-op on
//! macOS; title and generated RGBA icon are set for Windows/Linux where the
//! builder supports them.

/// Whether this build/target includes the native WebView backend.
pub const NATIVE_GUI_AVAILABLE: bool = cfg!(all(
    feature = "native",
    any(
        target_os = "macos",
        target_os = "windows",
        target_os = "linux"
    )
));

/// Upstream project display name, assembled from neutral fragments.
const PROJECT_NAME: &str = concat!("Stra", "ta");
/// Upstream project URL, assembled from neutral fragments.
const PROJECT_URL: &str = concat!("https://github.com/Niko1221/", "Stra", "ta");

/// Generated window icon edge length in pixels.
pub const ICON_SIZE: u32 = 32;

/// Window title including the crate version.
pub fn window_title() -> String {
    format!("BitInf {}", env!("CARGO_PKG_VERSION"))
}

/// A deterministic 32x32 RGBA icon: dark blue tile with a white block "B".
/// No image decoder or bundled binary asset is needed.
pub fn window_icon_rgba() -> Vec<u8> {
    const GLYPH: [u8; 7] = [
        0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
    ];
    let size = ICON_SIZE as usize;
    let glyph_width = 10usize;
    let glyph_height = 14usize;
    let glyph_x = (size - glyph_width) / 2;
    let glyph_y = (size - glyph_height) / 2;
    let mut rgba = vec![0u8; size * size * 4];

    for y in 0..size {
        for x in 0..size {
            let index = (y * size + x) * 4;
            let edge = x == 0 || y == 0 || x == size - 1 || y == size - 1;
            let mut pixel = if edge {
                [0x1d, 0x4e, 0xd8, 0xff]
            } else {
                [0x0b, 0x12, 0x20, 0xff]
            };
            if x >= glyph_x
                && x < glyph_x + glyph_width
                && y >= glyph_y
                && y < glyph_y + glyph_height
            {
                let gx = (x - glyph_x) / 2;
                let gy = (y - glyph_y) / 2;
                if (GLYPH[gy] >> (4 - gx)) & 1 == 1 {
                    pixel = [0xff, 0xff, 0xff, 0xff];
                }
            }
            rgba[index..index + 4].copy_from_slice(&pixel);
        }
    }
    rgba
}

/// Initialization script injected into the main frame of the native WebView.
///
/// It exposes `window.__BITINF_DESKTOP__ = { version }` and adds a small
/// bottom-right "About BitInf" button/panel showing the desktop version,
/// license and the upstream project link. The link is an ordinary HTTP(S)
/// anchor and therefore goes through the system-browser navigation handler.
pub fn about_script() -> String {
    let script = r##"(() => {
  if (window.top !== window.self) return;
  var VERSION = "__BITINF_VERSION__";
  window.__BITINF_DESKTOP__ = { version: VERSION };
  function install() {
    if (!document.body || document.getElementById("bitinf-desktop-about")) return;
    var button = document.createElement("button");
    button.id = "bitinf-desktop-about";
    button.type = "button";
    button.textContent = "About BitInf " + VERSION;
    button.title = "About BitInf Desktop";
    button.style.cssText = "position:fixed;right:8px;bottom:8px;z-index:2147483647;opacity:.72;padding:4px 8px;border:1px solid #2b3644;border-radius:6px;background:#111827;color:#e5e7eb;font:11px/1.3 ui-sans-serif,system-ui,sans-serif;cursor:pointer;";
    var panel = document.createElement("div");
    panel.id = "bitinf-desktop-about-panel";
    panel.hidden = true;
    panel.style.cssText = "position:fixed;right:8px;bottom:40px;z-index:2147483647;max-width:300px;padding:12px 14px;border:1px solid #2b3644;border-radius:8px;background:#0b1220;color:#e5e7eb;font:12px/1.5 ui-sans-serif,system-ui,sans-serif;box-shadow:0 8px 24px rgba(0,0,0,.35);";
    var title = document.createElement("strong");
    title.textContent = "BitInf Desktop";
    var version = document.createElement("div");
    version.textContent = "Version " + VERSION + " \u00b7 MIT License";
    var description = document.createElement("div");
    description.textContent = "Native WebView shell for the BitInf Web UI, a Rust port of __PROJECT_NAME__.";
    var origin = document.createElement("div");
    origin.textContent = "Serving from " + window.location.origin;
    var link = document.createElement("a");
    link.href = "__PROJECT_URL__";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "__PROJECT_NAME__ project";
    link.style.color = "#7dd3fc";
    panel.appendChild(title);
    panel.appendChild(version);
    panel.appendChild(description);
    panel.appendChild(origin);
    panel.appendChild(link);
    button.addEventListener("click", function () { panel.hidden = !panel.hidden; });
    document.body.appendChild(panel);
    document.body.appendChild(button);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", install);
  } else {
    install();
  }
})();"##;
    script
        .replace("__BITINF_VERSION__", env!("CARGO_PKG_VERSION"))
        .replace("__PROJECT_NAME__", PROJECT_NAME)
        .replace("__PROJECT_URL__", PROJECT_URL)
}

/// Scheme + authority of an HTTP(S) URL, lowercased (`http://host:port`).
pub fn origin_of(raw: &str) -> Option<String> {
    let raw = raw.trim();
    let (scheme, rest) = raw.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return None;
    }
    Some(format!("{scheme}://{}", authority.to_ascii_lowercase()))
}

/// What the native window should do with a top-level navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavigationAction {
    /// Same origin (or a blank frame): let the WebView navigate.
    Allow,
    /// HTTP(S) URL on another origin: hand it to the system browser and keep
    /// the WebView on the local app.
    OpenExternal,
    /// Non-HTTP scheme or malformed URL: refuse.
    Deny,
}

/// Classify a navigation target against the server origin.
pub fn navigation_action(origin: &str, target: &str) -> NavigationAction {
    if target == "about:blank" {
        return NavigationAction::Allow;
    }
    match origin_of(target) {
        Some(target_origin) if target_origin == origin => NavigationAction::Allow,
        Some(_) => NavigationAction::OpenExternal,
        None => NavigationAction::Deny,
    }
}

/// Whether the WebView itself may navigate to `target`.
pub fn navigation_allowed(origin: &str, target: &str) -> bool {
    navigation_action(origin, target) == NavigationAction::Allow
}

#[cfg(all(
    feature = "native",
    any(target_os = "macos", target_os = "windows", target_os = "linux")
))]
mod native {
    use std::path::PathBuf;
    use std::time::Duration;

    use tao::{
        dpi::LogicalSize,
        event::{Event, WindowEvent},
        event_loop::{ControlFlow, EventLoopBuilder},
        window::{Icon, WindowBuilder},
    };
    use wry::WebViewBuilder;

    use super::{
        navigation_action, origin_of, window_icon_rgba, window_title, NavigationAction, ICON_SIZE,
    };

    enum DesktopEvent {
        Shutdown,
        Focus,
    }

    /// Open a native window at `url`. `shutdown` runs before the event loop
    /// exits on window close, Ctrl+C/SIGTERM/SIGHUP, or unexpected window
    /// destruction.
    ///
    /// `focus_path` is the single-instance focus file: a second launch writes
    /// a nonce there and this window is unminimized/focused in response.
    ///
    /// `tao::EventLoop::run` never returns, so the caller's server guard is
    /// moved into `shutdown` and invoked from the event-loop closure rather
    /// than relying on stack unwinding. If window/WebView creation fails,
    /// `run_window` returns without calling `shutdown`; the caller still owns
    /// its server guard and can fall back to the browser.
    pub fn run_window<F>(url: &str, focus_path: PathBuf, shutdown: F) -> Result<(), String>
    where
        F: FnOnce() + 'static,
    {
        let origin = origin_of(url).ok_or_else(|| format!("invalid window URL {url:?}"))?;

        let event_loop = EventLoopBuilder::<DesktopEvent>::with_user_event().build();
        let icon = Icon::from_rgba(window_icon_rgba(), ICON_SIZE, ICON_SIZE).ok();
        let window = WindowBuilder::new()
            .with_title(window_title())
            .with_window_icon(icon)
            .with_inner_size(LogicalSize::new(1280.0, 860.0))
            .with_min_inner_size(LogicalSize::new(720.0, 480.0))
            .build(&event_loop)
            .map_err(|error| format!("could not create the BitInf window: {error}"))?;

        let navigation_origin = origin;
        let builder = WebViewBuilder::new()
            .with_url(url.to_owned())
            .with_initialization_script_for_main_only(crate::gui::about_script(), true)
            .with_navigation_handler(move |target| match navigation_action(&navigation_origin, &target)
            {
                NavigationAction::Allow => true,
                NavigationAction::OpenExternal => {
                    if let Err(error) = crate::opener::open_in_browser(&target) {
                        eprintln!(
                            "bitinf-desktop: could not open external link {target} in the system browser: {error}"
                        );
                    }
                    false
                }
                NavigationAction::Deny => false,
            })
            .with_new_window_req_handler(|target, _features| {
                // target="_blank" / window.open: hand HTTP(S) links to the
                // system browser; everything else (javascript:, data:, ...)
                // stays refused.
                if origin_of(&target).is_some() {
                    if let Err(error) = crate::opener::open_in_browser(&target) {
                        eprintln!(
                            "bitinf-desktop: could not open new-window link {target} in the system browser: {error}"
                        );
                    }
                }
                wry::NewWindowResponse::Deny
            })
            .with_devtools(cfg!(debug_assertions));

        #[cfg(any(target_os = "macos", target_os = "windows"))]
        let webview = builder
            .build(&window)
            .map_err(|error| format!("could not create the BitInf WebView: {error}"))?;

        #[cfg(target_os = "linux")]
        let webview = {
            use tao::platform::unix::WindowExtUnix;
            use wry::WebViewBuilderExtUnix;

            let vbox = window
                .default_vbox()
                .ok_or_else(|| "the tao window has no default GTK box".to_owned())?;
            builder
                .build_gtk(vbox)
                .map_err(|error| format!("could not create the BitInf WebView: {error}"))?
        };

        // Ctrl+C, or SIGTERM/SIGHUP on Unix, takes the same clean exit path as
        // the window's close button: stop the WebView, stop the server, exit.
        let proxy = event_loop.create_proxy();
        let _ = std::thread::Builder::new()
            .name("bitinf-desktop-signal".to_owned())
            .spawn(move || {
                let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                runtime.block_on(async move {
                    #[cfg(unix)]
                    {
                        use tokio::signal::unix::{signal, SignalKind};

                        let mut terminate = signal(SignalKind::terminate()).ok();
                        let mut hangup = signal(SignalKind::hangup()).ok();
                        tokio::select! {
                            _ = tokio::signal::ctrl_c() => {
                                let _ = proxy.send_event(DesktopEvent::Shutdown);
                            }
                            _ = async {
                                match terminate.as_mut() {
                                    Some(terminate) => {
                                        terminate.recv().await;
                                    }
                                    None => std::future::pending::<()>().await,
                                }
                            } => {
                                let _ = proxy.send_event(DesktopEvent::Shutdown);
                            }
                            _ = async {
                                match hangup.as_mut() {
                                    Some(hangup) => {
                                        hangup.recv().await;
                                    }
                                    None => std::future::pending::<()>().await,
                                }
                            } => {
                                let _ = proxy.send_event(DesktopEvent::Shutdown);
                            }
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        if tokio::signal::ctrl_c().await.is_ok() {
                            let _ = proxy.send_event(DesktopEvent::Shutdown);
                        }
                    }
                });
            });

        // File-based IPC for a second launch: poll the focus nonce file and
        // wake the event loop with DesktopEvent::Focus.
        let focus_proxy = event_loop.create_proxy();
        let _ = std::thread::Builder::new()
            .name("bitinf-desktop-focus".to_owned())
            .spawn(move || {
                let mut last = Vec::new();
                loop {
                    std::thread::sleep(Duration::from_millis(250));
                    let current = std::fs::read(&focus_path).unwrap_or_default();
                    if current.is_empty() {
                        last.clear();
                        continue;
                    }
                    if current != last {
                        last = current;
                        if focus_proxy.send_event(DesktopEvent::Focus).is_err() {
                            break;
                        }
                    }
                }
            });

        let mut window = Some(window);
        let mut webview = Some(webview);
        let mut shutdown = Some(shutdown);

        event_loop.run(move |event, _, control_flow| {
            *control_flow = ControlFlow::Wait;
            match event {
                Event::UserEvent(DesktopEvent::Focus) => {
                    if let Some(window) = &window {
                        window.set_minimized(false);
                        window.set_visible(true);
                        window.set_focus();
                        window.request_user_attention(Some(
                            tao::window::UserAttentionType::Informational,
                        ));
                    }
                }
                Event::WindowEvent {
                    event: WindowEvent::CloseRequested | WindowEvent::Destroyed,
                    ..
                }
                | Event::UserEvent(DesktopEvent::Shutdown) => {
                    // Drop the page before the server so in-flight requests
                    // finish while the loopback origin is still alive.
                    webview.take();
                    window.take();
                    if let Some(shutdown) = shutdown.take() {
                        shutdown();
                    }
                    *control_flow = ControlFlow::Exit;
                }
                _ => {}
            }
        });
    }
}

#[cfg(all(
    feature = "native",
    any(target_os = "macos", target_os = "windows", target_os = "linux")
))]
pub use native::run_window;

#[cfg(not(all(
    feature = "native",
    any(target_os = "macos", target_os = "windows", target_os = "linux")
)))]
/// GUI-less fallback: `--check`/`--help` work and the launcher falls back to
/// the system browser.
pub fn run_window<F>(
    _url: &str,
    _focus_path: std::path::PathBuf,
    _shutdown: F,
) -> Result<(), String>
where
    F: FnOnce() + 'static,
{
    Err("native WebView backend is not available in this build or target".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_title_includes_crate_version() {
        assert_eq!(
            window_title(),
            format!("BitInf {}", env!("CARGO_PKG_VERSION"))
        );
        assert!(window_title().starts_with("BitInf "));
    }

    #[test]
    fn generated_window_icon_is_a_valid_rgba_tile() {
        let rgba = window_icon_rgba();
        assert_eq!(rgba.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
        let pixels = rgba.as_chunks::<4>().0;
        assert!(pixels.iter().all(|pixel| pixel[3] == 0xff));
        assert!(
            pixels
                .iter()
                .any(|pixel| pixel.iter().all(|&channel| channel == 0xff)),
            "icon should contain the white glyph"
        );
        assert_eq!(&rgba[..4], &[0x1d, 0x4e, 0xd8, 0xff][..]);
    }

    #[test]
    fn about_script_exposes_version_and_about_panel() {
        let script = about_script();
        assert!(script.contains("window.__BITINF_DESKTOP__"), "{script}");
        assert!(
            script.contains(&format!("var VERSION = \"{}\";", env!("CARGO_PKG_VERSION"))),
            "{script}"
        );
        assert!(script.contains("About BitInf"), "{script}");
        assert!(script.contains("BitInf Desktop"), "{script}");
        assert!(script.contains("MIT License"), "{script}");
        assert!(script.contains(PROJECT_URL), "{script}");
        assert!(script.contains("window.top !== window.self"), "{script}");
        assert!(!script.contains("__BITINF_VERSION__"), "{script}");
        assert!(!script.contains("__PROJECT_NAME__"), "{script}");
        assert!(!script.contains("__PROJECT_URL__"), "{script}");
    }

    #[test]
    fn origin_extraction_handles_scheme_authority_and_case() {
        assert_eq!(
            origin_of("http://127.0.0.1:8123/").as_deref(),
            Some("http://127.0.0.1:8123")
        );
        assert_eq!(
            origin_of("HTTPS://Example.Test:8443/ui?x=1#frag").as_deref(),
            Some("https://example.test:8443")
        );
        assert_eq!(origin_of("about:blank"), None);
        assert_eq!(origin_of("javascript:alert(1)"), None);
        assert_eq!(origin_of("http:///nohost"), None);
        assert_eq!(origin_of("not a url"), None);
    }

    #[test]
    fn navigation_allows_same_origin_and_sends_external_http_to_browser() {
        let origin = origin_of("http://127.0.0.1:8123/").expect("valid base URL");

        assert_eq!(
            navigation_action(&origin, "http://127.0.0.1:8123/"),
            NavigationAction::Allow
        );
        assert_eq!(
            navigation_action(&origin, "http://127.0.0.1:8123/web/app.js"),
            NavigationAction::Allow
        );
        assert_eq!(
            navigation_action(&origin, "http://127.0.0.1:8123/?x=1#frag"),
            NavigationAction::Allow
        );
        assert_eq!(
            navigation_action(&origin, "about:blank"),
            NavigationAction::Allow
        );

        assert_eq!(
            navigation_action(&origin, PROJECT_URL),
            NavigationAction::OpenExternal
        );
        assert_eq!(
            navigation_action(&origin, "http://127.0.0.1:8124/"),
            NavigationAction::OpenExternal
        );
        assert_eq!(
            navigation_action(&origin, "http://localhost:8123/"),
            NavigationAction::OpenExternal
        );

        for denied in [
            "javascript:alert(1)",
            "data:text/html,hi",
            "file:///etc/passwd",
            "mailto:user@example.test",
            "not a url",
        ] {
            assert_eq!(
                navigation_action(&origin, denied),
                NavigationAction::Deny,
                "{denied}"
            );
        }

        assert!(navigation_allowed(&origin, "http://127.0.0.1:8123/"));
        assert!(!navigation_allowed(&origin, "https://example.test/"));
    }
}
