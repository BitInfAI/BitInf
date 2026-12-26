//! Static Web UI hosting for the serving layer.
//!
//! Reference behavior: reference `4f07a6b18`, `terminal/serve/server.py` (`do_GET`
//! `path == ""` / `/web/` / `/fonts/` branches) and `terminal/serve/webfiles.py`.
//! reference serves the page at `/`, the flat same-origin files at
//! `/web/<name>.{css,js,svg}`, translations at `/web/locales/<lang>.json`,
//! vendored KaTeX at `/web/vendor/katex/...` and the fonts at
//! `/fonts/<name>.woff2`; the standalone monitor page is served at
//! `/api-monitor`. The flat `/web/` files and the two folders are
//! name/extension whitelisted; anything containing a separator escape, `..`,
//! `%`, `:` or NUL is not served. Index responses carry
//! `Content-Security-Policy: frame-src 'none'`, every static response is
//! `Cache-Control: no-cache` except `/fonts/` (`max-age=86400`), and misses
//! return `404 {"error":{"message":"not found"}}`.
//!
//! The full reference web asset tree is embedded by default. A verbatim copy of
//! `terminal/serve/web/` (55 files, 1,072,475 bytes, including `fonts/OFL.txt`,
//! `vendor/katex/LICENSE` and `vendor/katex/PROVENANCE.json`) lives in
//! `crates/bitinf-serve/assets/web/` and is compiled into the binary through the
//! [`EMBEDDED_ASSETS`] `include_bytes!` table. No build script or generated
//! build-time code is involved. The license/notice files are embedded with the
//! tree but are not served, matching reference's extension whitelists.
//!
//! Routes:
//!
//! * `/` and the additive `/index.html` alias serve the embedded `index.html`.
//!   `/app.js`, `/app.css`, `/index.css` and `/favicon.svg` are additive root
//!   aliases; `/web/app.js` and `/web/app.css` remain the canonical paths used
//!   by `index.html`.
//! * `/web/{*path}` serves the reference flat files, `locales/<lang>.json` and
//!   `vendor/katex/<path>` from the embedded tree.
//! * `/fonts/{*path}` serves the embedded Outfit woff2 files.
//! * `/api-monitor` serves the embedded `monitor.html`. reference only exposes
//!   this page when its `api_monitor` option is enabled; the Rust server has no
//!   such switch yet, so this route is always available.
//! * Development mode: set `BITINF_WEB_DIR` to an on-disk web root, normally a
//!   checkout of reference's `terminal/serve/web/` directory. Existing files win
//!   over the embedded copy, so edited/extra assets can be tried without a
//!   rebuild. Requests that resolve outside that directory (including through
//!   symlinks) are refused. A missing disk file falls back to the embedded one.
//!
//! With the embedded reference assets, the Chat, Images, Monitor, Experts and
//! About page code loads: history, chat storage, i18n (`locales/*.json`), the
//! SVG sprite/icon set, the Outfit font and lazy KaTeX math rendering all come
//! from the same origin. Routes that remain absent on the Rust server (for
//! example `/config`, `/mcp`, `/api/expert-heat`, `/settings`, image generation
//! and `/api-monitor`'s supporting data) leave the corresponding view without
//! data.
//!
//! Routing is intentionally not gated by [`crate::server::router`]'s API-key
//! middleware: reference's page and static files load without credentials, while
//! the API calls made by the page stay protected. [`router_with_config`] is
//! public so callers can mount the same routes with an explicit asset dir.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::{
    body::Body,
    extract::Extension,
    http::{header, HeaderValue, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

/// Environment variable naming an on-disk web root for development. Point it
/// at reference's `terminal/serve/web` directory to override embedded assets.
pub const WEB_DIR_ENV: &str = "BITINF_WEB_DIR";

/// Same value as reference's `PAGE_CSP` on the page document.
pub const PAGE_CSP: &str = "frame-src 'none'";

/// JSON body used for static misses, matching reference's `_json(404, ...)`.
pub const NOT_FOUND_BODY: &str = r#"{"error":{"message":"not found"}}"#;

const CONTENT_TYPE_HTML: &str = "text/html; charset=utf-8";
const CONTENT_TYPE_JS: &str = "text/javascript; charset=utf-8";
const CONTENT_TYPE_CSS: &str = "text/css; charset=utf-8";
const CONTENT_TYPE_SVG: &str = "image/svg+xml";
const CONTENT_TYPE_JSON: &str = "application/json; charset=utf-8";
const CONTENT_TYPE_FONT: &str = "font/woff2";

const CACHE_NO_CACHE: &str = "no-cache";
const CACHE_FONT: &str = "max-age=86400";

/// One file compiled into the binary from `assets/web/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedAsset {
    /// Path below the reference web root (for example `app.js` or
    /// `vendor/katex/dist/katex.min.js`).
    pub path: &'static str,
    /// Content type reference's static branches use for this file's extension.
    pub content_type: &'static str,
    /// The file bytes, embedded at compile time.
    pub bytes: &'static [u8],
}

/// Every file of the embedded reference web tree, sorted by [`EmbeddedAsset::path`].
pub const EMBEDDED_ASSETS: &[EmbeddedAsset] = &[
    EmbeddedAsset {
        path: "app.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/web/app.css")),
    },
    EmbeddedAsset {
        path: "app.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/web/app.js")),
    },
    EmbeddedAsset {
        path: "chats-ui.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/chats-ui.js"
        )),
    },
    EmbeddedAsset {
        path: "chatstore.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/chatstore.js"
        )),
    },
    EmbeddedAsset {
        path: "components.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/components.css"
        )),
    },
    EmbeddedAsset {
        path: "experts.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/experts.js"
        )),
    },
    EmbeddedAsset {
        path: "favicon.svg",
        content_type: "image/svg+xml",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/favicon.svg"
        )),
    },
    EmbeddedAsset {
        path: "fonts/OFL.txt",
        content_type: "text/plain; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/fonts/OFL.txt"
        )),
    },
    EmbeddedAsset {
        path: "fonts/outfit-latin-ext-wght.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/fonts/outfit-latin-ext-wght.woff2"
        )),
    },
    EmbeddedAsset {
        path: "fonts/outfit-latin-wght.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/fonts/outfit-latin-wght.woff2"
        )),
    },
    EmbeddedAsset {
        path: "history.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/history.js"
        )),
    },
    EmbeddedAsset {
        path: "i18n.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/web/i18n.js")),
    },
    EmbeddedAsset {
        path: "ime.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/web/ime.js")),
    },
    EmbeddedAsset {
        path: "index.html",
        content_type: "text/html; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/index.html"
        )),
    },
    EmbeddedAsset {
        path: "locales/de.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/de.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/en.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/en.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/es.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/es.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/fr.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/fr.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/he.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/he.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/ja.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/ja.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/ko.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/ko.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/pt.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/pt.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/ru.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/ru.json"
        )),
    },
    EmbeddedAsset {
        path: "locales/zh.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/locales/zh.json"
        )),
    },
    EmbeddedAsset {
        path: "math-adapter.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/math-adapter.js"
        )),
    },
    EmbeddedAsset {
        path: "math.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/web/math.js")),
    },
    EmbeddedAsset {
        path: "monitor.html",
        content_type: "text/html; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/monitor.html"
        )),
    },
    EmbeddedAsset {
        path: "monitor.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/monitor.js"
        )),
    },
    EmbeddedAsset {
        path: "preview.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/preview.js"
        )),
    },
    EmbeddedAsset {
        path: "sprite.svg",
        content_type: "image/svg+xml",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/sprite.svg"
        )),
    },
    EmbeddedAsset {
        path: "tokens.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/tokens.css"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/LICENSE",
        content_type: "text/plain; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/LICENSE"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/PROVENANCE.json",
        content_type: "application/json; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/PROVENANCE.json"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_AMS-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_AMS-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Caligraphic-Bold.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Caligraphic-Bold.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Caligraphic-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Caligraphic-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Fraktur-Bold.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Fraktur-Bold.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Fraktur-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Fraktur-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Main-Bold.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Main-Bold.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Main-BoldItalic.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Main-BoldItalic.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Main-Italic.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Main-Italic.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Main-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Main-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Math-BoldItalic.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Math-BoldItalic.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Math-Italic.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Math-Italic.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_SansSerif-Bold.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_SansSerif-Bold.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_SansSerif-Italic.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_SansSerif-Italic.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_SansSerif-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_SansSerif-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Script-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Script-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Size1-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Size1-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Size2-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Size2-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Size3-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Size3-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Size4-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Size4-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/fonts/KaTeX_Typewriter-Regular.woff2",
        content_type: "font/woff2",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/fonts/KaTeX_Typewriter-Regular.woff2"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/katex.min.css",
        content_type: "text/css; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/katex.min.css"
        )),
    },
    EmbeddedAsset {
        path: "vendor/katex/dist/katex.min.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/web/vendor/katex/dist/katex.min.js"
        )),
    },
];

/// Look up an embedded file by its path below the reference web root.
///
/// Lookup is a binary search over [`EMBEDDED_ASSETS`], which is sorted by
/// path. Paths that are not in the table return `None`; this function does no
/// path normalization, so callers must use the whitelisted request classifier
/// before reaching it.
pub fn embedded_asset(path: &str) -> Option<&'static [u8]> {
    EMBEDDED_ASSETS
        .binary_search_by(|asset| asset.path.cmp(path))
        .ok()
        .map(|index| EMBEDDED_ASSETS[index].bytes)
}

/// Configuration for the static Web UI router.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WebUiConfig {
    /// Optional on-disk web root. `None` (or an empty variable) selects the
    /// embedded assets. Files below this directory take precedence over the
    /// embedded copy when present.
    pub asset_dir: Option<PathBuf>,
}

impl WebUiConfig {
    /// Resolve configuration from `BITINF_WEB_DIR`.
    pub fn from_env() -> Self {
        Self {
            asset_dir: asset_dir_from_value(std::env::var_os(WEB_DIR_ENV)),
        }
    }

    /// Use `path` as the on-disk web root. An empty path means "no override".
    pub fn with_asset_dir(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        Self {
            asset_dir: (!path.as_os_str().is_empty()).then_some(path),
        }
    }
}

fn asset_dir_from_value(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

#[derive(Debug)]
struct WebUi {
    config: WebUiConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AssetSpec {
    /// Relative path below the web root (also the canonical reference file name).
    key: String,
    content_type: &'static str,
    cache_control: &'static str,
    /// Whether this response is the root page document (gets [`PAGE_CSP`]).
    page_csp: bool,
}

/// Build the static-router for the current process environment.
///
/// The returned router has no application state and an [`Extension`] carrying
/// its own configuration, so it can be merged into a stateful router. The
/// bundled server merges it after the API-key middleware, keeping the page and
/// its assets public like reference's `do_GET` branches.
pub fn router<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with_config(WebUiConfig::from_env())
}

/// Build the static-router with an explicit configuration.
pub fn router_with_config<S>(config: WebUiConfig) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let ui = Arc::new(WebUi { config });
    Router::new()
        .route("/", get(static_handler))
        .route("/index.html", get(static_handler))
        .route("/app.js", get(static_handler))
        .route("/app.css", get(static_handler))
        .route("/index.css", get(static_handler))
        .route("/favicon.svg", get(static_handler))
        .route("/api-monitor", get(static_handler))
        .route("/web/{*path}", get(static_handler))
        .route("/fonts/{*path}", get(static_handler))
        .layer(Extension(ui))
}

async fn static_handler(Extension(ui): Extension<Arc<WebUi>>, uri: Uri) -> Response {
    let Some(spec) = classify_asset_path(uri.path()) else {
        return not_found();
    };
    serve_asset(&ui, spec).await
}

/// Map a request path to a whitelisted asset. Unsafe or unsupported paths
/// return `None`; the caller must not fall back to embedded content for them.
fn classify_asset_path(path: &str) -> Option<AssetSpec> {
    if path.is_empty()
        || path.contains('%')
        || path.contains('\\')
        || path.contains('\0')
        || path.contains(':')
        || path.contains("..")
    {
        return None;
    }
    match path {
        "/" | "/index.html" => Some(AssetSpec {
            key: "index.html".to_owned(),
            content_type: CONTENT_TYPE_HTML,
            cache_control: CACHE_NO_CACHE,
            page_csp: true,
        }),
        "/api-monitor" => Some(AssetSpec {
            key: "monitor.html".to_owned(),
            content_type: CONTENT_TYPE_HTML,
            cache_control: CACHE_NO_CACHE,
            page_csp: false,
        }),
        "/app.js" => classify_web_asset("app.js"),
        "/app.css" | "/index.css" => classify_web_asset("app.css"),
        "/favicon.svg" => classify_web_asset("favicon.svg"),
        _ => {
            if let Some(rest) = path.strip_prefix("/web/") {
                classify_web_asset(rest)
            } else if let Some(name) = path.strip_prefix("/fonts/") {
                classify_font_asset(name)
            } else {
                None
            }
        }
    }
}

/// `/web/<rest>`, mirroring reference's flat, `locales/` and `vendor/katex/`
/// whitelists from `server.py` and `webfiles.py`.
fn classify_web_asset(rest: &str) -> Option<AssetSpec> {
    if rest.is_empty() {
        return None;
    }

    if let Some(name) = rest.strip_prefix("locales/") {
        if !is_locale_file(name) {
            return None;
        }
        return Some(AssetSpec {
            key: rest.to_owned(),
            content_type: CONTENT_TYPE_JSON,
            cache_control: CACHE_NO_CACHE,
            page_csp: false,
        });
    }

    if let Some(sub) = rest.strip_prefix("vendor/katex/") {
        let segments: Vec<&str> = sub.split('/').collect();
        if segments.iter().any(|segment| !is_safe_segment(segment)) {
            return None;
        }
        let content_type = match extension(sub)? {
            "js" => CONTENT_TYPE_JS,
            "css" => CONTENT_TYPE_CSS,
            "woff2" => CONTENT_TYPE_FONT,
            _ => return None,
        };
        // reference's `/web/vendor/` branch sends no-cache for the whole vendored
        // subtree, including its font files; only `/fonts/` gets max-age.
        return Some(AssetSpec {
            key: rest.to_owned(),
            content_type,
            cache_control: CACHE_NO_CACHE,
            page_csp: false,
        });
    }

    // Flat assets: one file name, one of the three reference web types.
    if rest.contains('/') || !is_safe_segment(rest) {
        return None;
    }
    let content_type = match extension(rest)? {
        "css" => CONTENT_TYPE_CSS,
        "js" => CONTENT_TYPE_JS,
        "svg" => CONTENT_TYPE_SVG,
        _ => return None,
    };
    Some(AssetSpec {
        key: rest.to_owned(),
        content_type,
        cache_control: CACHE_NO_CACHE,
        page_csp: false,
    })
}

/// `/fonts/<name>.woff2`, one file name only (reference's font branch).
fn classify_font_asset(name: &str) -> Option<AssetSpec> {
    if !is_safe_segment(name) || extension(name) != Some("woff2") {
        return None;
    }
    Some(AssetSpec {
        key: format!("fonts/{name}"),
        content_type: CONTENT_TYPE_FONT,
        cache_control: CACHE_FONT,
        page_csp: false,
    })
}

/// A single path segment made of ASCII letters, digits, `_`, `-` and `.`;
/// non-empty and not starting with a dot. `..` is rejected by the caller.
fn is_safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && !segment.starts_with('.')
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn extension(name: &str) -> Option<&str> {
    let (_, extension) = name.rsplit_once('.')?;
    (!extension.is_empty()).then_some(extension)
}

/// reference's locale whitelist: `[a-z]{2,3}(-[A-Z]{2})?\.json`.
fn is_locale_file(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".json") else {
        return false;
    };
    let mut parts = stem.split('-');
    let Some(language) = parts.next() else {
        return false;
    };
    if !(2..=3).contains(&language.len()) || !language.bytes().all(|byte| byte.is_ascii_lowercase())
    {
        return false;
    }
    match parts.next() {
        None => true,
        Some(region) => {
            region.len() == 2
                && region.bytes().all(|byte| byte.is_ascii_uppercase())
                && parts.next().is_none()
        }
    }
}

async fn serve_asset(ui: &WebUi, spec: AssetSpec) -> Response {
    if let Some(asset_dir) = ui.config.asset_dir.as_deref() {
        if let Some(bytes) = read_disk_asset(asset_dir, &spec.key).await {
            return asset_response(&bytes, &spec);
        }
    }
    match embedded_asset(&spec.key) {
        Some(bytes) => asset_response(bytes, &spec),
        None => not_found(),
    }
}

/// Read `key` only when the canonical target is a file inside the canonical
/// web root. The key is already whitelisted; canonicalization is the second
/// line of defense and also catches symlinks that point outside the root.
async fn read_disk_asset(asset_dir: &Path, key: &str) -> Option<Vec<u8>> {
    let base = std::fs::canonicalize(asset_dir).ok()?;
    if !base.is_dir() {
        return None;
    }
    let candidate = std::fs::canonicalize(base.join(key)).ok()?;
    if !candidate.starts_with(&base) || !candidate.is_file() {
        return None;
    }
    tokio::fs::read(candidate).await.ok()
}

fn asset_response(bytes: &[u8], spec: &AssetSpec) -> Response {
    let mut response = Response::new(Body::from(bytes.to_vec()));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(spec.content_type),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(spec.cache_control),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    let length = HeaderValue::from_str(&bytes.len().to_string())
        .expect("a decimal length is a valid header value");
    headers.insert(header::CONTENT_LENGTH, length);
    if spec.page_csp {
        headers.insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static(PAGE_CSP),
        );
    }
    response
}

fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        NOT_FOUND_BODY,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::to_bytes;
    use axum::http::{HeaderMap, Method, Request};
    use tower::ServiceExt;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn header_value(headers: &HeaderMap, name: header::HeaderName) -> Option<&str> {
        headers.get(name).and_then(|value| value.to_str().ok())
    }

    async fn request(app: &Router, method: Method, path: &str) -> Response {
        app.clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("router is infallible")
    }

    async fn get_bytes(app: &Router, path: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
        let response = request(app, Method::GET, path).await;
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .expect("test body fits in limit");
        (status, headers, bytes.to_vec())
    }

    async fn get_text(app: &Router, path: &str) -> (StatusCode, HeaderMap, String) {
        let (status, headers, bytes) = get_bytes(app, path).await;
        (
            status,
            headers,
            String::from_utf8(bytes).expect("text asset is UTF-8"),
        )
    }

    fn assert_asset(headers: &HeaderMap, content_type: &str, cache_control: &str, context: &str) {
        assert_eq!(
            header_value(headers, header::CONTENT_TYPE),
            Some(content_type),
            "{context}: content type"
        );
        assert_eq!(
            header_value(headers, header::CACHE_CONTROL),
            Some(cache_control),
            "{context}: cache control"
        );
        assert_eq!(
            header_value(headers, header::X_CONTENT_TYPE_OPTIONS),
            Some("nosniff"),
            "{context}: nosniff"
        );
        let length = header_value(headers, header::CONTENT_LENGTH)
            .unwrap_or_else(|| panic!("{context}: content length present"))
            .parse::<usize>()
            .expect("content length is decimal");
        assert!(length > 0, "{context}: content length is non-zero");
    }

    /// Minimal SHA-256 for checking embedded bytes against the reference
    /// baseline hashes without adding a crate dependency.
    #[allow(clippy::needless_range_loop)]
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut state: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut message = data.to_vec();
        let bit_len = (data.len() as u64).wrapping_mul(8);
        message.push(0x80);
        while message.len() % 64 != 56 {
            message.push(0);
        }
        message.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in message.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for (index, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
                w[index] = u32::from_be_bytes(*word);
            }
            for index in 16..64 {
                let s0 = w[index - 15].rotate_right(7)
                    ^ w[index - 15].rotate_right(18)
                    ^ (w[index - 15] >> 3);
                let s1 = w[index - 2].rotate_right(17)
                    ^ w[index - 2].rotate_right(19)
                    ^ (w[index - 2] >> 10);
                w[index] = w[index - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[index - 7])
                    .wrapping_add(s1);
            }
            let mut a = state[0];
            let mut b = state[1];
            let mut c = state[2];
            let mut d = state[3];
            let mut e = state[4];
            let mut f = state[5];
            let mut g = state[6];
            let mut h = state[7];
            for index in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[index])
                    .wrapping_add(w[index]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }

        let mut digest = String::with_capacity(64);
        for word in state {
            write!(&mut digest, "{word:08x}").expect("writing to a String cannot fail");
        }
        digest
    }

    /// Route reference serves `path` at, for the embedded-tree coverage test.
    /// `None` marks notice-only files that reference never serves.
    fn bitinf_route_for(path: &str) -> Option<String> {
        if path == "index.html" {
            return Some("/".to_owned());
        }
        if path == "monitor.html" {
            return Some("/api-monitor".to_owned());
        }
        if let Some(name) = path.strip_prefix("fonts/") {
            return name.ends_with(".woff2").then(|| format!("/fonts/{name}"));
        }
        if path.starts_with("locales/") && path.ends_with(".json") {
            return Some(format!("/web/{path}"));
        }
        if let Some(sub) = path.strip_prefix("vendor/katex/") {
            let served_type =
                sub.ends_with(".js") || sub.ends_with(".css") || sub.ends_with(".woff2");
            return served_type.then(|| format!("/web/{path}"));
        }
        if !path.contains('/')
            && (path.ends_with(".css") || path.ends_with(".js") || path.ends_with(".svg"))
        {
            return Some(format!("/web/{path}"));
        }
        None
    }

    fn baseline_asset_bytes(path: &str, bytes: &[u8]) -> Vec<u8> {
        if path.ends_with(".woff2") {
            return bytes.to_vec();
        }
        let mut normalized = Vec::with_capacity(bytes.len());
        let mut index = 0usize;
        while index < bytes.len() {
            if bytes[index] == b'\r' && index + 1 < bytes.len() && bytes[index + 1] == b'\n' {
                index += 1;
                continue;
            }
            normalized.push(bytes[index]);
            index += 1;
        }
        normalized
    }

    #[test]
    fn embedded_tree_matches_bitinf_baseline() {
        // reference 4f07a6b1 terminal/serve/web: 55 files.
        assert_eq!(EMBEDDED_ASSETS.len(), 55);
        for pair in EMBEDDED_ASSETS.windows(2) {
            assert!(
                pair[0].path < pair[1].path,
                "{} must sort before {}",
                pair[0].path,
                pair[1].path
            );
        }
        for asset in EMBEDDED_ASSETS {
            assert_eq!(
                embedded_asset(asset.path),
                Some(asset.bytes),
                "{} must be found by binary search",
                asset.path
            );
        }
        assert!(embedded_asset("not-present.js").is_none());

        // SHA-256 over sorted (path "\0" sha256-hex(bytes) "\n") records.
        let mut aggregate = Vec::new();
        for asset in EMBEDDED_ASSETS {
            let normalized = baseline_asset_bytes(asset.path, asset.bytes);
            aggregate.extend_from_slice(asset.path.as_bytes());
            aggregate.push(0);
            aggregate.extend_from_slice(sha256_hex(&normalized).as_bytes());
            aggregate.push(b'\n');
        }
        assert_eq!(
            sha256_hex(&aggregate),
            "66f807b624c7a22eb35838568816ca4d472156eae18231009fc6e563b883d859"
        );

        // Core assets checked individually against the reference baseline files.
        for (path, expected) in [
            (
                "index.html",
                "78f6ed30839dc742aec1f56ec40d730c8440f801aa1d7968468e9baffa54eba3",
            ),
            (
                "monitor.html",
                "3a9a5f27ab25446e9d58c5b6a307f02150d5376c2ff8d31ef0801662e7467e7d",
            ),
            (
                "app.js",
                "d4b21511548006f86c770e5e7669d5059a0d9df0ca2d810021774ed12206a9cf",
            ),
            (
                "app.css",
                "b8909cb7c8a31fc03e70d8267661dce7ad29d30a17dd924f721bb8d76b39f981",
            ),
            (
                "tokens.css",
                "83e8688ddb360f7a9c92c2b27a2e0c4a304c9274da55268f918b8da31fea432b",
            ),
            (
                "components.css",
                "8c95f5267b11f454c3284c27f0989ee402c88a8b401378929cad802c32621d73",
            ),
            (
                "i18n.js",
                "1e5d2b086fc52175e76144c347ccac6f3e0743b4fdf2736a4b9cc7b05d446856",
            ),
            (
                "preview.js",
                "f0b834eaad0642d539d66df20b986ca92a56568b46e7b4168dde32cde99c760c",
            ),
            (
                "math.js",
                "c9aa3bdf1bc92991e06e72a7714f24971d1e38a2cd536c35ce7596f139c5c890",
            ),
            (
                "math-adapter.js",
                "205d0dcfc7055ca18cc428c957ea25c4b804f64cac96b847d1b7641839c3d430",
            ),
            (
                "history.js",
                "e6c7cfe8cb8b5e4cf8e1aee67f58ff28307b7a93f162454506b81dfd4025b3c2",
            ),
            (
                "chatstore.js",
                "0d1bd35e73dc8b012768dff9f32a5536fd907e3f2753a5c0ec48448187ed0eb1",
            ),
            (
                "ime.js",
                "cc633a702611d69f06497c1050a52f31a5b8b868ccb3742945c65488dab1861f",
            ),
            (
                "experts.js",
                "dd4162947918b788c941daff6442a70cfa3bf74cc64ee92009878e3942a7bf62",
            ),
            (
                "chats-ui.js",
                "4bde685af0378910007050eab6af2c2fafbd80323d02b25482b98c0005cd8ab7",
            ),
            (
                "monitor.js",
                "1b1b2217e34fd9e2a1b99755d072d56786f9868a54c0c17b80f6b9d5547e4ab5",
            ),
            (
                "favicon.svg",
                "51a9a37beb1be2c061c7889feb7d129591cf572041bdf759f0d4fc679494b534",
            ),
            (
                "sprite.svg",
                "5a08860b858b8176bcaf7a5de79241b72a0bc0fe60cf1ee14c11bbc74cf1fcf1",
            ),
            (
                "locales/en.json",
                "4e31a6f9ee12d422825766990b34a6bac976c862ce8233b31924fa8e13f24578",
            ),
            (
                "locales/zh.json",
                "3d67ccdbc6ff11f3a1ce32d24ad472de511cebf5d46f6fb9b17f2144dcd08293",
            ),
            (
                "fonts/outfit-latin-wght.woff2",
                "6c18d579fd87c3776be068b762cbc83fde3acb543d49eabd3ade842eb987e887",
            ),
            (
                "vendor/katex/dist/katex.min.js",
                "103a53763cc033bba8d175bf3f0ba597c3505c9b6747dd3f2c7bc2a6bfcc8ae7",
            ),
            (
                "vendor/katex/dist/katex.min.css",
                "864f909fc1f3da0f140321d0e277ac0a444d8909e072cdbf174bcea93b95c089",
            ),
        ] {
            let bytes = embedded_asset(path).unwrap_or_else(|| panic!("{path} is embedded"));
            let normalized = baseline_asset_bytes(path, bytes);
            assert_eq!(sha256_hex(&normalized), expected, "{path} baseline SHA-256");
        }
    }

    #[tokio::test]
    async fn embedded_assets_are_served_on_bitinf_routes() {
        let app = router::<()>();
        let mut served = 0;
        let mut notices = 0;

        for asset in EMBEDDED_ASSETS {
            let Some(route) = bitinf_route_for(asset.path) else {
                assert!(
                    matches!(
                        asset.path,
                        "fonts/OFL.txt" | "vendor/katex/LICENSE" | "vendor/katex/PROVENANCE.json"
                    ),
                    "unexpected unroutable asset {}",
                    asset.path
                );
                notices += 1;
                continue;
            };
            let (status, headers, bytes) = get_bytes(&app, &route).await;
            assert_eq!(status, StatusCode::OK, "{} -> {route}", asset.path);
            assert_eq!(bytes.as_slice(), asset.bytes, "{} -> {route}", asset.path);
            assert_eq!(
                header_value(&headers, header::CONTENT_TYPE),
                Some(asset.content_type),
                "{} -> {route}: content type",
                asset.path
            );
            assert_eq!(
                header_value(&headers, header::X_CONTENT_TYPE_OPTIONS),
                Some("nosniff"),
                "{} -> {route}: nosniff",
                asset.path
            );
            let expected_cache = if asset.path.starts_with("fonts/") {
                CACHE_FONT
            } else {
                CACHE_NO_CACHE
            };
            assert_eq!(
                header_value(&headers, header::CACHE_CONTROL),
                Some(expected_cache),
                "{} -> {route}: cache control",
                asset.path
            );
            let expected_csp = (asset.path == "index.html").then_some(PAGE_CSP);
            assert_eq!(
                header_value(&headers, header::CONTENT_SECURITY_POLICY),
                expected_csp,
                "{} -> {route}: CSP",
                asset.path
            );
            served += 1;
        }

        // 55 files minus the three notice/license files that reference does not
        // expose through its static whitelists.
        assert_eq!(served, 52);
        assert_eq!(notices, 3);
    }

    #[tokio::test]
    async fn embedded_aliases_and_page_headers() {
        let app = router::<()>();
        let index = embedded_asset("index.html").expect("index.html embedded");

        for path in ["/", "/index.html"] {
            let (status, headers, bytes) = get_bytes(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(bytes.as_slice(), index, "{path}: reference index.html");
            assert_asset(&headers, CONTENT_TYPE_HTML, CACHE_NO_CACHE, path);
            assert_eq!(
                header_value(&headers, header::CONTENT_SECURITY_POLICY),
                Some(PAGE_CSP),
                "{path}: page CSP"
            );
        }

        let monitor = embedded_asset("monitor.html").expect("monitor.html embedded");
        let (status, headers, bytes) = get_bytes(&app, "/api-monitor").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_slice(), monitor);
        assert_asset(&headers, CONTENT_TYPE_HTML, CACHE_NO_CACHE, "/api-monitor");
        assert_eq!(
            header_value(&headers, header::CONTENT_SECURITY_POLICY),
            None,
            "/api-monitor has no root-page CSP"
        );

        for (path, key, content_type) in [
            ("/app.js", "app.js", CONTENT_TYPE_JS),
            ("/web/app.js", "app.js", CONTENT_TYPE_JS),
            ("/app.css", "app.css", CONTENT_TYPE_CSS),
            ("/index.css", "app.css", CONTENT_TYPE_CSS),
            ("/web/app.css", "app.css", CONTENT_TYPE_CSS),
            ("/favicon.svg", "favicon.svg", CONTENT_TYPE_SVG),
            ("/web/favicon.svg", "favicon.svg", CONTENT_TYPE_SVG),
        ] {
            let expected = embedded_asset(key).expect("alias target embedded");
            let (status, headers, bytes) = get_bytes(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(bytes.as_slice(), expected, "{path}: {key}");
            assert_asset(&headers, content_type, CACHE_NO_CACHE, path);
            assert_eq!(
                header_value(&headers, header::CONTENT_SECURITY_POLICY),
                None,
                "{path}: CSP only on the page"
            );
        }
    }

    #[tokio::test]
    async fn whitelisted_but_unroutable_paths_return_404() {
        let app = router::<()>();
        for path in [
            "/web/monitor.html",
            "/web/vendor/katex/LICENSE",
            "/web/vendor/katex/PROVENANCE.json",
            "/web/locales/missing.json",
            "/web/unknown.js",
            "/web/OFL.txt",
            "/fonts/OFL.txt",
            "/fonts/unknown.woff2",
        ] {
            let (status, headers, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(
                header_value(&headers, header::CONTENT_TYPE),
                Some("application/json"),
                "{path}: JSON miss"
            );
            assert_eq!(text, NOT_FOUND_BODY, "{path}: miss body");
        }

        // Notice files are embedded with the tree but never served.
        for path in ["/web/fonts/OFL.txt", "/web/vendor/katex/README"] {
            let (status, _, _) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
        }

        for path in ["/logo.png", "/web", "/web/"] {
            let response = request(&app, Method::GET, path).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        }
    }

    #[tokio::test]
    async fn head_matches_get_headers_and_post_is_rejected() {
        let app = router::<()>();

        let response = request(&app, Method::HEAD, "/").await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            header_value(response.headers(), header::CONTENT_TYPE),
            Some(CONTENT_TYPE_HTML)
        );
        assert_eq!(
            header_value(response.headers(), header::CONTENT_SECURITY_POLICY),
            Some(PAGE_CSP)
        );
        let length = header_value(response.headers(), header::CONTENT_LENGTH)
            .expect("HEAD carries content length")
            .parse::<usize>()
            .expect("decimal length");
        assert!(length > 0);
        let bytes = to_bytes(response.into_body(), 1024)
            .await
            .expect("HEAD body is readable");
        assert!(bytes.is_empty(), "HEAD has no body");

        let response = request(&app, Method::POST, "/app.js").await;
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn traversal_and_disallowed_paths_are_rejected() {
        let app = router::<()>();

        // Percent-encoded names stay inside the `/web/{*path}` / `/fonts/{*path}`
        // routes and must be rejected by the whitelist itself.
        for path in [
            "/web/..%2fCargo.toml",
            "/web/%2e%2e/Cargo.toml",
            "/web/%2e%2e%2fCargo.toml",
            "/web/..%5CCargo.toml",
            "/web/locales/..%2f..%2fCargo.toml",
            "/web/locales/EN.json",
            "/web/vendor/katex/%2e%2e/%2e%2e/Cargo.toml",
            "/web/vendor/katex/dist/..%2f..%2f..%2fCargo.toml",
            "/web/app.js%00.css",
            "/web/Cargo.toml",
            "/web/index.html",
            "/web//etc/passwd",
            "/web/%2fetc%2fpasswd",
            "/fonts/..%2fCargo.toml",
            "/fonts/outfit-latin-wght.woff2%00.txt",
            "/fonts/nested/outfit.woff2",
        ] {
            let (status, headers, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(
                header_value(&headers, header::CONTENT_TYPE),
                Some("application/json"),
                "{path}: JSON miss"
            );
            assert_eq!(text, NOT_FOUND_BODY, "{path}: miss body");
            assert!(!text.contains("[package]"), "{path}: no file disclosure");
        }

        // Raw dot segments may be handled by the router before our handler;
        // either way the request ends in a 404 and never reads a file.
        for path in [
            "/web/../Cargo.toml",
            "/web/../../Cargo.toml",
            "/../Cargo.toml",
        ] {
            let response = request(&app, Method::GET, path).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        }

        // The classifier rejects these even when a client presents them in a
        // form the HTTP URI parser would not carry verbatim.
        for path in [
            "/web/..\\Cargo.toml",
            "/web/app.js\0.css",
            "/web/Cargo.toml",
            "/fonts/..\\Cargo.toml",
        ] {
            assert!(
                classify_asset_path(path).is_none(),
                "{path} must not classify as an asset"
            );
        }
    }

    struct TempWebDir {
        root: PathBuf,
        web: PathBuf,
    }

    impl TempWebDir {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "bitinf-web-ui-test-{}-{}",
                std::process::id(),
                TEMP_COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            let web = root.join("web");
            std::fs::create_dir_all(&web).expect("create temp web dir");
            Self { root, web }
        }

        fn write(&self, relative: &str, content: &str) {
            let path = self.web.join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create fixture parent");
            }
            std::fs::write(path, content).expect("write fixture asset");
        }
    }

    impl Drop for TempWebDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[tokio::test]
    async fn disk_override_serves_whitelisted_bitinf_assets() {
        let fixture = TempWebDir::new();
        fixture.write("index.html", "<!doctype html><title>disk-index</title>");
        fixture.write("monitor.html", "<!doctype html><title>disk-monitor</title>");
        fixture.write("app.js", "console.log(\"disk-app\");");
        fixture.write("app.css", "body { color: red; }");
        fixture.write("tokens.css", ":root { --disk-token: 1; }");
        fixture.write(
            "favicon.svg",
            "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>",
        );
        fixture.write("locales/en.json", "{\"hello\":\"world\"}");
        fixture.write("locales/pt-BR.json", "{\"hello\":\"mundo\"}");
        fixture.write(
            "vendor/katex/dist/katex.min.js",
            "window.katex = { version: \"disk\" };",
        );
        fixture.write("vendor/katex/dist/katex.min.css", ".katex { color: blue; }");
        fixture.write(
            "vendor/katex/dist/fonts/KaTeX_Main-Regular.woff2",
            "fake-katex-font",
        );
        fixture.write("fonts/outfit-latin-wght.woff2", "fake-outfit-font");

        let app = router_with_config::<()>(WebUiConfig::with_asset_dir(&fixture.web));

        let (status, headers, text) = get_text(&app, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert_asset(&headers, CONTENT_TYPE_HTML, CACHE_NO_CACHE, "/");
        assert_eq!(
            header_value(&headers, header::CONTENT_SECURITY_POLICY),
            Some(PAGE_CSP)
        );
        assert!(text.contains("disk-index"));

        let (status, headers, text) = get_text(&app, "/api-monitor").await;
        assert_eq!(status, StatusCode::OK);
        assert_asset(&headers, CONTENT_TYPE_HTML, CACHE_NO_CACHE, "/api-monitor");
        assert_eq!(
            header_value(&headers, header::CONTENT_SECURITY_POLICY),
            None
        );
        assert!(text.contains("disk-monitor"));

        for path in ["/web/app.js", "/app.js"] {
            let (status, headers, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_asset(&headers, CONTENT_TYPE_JS, CACHE_NO_CACHE, path);
            assert!(text.contains("disk-app"), "{path}: disk overrides embedded");
        }
        for path in ["/web/app.css", "/app.css", "/index.css"] {
            let (status, headers, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_asset(&headers, CONTENT_TYPE_CSS, CACHE_NO_CACHE, path);
            assert!(
                text.contains("color: red"),
                "{path}: disk overrides embedded"
            );
        }

        let (status, headers, text) = get_text(&app, "/web/tokens.css").await;
        assert_eq!(status, StatusCode::OK);
        assert_asset(&headers, CONTENT_TYPE_CSS, CACHE_NO_CACHE, "tokens.css");
        assert!(text.contains("--disk-token"));

        let (status, headers, _) = get_text(&app, "/web/favicon.svg").await;
        assert_eq!(status, StatusCode::OK);
        assert_asset(&headers, CONTENT_TYPE_SVG, CACHE_NO_CACHE, "favicon.svg");

        for path in ["/web/locales/en.json", "/web/locales/pt-BR.json"] {
            let (status, headers, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_asset(&headers, CONTENT_TYPE_JSON, CACHE_NO_CACHE, path);
            assert!(text.contains("hello"), "{path}: locale content");
        }

        for (path, content_type) in [
            ("/web/vendor/katex/dist/katex.min.js", CONTENT_TYPE_JS),
            ("/web/vendor/katex/dist/katex.min.css", CONTENT_TYPE_CSS),
            (
                "/web/vendor/katex/dist/fonts/KaTeX_Main-Regular.woff2",
                CONTENT_TYPE_FONT,
            ),
        ] {
            let (status, headers, _) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_asset(&headers, content_type, CACHE_NO_CACHE, path);
        }

        let (status, headers, _) = get_text(&app, "/fonts/outfit-latin-wght.woff2").await;
        assert_eq!(status, StatusCode::OK);
        assert_asset(&headers, CONTENT_TYPE_FONT, CACHE_FONT, "/fonts/...");

        for path in [
            "/web/missing.js",
            "/web/locales/EN.json",
            "/web/index.html",
            "/web/monitor.html",
            "/web/vendor/katex/LICENSE",
        ] {
            let (status, _, text) = get_text(&app, path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(text, NOT_FOUND_BODY, "{path}");
        }
    }

    #[tokio::test]
    async fn disk_override_rejects_symlink_escape_and_missing_dir_falls_back() {
        let fixture = TempWebDir::new();
        fixture.write("index.html", "<!doctype html><title>disk-index</title>");
        fixture.write("app.js", "console.log(\"disk-app\");");
        fixture.write("locales/en.json", "{\"hello\":\"world\"}");
        std::fs::write(
            fixture.root.join("secret.js"),
            "TOP_SECRET_OUTSIDE_WEB_ROOT",
        )
        .expect("write sibling secret");

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(fixture.root.join("secret.js"), fixture.web.join("leak.js"))
                .expect("create escaping symlink");
        }

        let app = router_with_config::<()>(WebUiConfig::with_asset_dir(&fixture.web));

        #[cfg(unix)]
        {
            let (status, headers, text) = get_text(&app, "/web/leak.js").await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            assert_eq!(
                header_value(&headers, header::CONTENT_TYPE),
                Some("application/json")
            );
            assert_eq!(text, NOT_FOUND_BODY);
            assert!(!text.contains("TOP_SECRET"));
        }

        for path in [
            "/web/../secret.js",
            "/web/%2e%2e/secret.js",
            "/web/..%2fsecret.js",
            "/web/locales/..%2f..%2fsecret.js",
            "/fonts/..%2fsecret.js",
        ] {
            let response = request(&app, Method::GET, path).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
            let body = to_bytes(response.into_body(), 1024 * 1024)
                .await
                .expect("read miss body");
            assert!(
                !String::from_utf8_lossy(&body).contains("TOP_SECRET"),
                "{path}: must not disclose outside files"
            );
        }

        // A missing dev directory falls back to the embedded tree.
        let missing = router_with_config::<()>(WebUiConfig::with_asset_dir(
            fixture.root.join("does-not-exist"),
        ));
        let (status, _, bytes) = get_bytes(&missing, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_slice(), embedded_asset("index.html").unwrap());
        let (status, _, bytes) = get_bytes(&missing, "/api-monitor").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_slice(), embedded_asset("monitor.html").unwrap());
        let (status, _, bytes) = get_bytes(&missing, "/web/locales/en.json").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_slice(), embedded_asset("locales/en.json").unwrap());
        let (status, _, _) = get_text(&missing, "/web/unknown.js").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn env_value_parsing_ignores_empty_and_keeps_paths() {
        assert_eq!(asset_dir_from_value(None), None);
        assert_eq!(asset_dir_from_value(Some(OsString::from(""))), None);
        assert_eq!(
            asset_dir_from_value(Some(OsString::from("/tmp/bitinf-web"))),
            Some(PathBuf::from("/tmp/bitinf-web"))
        );

        assert_eq!(WebUiConfig::default().asset_dir, None);
        assert_eq!(WebUiConfig::with_asset_dir("").asset_dir, None);
        assert_eq!(
            WebUiConfig::with_asset_dir("/tmp/bitinf-web").asset_dir,
            Some(PathBuf::from("/tmp/bitinf-web"))
        );
    }

    #[tokio::test]
    async fn server_router_keeps_web_ui_public_when_api_keys_are_configured() {
        use crate::auth::parse_api_key_policies;
        use crate::middleware::AuthState;
        use crate::server::{router as server_router, AppState};

        let parsed = parse_api_key_policies(
            r#"{"alpha": {"name": "alpha-key", "max_concurrent": 2}}"#,
            4,
        )
        .expect("valid api key fixture");
        let state = AppState::default().with_auth(AuthState::new(parsed.policies));
        let app = server_router(state);

        let (status, headers, bytes) = get_bytes(&app, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            header_value(&headers, header::CONTENT_TYPE),
            Some(CONTENT_TYPE_HTML)
        );
        assert_eq!(bytes.as_slice(), embedded_asset("index.html").unwrap());

        let (status, _, bytes) = get_bytes(&app, "/api-monitor").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_slice(), embedded_asset("monitor.html").unwrap());

        let response = request(&app, Method::GET, "/v1/models").await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn app_js_metrics_poll_accepts_prometheus_and_json_fallback() {
        let js = String::from_utf8_lossy(embedded_asset("app.js").expect("app.js embedded"));
        assert!(js.contains("readMetricsResponse"));
        assert!(js.contains("metricsFromPrometheus"));
        assert!(js.contains("bitinf_service_info"));
        assert!(js.contains("bitinf_engine_loaded"));
        assert!(js.contains("v1/status"));
        assert!(js.contains("await readMetricsResponse(r)"));
    }
}
