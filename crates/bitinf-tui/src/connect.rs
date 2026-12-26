//! Connect view helpers ported from BitInf's `launch/monitor_ext.py`.
//!
//! The reference view keeps the endpoint/key section deliberately small:
//!
//! * the key is shown as its first 10 characters plus four mask glyphs until
//!   `k` reveals it (an empty key is shown as `off`);
//! * the local URL and every other reachable URL are listed with `/v1`;
//! * the compact layout (height < 24 or width < 70) folds the local endpoint
//!   into the "Connect an app" line and moves the Anthropic note.
//!
//! Only the info-dependent lines live here so the monitor shell can render
//! them with ratatui while the tests stay deterministic and terminal-free.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::shell::{BRAND, HARNESS_API_KEY_ENV};
use serde_json::{json, Map, Value};

/// Glyphs appended to a masked key in the Connect view.
pub const KEY_MASK: &str = "••••";
/// Number of leading key characters kept in the masked view.
pub const KEY_PREFIX_CHARS: usize = 10;
/// Local address used when an info payload carries no URL at all.
pub const DEFAULT_LOCAL_URL: &str = "http://127.0.0.1:8080";
/// Model name shown when the info payload has no model.
pub const DEFAULT_MODEL: &str = "bitinf";
/// Context size reported when an info payload has no context.
pub const DEFAULT_CONTEXT: u32 = 32768;
/// Width below which the Connect view uses its compact layout.
pub const COMPACT_WIDTH: usize = 70;
/// Height below which the Connect view uses its compact layout.
pub const COMPACT_HEIGHT: usize = 24;

/// Launch information rendered by the Connect view.
///
/// Field names follow BitInf's launch info dictionary: `url` is the primary
/// (local) address, `urls` are the addresses clients can reach, `lan_url` is
/// the optional LAN address advertised by the launch, and `key`, `model` and
/// `context` describe the running model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConnectInfo {
    pub url: String,
    pub urls: Vec<String>,
    pub lan_url: Option<String>,
    pub key: Option<String>,
    pub model: Option<String>,
    pub context: Option<u32>,
}

/// The server root: the URL without a trailing slash or trailing `/v1`.
///
/// Mirrors `harness.server_root` so a URL copied from an OpenAI-style client
/// setup does not turn into `.../v1/v1`.
pub fn server_root(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3 && bytes[bytes.len() - 3..].eq_ignore_ascii_case(b"/v1") {
        trimmed[..trimmed.len() - 3]
            .trim_end_matches('/')
            .to_string()
    } else {
        trimmed.to_string()
    }
}

/// A reachable OpenAI-compatible endpoint: the server root followed by `/v1`.
pub fn api_url(url: &str) -> String {
    format!("{}/v1", server_root(url))
}

/// Mask a key exactly like the Connect view: 10 leading characters plus four
/// mask glyphs, `off` when there is no key, or the whole key when revealed.
///
/// Matching Python's `key[:10]` counts characters, not bytes, so a non-ASCII
/// key is still cut on a character boundary.
pub fn mask_key(key: &str, show_key: bool) -> String {
    if show_key {
        return key.to_string();
    }
    if key.is_empty() {
        return "off".to_string();
    }
    let prefix: String = key.chars().take(KEY_PREFIX_CHARS).collect();
    format!("{prefix}{KEY_MASK}")
}

/// The `k` hint that follows the key on the Connect view.
pub fn key_toggle_hint(show_key: bool) -> &'static str {
    if show_key {
        "(k hide)"
    } else {
        "(k show)"
    }
}

/// Cut one line to `width` characters with a trailing ellipsis, matching the
/// reference `fit` helper instead of wrapping onto the next row.
pub fn fit_line(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    let keep = width.saturating_sub(1).max(1);
    let mut out: String = text.chars().take(keep).collect();
    out.push('…');
    out
}

impl ConnectInfo {
    fn root_or_default(candidate: &str) -> String {
        server_root(candidate)
    }

    /// Raw primary address, falling back to the first entry in `urls`, then to
    /// the historical local default when the payload has no address at all.
    pub fn primary_url(&self) -> String {
        let raw = self.url.trim();
        if !raw.is_empty() {
            return raw.to_string();
        }
        if let Some(first) = self.urls.iter().map(|u| u.trim()).find(|u| !u.is_empty()) {
            return first.to_string();
        }
        DEFAULT_LOCAL_URL.to_string()
    }

    /// Normalized local endpoint (no trailing slash, no trailing `/v1`).
    pub fn local_endpoint(&self) -> String {
        Self::root_or_default(&self.primary_url())
    }

    /// Normalized LAN endpoint.
    ///
    /// `lan_url` wins when it is present and differs from the local endpoint.
    /// When it is absent or equal to the local endpoint, the first other entry
    /// in `urls` is used: BitInf's LAN launches put the LAN address at
    /// `urls[1]`, and older payloads may populate only `urls`.
    pub fn lan_endpoint(&self) -> Option<String> {
        let local = self.local_endpoint();
        if let Some(lan) = self.lan_url.as_deref().map(str::trim) {
            if !lan.is_empty() {
                let root = Self::root_or_default(lan);
                if root != local {
                    return Some(root);
                }
            }
        }
        self.urls
            .iter()
            .map(|u| Self::root_or_default(u))
            .find(|root| !root.is_empty() && *root != local)
    }

    /// All reachable endpoints, local first, then LAN, then any remaining
    /// `urls` entries. Trailing slashes and `/v1` are normalized away and
    /// duplicates keep their first position.
    pub fn endpoints(&self) -> Vec<String> {
        let mut out = Vec::new();
        let local = self.local_endpoint();
        out.push(local);
        if let Some(lan) = self.lan_endpoint() {
            if !out.contains(&lan) {
                out.push(lan);
            }
        }
        for root in self.urls.iter().map(|u| Self::root_or_default(u)) {
            if !root.is_empty() && !out.contains(&root) {
                out.push(root);
            }
        }
        out
    }

    /// Reachable endpoints after the local one (the "also reachable at" list
    /// in the full layout, `Also ...` in the compact one).
    pub fn alternate_endpoints(&self) -> Vec<String> {
        self.endpoints().into_iter().skip(1).collect()
    }

    /// Every reachable OpenAI-compatible URL (`<endpoint>/v1`), local first.
    pub fn reachable_v1_urls(&self) -> Vec<String> {
        self.endpoints().iter().map(|u| api_url(u)).collect()
    }

    /// Model name shown by the view; empty and missing names become `bitinf`.
    pub fn model_name(&self) -> &str {
        match self.model.as_deref() {
            Some(model) if !model.is_empty() => model,
            _ => DEFAULT_MODEL,
        }
    }

    /// Context size used by the harness setup, with BitInf's default.
    pub fn context_size(&self) -> u32 {
        match self.context {
            Some(context) if context > 0 => context,
            _ => DEFAULT_CONTEXT,
        }
    }

    /// Key exactly as stored in the info payload (`""` when absent).
    pub fn key_value(&self) -> &str {
        self.key.as_deref().unwrap_or("")
    }

    /// Key part of the Connect view for the current reveal toggle.
    pub fn shown_key(&self, show_key: bool) -> String {
        mask_key(self.key_value(), show_key)
    }

    /// Header for the Connect view, with the state badge when it fits.
    ///
    /// The state word is passed in by the monitor (`[LIVE]`, `[STALE]`, ...),
    /// keeping this helper independent of network state.
    pub fn header_line(&self, state: &str, width: usize) -> String {
        let head = format!("{}  Connect   {}", BRAND, self.primary_url());
        let head_len = head.chars().count();
        let state_len = state.chars().count();
        if head_len + state_len + 2 <= width {
            let pad = width.saturating_sub(head_len + state_len).max(2);
            format!("{head}{}{state}", " ".repeat(pad))
        } else {
            fit_line(&head, width)
        }
    }
}

/// Deterministic text lines of the Connect view for the supplied layout.
///
/// This is the info-dependent section of BitInf's `connect_text`:
///
/// * compact: one "Connect an app ... key ... (k show|hide)" line;
/// * full: "Connect an app", the URL/model/key line (the model is dropped
///   first when the line is too long), and the Anthropic note;
/// * then one "Also .../v1" or "also reachable at .../v1" line per alternate
///   endpoint (LAN included).
///
/// Each line is already fitted to `width`; indentation matches the reference
/// view, including the parentheses around the toggle hint.
pub fn connect_lines(
    info: &ConnectInfo,
    width: usize,
    compact: bool,
    show_key: bool,
) -> Vec<String> {
    let local = info.local_endpoint();
    let shown = info.shown_key(show_key);
    let toggle = key_toggle_hint(show_key);
    let mut lines = Vec::new();

    if compact {
        let line = format!("Connect an app  {local}/v1  key {shown} {toggle}");
        lines.push(fit_line(&line, width));
    } else {
        lines.push("Connect an app".to_string());
        let budget = width.saturating_sub(9);
        let mut line = format!(
            "     URL {local}/v1    model {}    key {shown}  ",
            info.model_name()
        );
        if line.chars().count() > budget {
            // The model name goes first; the address and the key stay.
            line = format!("     URL {local}/v1    key {shown}  ");
        }
        lines.push(format!("{}{toggle}", fit_line(&line, budget)));
        lines.push(fit_line(
            &format!("     Claude Code and other Anthropic apps use {local} (no /v1)"),
            width,
        ));
    }

    let label = if compact {
        "Also "
    } else {
        "     also reachable at "
    };
    for endpoint in info.alternate_endpoints() {
        lines.push(fit_line(&format!("{label}{endpoint}/v1"), width));
    }
    lines
}

/// [`connect_lines`] with the compact decision made from the terminal size.
///
/// BitInf uses the compact layout when `height < 24` or `width < 70`.
pub fn connect_lines_for_size(
    info: &ConnectInfo,
    width: usize,
    height: usize,
    show_key: bool,
) -> Vec<String> {
    let compact = height < COMPACT_HEIGHT || width < COMPACT_WIDTH;
    connect_lines(info, width, compact, show_key)
}

/// One application that BitInf can configure for the running server.
///
/// The catalogue mirrors the reference `launch/harness.py` ordering and the
/// user-visible columns of the Connect view (works with, vendor tested). The
/// previews are compact, deterministic excerpts: the full reference writers
/// merge settings into existing files and are outside this read-only TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectApp {
    pub id: &'static str,
    pub title: &'static str,
    pub speaks: &'static str,
    pub tested: &'static str,
    pub built_in: bool,
    /// Primary file the reference harness would configure, or `None` when the
    /// app is built into the BitInf desktop shell.
    pub config_path: Option<&'static str>,
}

/// Applications shown by the Connect tab, in reference order.
pub const CONNECT_APPS: &[ConnectApp] = &[
    ConnectApp {
        id: "opencode",
        title: "OpenCode",
        speaks: "chat + tools",
        tested: "opencode 2.2.3",
        built_in: false,
        config_path: Some("~/.config/opencode/opencode.json"),
    },
    ConnectApp {
        id: "codex",
        title: "Codex CLI",
        speaks: "responses + tools",
        tested: "codex-cli 0.163.0",
        built_in: false,
        config_path: Some("~/.codex/config.toml"),
    },
    ConnectApp {
        id: "claude-code",
        title: "Claude Code",
        speaks: "messages + tools",
        tested: "Claude Code 2.1.302",
        built_in: false,
        config_path: Some("~/.claude/settings.json"),
    },
    ConnectApp {
        id: "cline",
        title: "Cline",
        speaks: "chat + tools",
        tested: "Cline 3.17",
        built_in: false,
        config_path: Some("~/.cline/bitinf-provider.json"),
    },
    ConnectApp {
        id: "omp",
        title: "oh-my-pi (omp)",
        speaks: "chat + tools",
        tested: "omp 18.11.2",
        built_in: false,
        config_path: Some("~/.omp/agent/models.yml"),
    },
    ConnectApp {
        id: "pi",
        title: "pi (pi.dev)",
        speaks: "chat + tools",
        tested: "pi 0.74.2",
        built_in: false,
        config_path: Some("~/.pi/agent/models.json"),
    },
    ConnectApp {
        id: "hermes",
        title: "Hermes Agent",
        speaks: "chat + tools",
        tested: "Hermes Agent 2026.9.24",
        built_in: false,
        config_path: Some("~/.hermes/config.yaml"),
    },
    ConnectApp {
        id: "openclaw",
        title: "OpenClaw",
        speaks: "chat + tools",
        tested: "OpenClaw 2026.10.4",
        built_in: false,
        config_path: Some("~/.openclaw/openclaw.json"),
    },
    ConnectApp {
        id: "deepseek-harness",
        title: "DeepSeek Harness",
        speaks: "the BitInf app",
        tested: "DSH 0.2.1-alpha.3",
        built_in: true,
        config_path: None,
    },
];

/// Number of Connect applications, always at least one.
pub fn connect_app_count() -> usize {
    CONNECT_APPS.len().max(1)
}

/// The selected Connect application, wrapping any index.
pub fn connect_app(index: usize) -> &'static ConnectApp {
    &CONNECT_APPS[index % connect_app_count()]
}

/// The vendor-tested label shown in the Connect table.
pub fn app_tested(app: &ConnectApp) -> &'static str {
    if app.built_in {
        "built into BitInf"
    } else {
        app.tested
    }
}

const PLACEHOLDER_KEY: &str = "bitinf-local";
const OUTPUT_CAP: u32 = 4096;
const TESTED_CONTEXT: u32 = 32768;
const COMPACT_AT: u32 = 15000;
const CHECK_TIMEOUT: Duration = Duration::from_secs(30);

/// The running server values a harness config is rendered against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessTarget {
    pub url: String,
    pub key: String,
    pub model: String,
    pub context: u32,
    pub vision: bool,
}

impl HarnessTarget {
    pub fn base(&self) -> String {
        format!("{}/v1", self.url.trim_end_matches('/'))
    }

    pub fn input_limit(&self) -> u32 {
        self.context.saturating_sub(self.output_cap()).max(1024)
    }

    pub fn output_cap(&self) -> u32 {
        OUTPUT_CAP.max(self.context / 8)
    }
}

/// One file the reference harness would write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessFile {
    pub path: String,
    pub kind: &'static str,
    pub merge: bool,
    pub text: String,
}

/// The complete rendered setup for one application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessConfig {
    pub files: Vec<HarnessFile>,
    pub env: Vec<(String, String)>,
    pub limits: Vec<String>,
    pub run: &'static str,
    pub install: &'static str,
}

/// The result of writing one harness file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOutcome {
    pub path: PathBuf,
    pub backup: Option<PathBuf>,
    pub action: &'static str,
}

/// The result of one prompt/tool check against the running server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub fn harness_target(info: &ConnectInfo) -> HarnessTarget {
    let key = info.key_value();
    HarnessTarget {
        url: server_root(&info.primary_url()),
        key: if key.is_empty() {
            PLACEHOLDER_KEY.to_string()
        } else {
            key.to_string()
        },
        model: info.model_name().to_string(),
        context: info.context_size(),
        vision: false,
    }
}

fn compact_at(t: &HarnessTarget) -> u32 {
    let tested_limit = TESTED_CONTEXT - OUTPUT_CAP;
    COMPACT_AT
        .max((u64::from(t.input_limit()) * u64::from(COMPACT_AT) / u64::from(tested_limit)) as u32)
}

fn is_hy4(t: &HarnessTarget) -> bool {
    t.model.trim().to_lowercase().starts_with("hy4-flash")
}

fn is_inkling(t: &HarnessTarget) -> bool {
    t.model.trim().to_lowercase().starts_with("inkling-2-mini")
}

fn display_name(t: &HarnessTarget) -> String {
    let model = t.model.to_lowercase();
    if model.starts_with("hy4-flash") {
        "Tencent Hy4-Flash (BitInf, local)".to_string()
    } else if model.starts_with("inkling-2-mini") {
        "Inkling-2-Mini (BitInf, local)".to_string()
    } else if model.starts_with("qwen4") {
        "Qwen4-35B-A3B (BitInf, local)".to_string()
    } else if model.starts_with("ling-3.2") || model.starts_with("ling32") {
        "Ling-3.2-Air (BitInf, local)".to_string()
    } else if model.starts_with("qwen3.6") || model.starts_with("qwen36") {
        "Qwen3.6-35B-A3B (BitInf, local)".to_string()
    } else if model.starts_with("ornith-1.5") {
        "Ornith-1.5-35B-A3B (BitInf, local)".to_string()
    } else {
        "Qwen3.8-Flash-Next (BitInf, local)".to_string()
    }
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string())
}

fn opencode_file(t: &HarnessTarget) -> String {
    let mut model = Map::new();
    model.insert("name".to_string(), Value::String(display_name(t)));
    model.insert("type".to_string(), Value::String("chat".to_string()));
    model.insert(
        "capabilities".to_string(),
        json!({
            "tools": true,
            "input": if t.vision { json!(["text", "image"]) } else { json!(["text"]) },
            "output": ["text"],
            "reasoning": {
                "supported": !is_inkling(t),
                "effort": ["low", "medium", "high"],
                "toggle": !is_inkling(t),
            },
        }),
    );
    model.insert(
        "compatibility".to_string(),
        json!({"reasoningField": "reasoning_content"}),
    );
    model.insert(
        "variants".to_string(),
        json!([
            {"id": "low", "settings": {"reasoningEffort": "low"}, "body": {"reasoning_budget_tokens": 2048}},
            {"id": "none", "body": {"reasoning_effort": "none"}},
            {"id": "budget", "body": {"reasoning_budget_tokens": 4096}},
        ]),
    );
    model.insert(
        "limit".to_string(),
        json!({"context": t.context, "input": t.input_limit(), "output": t.output_cap()}),
    );
    let mut models = Map::new();
    models.insert(t.model.clone(), Value::Object(model));
    let bitinf = json!({
        "package": "@opencode/ai/providers/openai-compatible",
        "name": "BitInf (local)",
        "settings": {"baseURL": t.base(), "apiKey": t.key},
        "models": Value::Object(models),
    });
    let mut root = Map::new();
    root.insert(
        "$schema".to_string(),
        Value::String("https://opencode.ai/config.json".to_string()),
    );
    root.insert(
        "model".to_string(),
        Value::String(format!("bitinf/{}", t.model)),
    );
    root.insert(
        "compaction".to_string(),
        json!({"auto": true, "buffer": t.input_limit().saturating_sub(compact_at(t)).max(1024)}),
    );
    root.insert("share".to_string(), Value::String("disabled".to_string()));
    root.insert("providers".to_string(), json!({"bitinf": bitinf}));
    pretty(&Value::Object(root))
}

fn codex_file(t: &HarnessTarget) -> String {
    format!(
        "model = \"{}\"\nmodel_provider = \"bitinf\"\nmodel_context_window = {}\nmodel_auto_compact_token_limit = {}\nmodel_reasoning_summary = \"auto\"\napproval_policy = \"never\"\nsandbox_mode = \"workspace-write\"\ncheck_for_update_on_startup = false\n\n[model_providers.bitinf]\nname = \"BitInf (local)\"\nbase_url = \"{}\"\nwire_api = \"responses\"\nenv_key = \"{}\"\nstream_idle_timeout_ms = 600000\n\n[model_providers.bitinf.capabilities]\nremote_compaction = \"unsupported\"\n",
        t.model,
        t.context,
        compact_at(t),
        t.base(),
        HARNESS_API_KEY_ENV
    )
}

fn claude_env(t: &HarnessTarget) -> Vec<(String, String)> {
    let mut env = vec![
        (
            "ANTHROPIC_BASE_URL".to_string(),
            t.url.trim_end_matches('/').to_string(),
        ),
        ("ANTHROPIC_AUTH_TOKEN".to_string(), t.key.clone()),
        ("ANTHROPIC_MODEL".to_string(), t.model.clone()),
        ("ANTHROPIC_SMALL_FAST_MODEL".to_string(), t.model.clone()),
        (
            "ANTHROPIC_DEFAULT_SONNET_MODEL".to_string(),
            t.model.clone(),
        ),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL".to_string(), t.model.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL".to_string(), t.model.clone()),
        (
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string(),
            "1".to_string(),
        ),
        ("DISABLE_AUTOUPDATER".to_string(), "1".to_string()),
        ("DISABLE_TELEMETRY".to_string(), "1".to_string()),
        (
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS".to_string(),
            t.context.to_string(),
        ),
        (
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(),
            t.output_cap().to_string(),
        ),
    ];
    if t.context <= 40960 {
        env.push(("CLAUDE_CODE_SIMPLE".to_string(), "1".to_string()));
    }
    env
}

fn claude_file(t: &HarnessTarget) -> String {
    let mut env = Map::new();
    for (key, value) in claude_env(t) {
        env.insert(key, Value::String(value));
    }
    pretty(&json!({"env": Value::Object(env)}))
}

fn cline_file(t: &HarnessTarget) -> String {
    pretty(&json!({
        "apiProvider": "openai",
        "openAiBaseUrl": t.base(),
        "openAiApiKey": t.key,
        "openAiModelId": t.model,
        "openAiModelInfo": {
            "maxTokens": t.output_cap(),
            "contextWindow": t.context,
            "supportsImages": true,
            "supportsPromptCache": true,
            "inputPrice": 0,
            "outputPrice": 0,
        },
    }))
}

fn omp_models(t: &HarnessTarget) -> String {
    if is_inkling(t) {
        return format!(
            "providers:\n  bitinf:\n    baseUrl: {}\n    api: openai-completions\n    auth: none\n    compat:\n      supportsDeveloperRole: false\n    models:\n      - id: {}\n        name: {}\n        reasoning: false\n        input: [text]\n        contextWindow: {}\n        maxTokens: {}\n        cost: {{input: 0, output: 0, cacheRead: 0, cacheWrite: 0}}\n",
            t.base(), t.model, display_name(t), t.context, t.output_cap()
        );
    }
    let efforts = if is_hy4(t) {
        "[high, max]"
    } else {
        "[minimal, low, medium, high]"
    };
    let default_level = if is_hy4(t) { "high" } else { "medium" };
    format!(
        "providers:\n  bitinf:\n    baseUrl: {}\n    api: openai-completions\n    auth: none\n    compat:\n      supportsDeveloperRole: false\n    models:\n      - id: {}\n        name: {}\n        reasoning: true\n        input: [text]\n        contextWindow: {}\n        maxTokens: {}\n        thinking:\n          mode: effort\n          efforts: {}\n          defaultLevel: {}\n        cost: {{input: 0, output: 0, cacheRead: 0, cacheWrite: 0}}\n",
        t.base(), t.model, display_name(t), t.context, t.output_cap(), efforts, default_level
    )
}

fn omp_config(t: &HarnessTarget) -> String {
    let level = if is_inkling(t) {
        "off"
    } else if is_hy4(t) {
        "high"
    } else {
        "medium"
    };
    format!(
        "modelRoles:\n  default: bitinf/{}\ndefaultThinkingLevel: {}\ncompaction:\n  enabled: true\n  thresholdTokens: {}\n  keepRecentTokens: 4000\n  methodOrder:\n    - soft\n  idleEnabled: false\nsetupVersion: 2\n",
        t.model, level, compact_at(t)
    )
}

fn pi_models(t: &HarnessTarget) -> String {
    pretty(&json!({
        "providers": {"bitinf": {
            "baseUrl": t.base(),
            "api": "openai-completions",
            "apiKey": t.key,
            "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": false},
            "models": [{
                "id": t.model,
                "name": display_name(t),
                "reasoning": !is_inkling(t),
                "input": ["text"],
                "contextWindow": t.context,
                "maxTokens": t.output_cap(),
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }],
        }},
    }))
}

fn pi_settings(t: &HarnessTarget) -> String {
    let level = if is_inkling(t) {
        "off"
    } else if is_hy4(t) {
        "high"
    } else {
        "medium"
    };
    pretty(&json!({
        "defaultProvider": "bitinf",
        "defaultModel": t.model,
        "defaultThinkingLevel": level,
        "compaction": {
            "enabled": true,
            "reserveTokens": t.context.saturating_sub(compact_at(t)).max(1024),
            "keepRecentTokens": 4000,
        },
    }))
}

fn hermes_file(t: &HarnessTarget) -> String {
    format!(
        "model:\n  default: {}\n  provider: lmstudio\n  base_url: {}\n  context_length: {}\ncompression:\n  enabled: true\n  threshold_tokens: {}\nauxiliary:\n  compression:\n    context_length: 65536\n",
        t.model, t.base(), t.context, compact_at(t)
    )
}

fn openclaw_file(t: &HarnessTarget) -> String {
    pretty(&json!({
        "models": {"mode": "merge", "providers": {"bitinf": {
            "baseUrl": t.base(),
            "apiKey": t.key,
            "api": "openai-completions",
            "models": [{
                "id": t.model,
                "name": format!("{} (BitInf)", t.model),
                "contextWindow": t.context,
                "contextTokens": (u64::from(t.context) * 23192 / 32768) as u32,
                "maxTokens": t.output_cap(),
                "reasoning": !is_inkling(t),
                "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }],
        }}},
        "agents": {"defaults": {
            "model": {"primary": format!("bitinf/{}", t.model)},
            "compaction": {"enabled": true, "notifyUser": true, "keepRecentTokens": 4000},
        }},
    }))
}

fn limits_for(app_id: &str, info: &ConnectInfo, t: &HarnessTarget) -> Vec<String> {
    match app_id {
        "opencode" => vec![
            "The setup needs limit.input (bitinf connect sets it to the served input limit); without it OpenCode never compacts its conversation.".to_string(),
            "Its first start downloads a plug-in from npm (internet needed once; the first run can take over a minute).".to_string(),
            "In a script or over ssh, run it as: opencode run \"...\" < /dev/null (it waits for typing otherwise).".to_string(),
            "Its system prompt and tools take about 7.4K tokens of the window.".to_string(),
        ],
        "codex" => vec![
            "Codex prints \"Model metadata ... not found\" on every start: harmless, it does not know the model.".to_string(),
            format!("It will not send without {HARNESS_API_KEY_ENV} set; any text works when the server has no key."),
            "Where the sandbox cannot start (no bubblewrap), use --dangerously-bypass-approvals-and-sandbox only in a throwaway folder.".to_string(),
            "Its system prompt and tools take about 8.6K tokens of the window.".to_string(),
        ],
        "claude-code" => {
            let mut out = vec![
                format!(
                    "ANTHROPIC_BASE_URL is the server address {} without /v1: Claude Code adds /v1/messages itself (with /v1 in it the requests go to /v1/v1/messages).",
                    t.url
                ),
                format!(
                    "Set CLAUDE_CODE_MAX_CONTEXT_TOKENS to the served context ({} here) and CLAUDE_CODE_MAX_OUTPUT_TOKENS={}: without them Claude Code assumes a 100K window and never compacts, or compacts on every turn.",
                    t.context,
                    t.output_cap()
                ),
                "Set \"anthropic_thinking\": \"on_request\" in bitinf-<model>.json (or run-defaults.json) so Claude Code's helper and auto-compaction summary requests do not spend their output room thinking.".to_string(),
                "Set --conversation-cache-min-tokens 2048 so Claude Code's small side requests do not evict your main parked conversation.".to_string(),
                "No Anthropic login or credential is used; the token is only checked by your own server.".to_string(),
                "The notice [claude-code:unrecognized_model] on stderr is harmless.".to_string(),
            ];
            if t.context <= 40960 {
                out.push("Its full prompt is 15.6K tokens (20 tools): with a 32K window use CLAUDE_CODE_SIMPLE=1 (3 tools, 1.25K tokens), as set here.".to_string());
            }
            out
        }
        "cline" => vec![
            "Select 'OpenAI Compatible' in Cline's API Provider settings and use the generated Base URL and Model ID.".to_string(),
            format!(
                "Set Context Window Size to {} and Max Output Tokens to {}; enable Supports Images when vision is on.",
                t.context,
                t.output_cap()
            ),
            "No cloud key is needed: any API key text works when BitInf runs locally without an API key.".to_string(),
        ],
        "omp" => vec!["Its system prompt and tools take about 7.5K tokens of the window.".to_string()],
        "pi" => vec!["pi has the smallest prompt of the eight (1.5K tokens): the most room for the conversation. It compacts after the turn that crosses the line.".to_string()],
        "hermes" => {
            let mut out = Vec::new();
            if t.context < 65536 {
                out.push(format!(
                    "WARNING: Hermes is built for 64K or more. At {}K it works only through the workaround this setup writes.",
                    t.context / 1024
                ));
            }
            out.push("Hermes refuses a window under 64,000 tokens unless the provider is lmstudio with an explicit context_length.".to_string());
            out.push("Its system prompt and 20 tools take about 12.9K tokens: about 19K is left for the conversation on a 32K window.".to_string());
            out
        }
        "openclaw" => vec![
            "OpenClaw needs Node 24.16 or newer. On older Node, npm install -g openclaw quietly installs an empty 0.0.1 placeholder.".to_string(),
            "Its own token count runs 10-30% above the server's, so keep contextTokens (set here) below the window.".to_string(),
            "The embedded agent writes notes into its workspace folder: give it a scratch folder.".to_string(),
        ],
        _ => {
            let _ = info;
            vec![
                "DeepSeek Harness is BitInf's own coding harness inside the BitInf app: nothing to write here.".to_string(),
                "Its package default compaction headroom (64K) is larger than a 32K window; the app's bridge sets it for you.".to_string(),
            ]
        }
    }
}

/// Render the reference harness files, env lines and limits for one app.
pub fn harness_config(info: &ConnectInfo, app: &ConnectApp) -> HarnessConfig {
    let t = harness_target(info);
    let mut files = Vec::new();
    let mut env = Vec::new();
    let run;
    let install;
    match app.id {
        "opencode" => {
            files.push(HarnessFile {
                path: "~/.config/opencode/opencode.json".to_string(),
                kind: "json",
                merge: true,
                text: opencode_file(&t),
            });
            run = "opencode run \"your task\"";
            install = "npm i -g opencode-ai";
        }
        "codex" => {
            files.push(HarnessFile {
                path: "~/.codex/config.toml".to_string(),
                kind: "toml",
                merge: false,
                text: codex_file(&t),
            });
            env.push((HARNESS_API_KEY_ENV.to_string(), t.key.clone()));
            run = "codex exec --skip-git-repo-check \"your task\"";
            install = "npm i -g @openai/codex";
        }
        "claude-code" => {
            files.push(HarnessFile {
                path: "~/.claude/settings.json".to_string(),
                kind: "json",
                merge: true,
                text: claude_file(&t),
            });
            env = claude_env(&t);
            run = "claude -p \"your task\"";
            install = "npm i -g @anthropic-ai/claude-code";
        }
        "cline" => {
            files.push(HarnessFile {
                path: "~/.cline/bitinf-provider.json".to_string(),
                kind: "json",
                merge: true,
                text: cline_file(&t),
            });
            run = "";
            install = "Install Cline in VS Code (saoudrizwan.claude-dev)";
        }
        "omp" => {
            files.push(HarnessFile {
                path: "~/.omp/agent/models.yml".to_string(),
                kind: "yaml",
                merge: false,
                text: omp_models(&t),
            });
            files.push(HarnessFile {
                path: "~/.omp/agent/config.yml".to_string(),
                kind: "yaml",
                merge: false,
                text: omp_config(&t),
            });
            run = "omp -p \"your task\"";
            install = "curl -fsSL https://omp.sh/install | sh";
        }
        "pi" => {
            files.push(HarnessFile {
                path: "~/.pi/agent/models.json".to_string(),
                kind: "json",
                merge: true,
                text: pi_models(&t),
            });
            files.push(HarnessFile {
                path: "~/.pi/agent/settings.json".to_string(),
                kind: "json",
                merge: true,
                text: pi_settings(&t),
            });
            env.push(("PI_SKIP_VERSION_CHECK".to_string(), "1".to_string()));
            run = "pi -p \"your task\"";
            install = "npm install -g @earendil-works/pi-coding-agent";
        }
        "hermes" => {
            files.push(HarnessFile {
                path: "~/.hermes/config.yaml".to_string(),
                kind: "yaml",
                merge: false,
                text: hermes_file(&t),
            });
            env.push(("OPENAI_API_KEY".to_string(), t.key.clone()));
            run = "hermes chat -Q --yolo -q \"your task\"";
            install = "";
        }
        "openclaw" => {
            files.push(HarnessFile {
                path: "~/.openclaw/openclaw.json".to_string(),
                kind: "json",
                merge: true,
                text: openclaw_file(&t),
            });
            run = "openclaw agent --local --agent main --session-id demo --thinking low -m \"your task\"";
            install = "npm install -g openclaw (Node 24.16+)";
        }
        _ => {
            run = "";
            install = "";
        }
    }
    HarnessConfig {
        files,
        env,
        limits: limits_for(app.id, info, &t),
        run,
        install,
    }
}

/// Mask the raw target key in rendered config text (reference harness mask).
pub fn mask_config_text(text: &str, key: &str) -> String {
    if key.is_empty() || key == PLACEHOLDER_KEY {
        return text.to_string();
    }
    let prefix: String = key.chars().take(10).collect();
    let hidden = format!("{prefix}{}", "•".repeat(8));
    text.replace(key, &hidden)
}

/// The config preview for the selected app, important setting lines first.
pub fn app_config_preview(info: &ConnectInfo, app: &ConnectApp, show_key: bool) -> Vec<String> {
    let target = harness_target(info);
    let raw_key = target.key.clone();
    let config = harness_config(info, app);
    let mut lines = Vec::new();
    if let Some(file) = config.files.first() {
        let raw: Vec<String> = file.text.lines().map(str::to_string).collect();
        let priority = |line: &String| {
            line.contains(&raw_key)
                || line.contains("baseURL")
                || line.contains("baseUrl")
                || line.contains("base_url")
                || line.contains("ANTHROPIC_BASE_URL")
                || line.contains("ANTHROPIC_AUTH_TOKEN")
                || line.contains("apiKey")
                || line.contains("api_key")
                || line.contains("openAiApiKey")
                || line.contains("api_key:")
                || line.contains("model")
        };
        let (important, rest): (Vec<String>, Vec<String>) =
            raw.into_iter().partition(|line| priority(line));
        lines.extend(important);
        lines.extend(rest);
    } else {
        lines.push("Built into DeepSeek Harness; nothing to write.".to_string());
        lines.push(format!("Server: {}", target.base()));
        lines.push(format!("Model: {}", target.model));
    }
    for (key, value) in &config.env {
        lines.push(format!("{key}={value}"));
    }
    if show_key {
        lines
    } else {
        lines
            .into_iter()
            .map(|line| mask_config_text(&line, &raw_key))
            .collect()
    }
}

fn merge_json(old: &Value, new: &Value) -> Value {
    if let (Some(old), Some(new)) = (old.as_object(), new.as_object()) {
        let mut merged = old.clone();
        for (key, value) in new {
            let value = match old.get(key) {
                Some(existing) => merge_json(existing, value),
                None => value.clone(),
            };
            merged.insert(key.clone(), value);
        }
        return Value::Object(merged);
    }
    new.clone()
}

fn keep_output_cap(old: &Value, merged: &mut Value) {
    let mut preserved = Vec::new();
    let old_providers = old.get("providers").or_else(|| old.get("provider"));
    if let Some(old_models) = old_providers
        .and_then(|value| value.get("bitinf"))
        .and_then(|value| value.get("models"))
        .and_then(Value::as_object)
    {
        for (name, old_entry) in old_models {
            let was = old_entry
                .get("limit")
                .and_then(|value| value.get("output"))
                .and_then(Value::as_i64);
            if let Some(was) = was.filter(|value| *value != i64::from(OUTPUT_CAP)) {
                preserved.push((name.clone(), was));
            }
        }
    }
    if !preserved.is_empty() {
        let provider = if merged.get("providers").is_some() {
            merged.get_mut("providers")
        } else {
            merged.get_mut("provider")
        };
        let new_providers = provider
            .and_then(|value| value.get_mut("bitinf"))
            .and_then(|value| value.get_mut("models"))
            .and_then(Value::as_object_mut);
        if let Some(new_models) = new_providers {
            for (name, was) in preserved {
                if let Some(limit) = new_models
                    .get_mut(&name)
                    .and_then(|value| value.get_mut("limit"))
                    .and_then(Value::as_object_mut)
                {
                    limit.insert("output".to_string(), Value::from(was));
                }
            }
        }
    }
    if let Some(was_env) = old.pointer("/env/CLAUDE_CODE_MAX_OUTPUT_TOKENS").cloned() {
        let default = was_env.as_i64() == Some(i64::from(OUTPUT_CAP))
            || was_env.as_u64() == Some(u64::from(OUTPUT_CAP))
            || was_env.as_str().and_then(|value| value.parse::<u32>().ok()) == Some(OUTPUT_CAP);
        if !default {
            if let Some(env) = merged.get_mut("env").and_then(Value::as_object_mut) {
                env.insert("CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_string(), was_env);
            }
        }
    }
}

/// Expand a leading `~` against an explicit home directory.
pub fn expand_home(path: &str, home: &Path) -> PathBuf {
    if path == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = path.strip_prefix("~/") {
        return home.join(rest);
    }
    PathBuf::from(path)
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (
        if month <= 2 { year + 1 } else { year },
        month as u32,
        day as u32,
    )
}

fn utc_backup_stamp(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rem = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

/// Local-time backup stamp matching BitInf's `YYYYMMDD-HHMMSS` naming.
fn backup_stamp() -> String {
    #[cfg(unix)]
    if let Ok(output) = Command::new("date").arg("+%Y%m%d-%H%M%S").output() {
        if output.status.success() {
            let stamp = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if stamp.len() == 15
                && stamp.chars().enumerate().all(|(index, ch)| {
                    if index == 8 {
                        ch == '-'
                    } else {
                        ch.is_ascii_digit()
                    }
                })
            {
                return stamp;
            }
        }
    }
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    utc_backup_stamp(seconds)
}

fn backup_path(path: &Path) -> PathBuf {
    let stamp = backup_stamp();
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("config");
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut candidate = parent.join(format!("{name}.bitinf-bak-{stamp}"));
    let mut counter = 1;
    while candidate.exists() {
        candidate = parent.join(format!("{name}.bitinf-bak-{stamp}-{counter}"));
        counter += 1;
    }
    candidate
}

#[cfg(unix)]
fn set_private(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn set_private(_path: &Path) {}

/// Write one rendered harness file.
///
/// Existing files are backed up first. JSON files marked `merge` keep keys
/// that are not in the rendered config; a user-set output cap survives.
/// `if_unchanged` compares the final merged bytes before creating a backup.
pub fn write_harness_file(
    spec: &HarnessFile,
    home: &Path,
    backup: bool,
    if_unchanged: bool,
) -> Result<WriteOutcome, String> {
    let path = expand_home(&spec.path, home);
    let existed = path.is_file();
    let mut text = spec.text.clone();
    let mut merged_json = false;
    if existed && spec.merge && spec.kind == "json" {
        if let Ok(old_text) = std::fs::read_to_string(&path) {
            let old_text = old_text.trim_start_matches('\u{feff}');
            if let (Ok(old), Ok(new)) = (
                serde_json::from_str::<Value>(old_text),
                serde_json::from_str::<Value>(&spec.text),
            ) {
                let mut merged = merge_json(&old, &new);
                keep_output_cap(&old, &mut merged);
                text = pretty(&merged);
                merged_json = true;
            }
        }
    }
    let final_text = if text.ends_with('\n') {
        text
    } else {
        format!("{text}\n")
    };
    if existed && if_unchanged {
        if let Ok(bytes) = std::fs::read(&path) {
            let expected = if cfg!(windows) {
                final_text.replace('\n', "\r\n").into_bytes()
            } else {
                final_text.as_bytes().to_vec()
            };
            if bytes == expected {
                set_private(&path);
                return Ok(WriteOutcome {
                    path,
                    backup: None,
                    action: "unchanged",
                });
            }
        }
    }
    let backup_path = if existed && backup {
        Some(backup_path(&path))
    } else {
        None
    };
    let action = if existed {
        if merged_json {
            "merged"
        } else {
            "replaced"
        }
    } else {
        "created"
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    if let Some(backup_path) = &backup_path {
        std::fs::copy(&path, backup_path)
            .map_err(|error| format!("could not back up {}: {error}", path.display()))?;
    }
    let output_text = if cfg!(windows) {
        final_text.replace('\n', "\r\n")
    } else {
        final_text
    };
    std::fs::write(&path, output_text)
        .map_err(|error| format!("could not write {}: {error}", path.display()))?;
    set_private(&path);
    Ok(WriteOutcome {
        path,
        backup: backup_path,
        action,
    })
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// OSC 52 terminal clipboard sequence for a copied setup.
pub fn osc52_sequence(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64_encode(text.as_bytes()))
}

fn http_request_target(url: &str, endpoint: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "The check needs an http:// loopback server address.".to_string())?;
    let authority_end = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_port = if authority.starts_with('[') {
        let end = authority
            .find(']')
            .ok_or_else(|| "invalid server address".to_string())?;
        let host = authority[..=end].to_string();
        let port = authority
            .get(end + 2..)
            .and_then(|port| port.parse::<u16>().ok())
            .unwrap_or(80);
        (host, port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        (host.to_string(), port.parse::<u16>().unwrap_or(80))
    } else {
        (authority.to_string(), 80)
    };
    let prefix = &rest[authority_end..];
    let path = format!("{}{}", prefix.trim_end_matches('/'), endpoint);
    Ok((host_port.0, host_port.1, path))
}

fn decode_chunked(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(line_end) = body.windows(2).position(|window| window == b"\r\n") {
        let size_text = String::from_utf8_lossy(&body[..line_end]);
        let size = usize::from_str_radix(size_text.trim().split(';').next().unwrap_or("0"), 16)
            .unwrap_or(0);
        body = &body[line_end + 2..];
        if size == 0 {
            break;
        }
        if body.len() < size {
            out.extend_from_slice(body);
            break;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size..];
        if body.starts_with(b"\r\n") {
            body = &body[2..];
        }
    }
    out
}

fn status_error(status: u16) -> String {
    match status {
        401 | 403 => "The server refused the key. Check the API key in the config.".to_string(),
        404 => "The server does not have that address. Check the server address and the app's endpoint type.".to_string(),
        _ => format!("The server answered with an error (HTTP {status})."),
    }
}

fn https_post_json_curl(
    url: &str,
    key: &str,
    body: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    let payload = serde_json::to_string(body).map_err(|error| error.to_string())?;
    let timeout_s = timeout.as_secs().max(1).to_string();
    let mut command = Command::new("curl");
    if url.starts_with("https://127.0.0.1")
        || url.starts_with("https://localhost")
        || url.starts_with("https://[::1]")
    {
        command.args(["--noproxy", "*"]);
    }
    command.args([
        "--silent",
        "--show-error",
        "--max-time",
        &timeout_s,
        "--request",
        "POST",
        "--header",
        "Content-Type: application/json",
        "--header",
        "Accept: application/json",
    ]);
    if !key.is_empty() {
        command
            .arg("--header")
            .arg(format!("Authorization: Bearer {key}"))
            .arg("--header")
            .arg(format!("x-api-key: {key}"));
    }
    command
        .args([
            "--data-binary",
            "@-",
            "--write-out",
            "\\n%{http_code}",
            "--url",
            url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|_| "The HTTPS check needs the curl command.".to_string())?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(payload.as_bytes())
            .map_err(|_| "The check could not finish.".to_string())?;
    }
    let output = child
        .wait_with_output()
        .map_err(|_| "The check could not finish.".to_string())?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).to_lowercase();
        if stderr.contains("certificate") || stderr.contains("ssl") || stderr.contains("tls") {
            return Err("The server certificate could not be verified.".to_string());
        }
        if stderr.contains("could not resolve") || stderr.contains("connection") {
            return Err("The server could not be reached. Is it running?".to_string());
        }
        return Err("The check could not finish.".to_string());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let (body_text, status_text) = text
        .rsplit_once('\n')
        .ok_or_else(|| "The server returned an incomplete response.".to_string())?;
    let status = status_text.trim().parse::<u16>().unwrap_or(0);
    if !(200..300).contains(&status) {
        return Err(status_error(status));
    }
    serde_json::from_str(body_text).map_err(|_| "The server returned a non-JSON reply.".to_string())
}

fn http_post_json(
    base_url: &str,
    endpoint: &str,
    key: &str,
    body: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    if base_url.starts_with("https://") {
        let url = format!("{}{}", base_url.trim_end_matches('/'), endpoint);
        return https_post_json_curl(&url, key, body, timeout);
    }
    let (host, port, path) = http_request_target(base_url, endpoint)?;
    let address = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|_| "The server could not be reached. Is it running?".to_string())?
        .next()
        .ok_or_else(|| "The server could not be reached. Is it running?".to_string())?;
    let mut stream = TcpStream::connect_timeout(&address, timeout)
        .map_err(|_| "The server could not be reached. Is it running?".to_string())?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let payload = serde_json::to_string(body).map_err(|error| error.to_string())?;
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        payload.len()
    );
    if !key.is_empty() {
        request.push_str(&format!(
            "Authorization: Bearer {key}\r\nx-api-key: {key}\r\n"
        ));
    }
    request.push_str("\r\n");
    request.push_str(&payload);
    stream
        .write_all(request.as_bytes())
        .map_err(|_| "The check could not finish.".to_string())?;
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .map_err(|_| "The check could not finish.".to_string())?;
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "The server returned an incomplete response.".to_string())?;
    let headers = String::from_utf8_lossy(&response[..header_end]);
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|status| status.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status) {
        return Err(status_error(status));
    }
    let raw_body = &response[header_end + 4..];
    let decoded = if headers
        .to_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(raw_body)
    } else {
        raw_body.to_vec()
    };
    serde_json::from_slice(&decoded)
        .map_err(|_| "The server returned a non-JSON reply.".to_string())
}

fn wire_request(app_id: &str, prompt: &str, tool: bool) -> (&'static str, Value) {
    let wire = match app_id {
        "codex" => "responses",
        "claude-code" => "messages",
        _ => "chat",
    };
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    });
    if !tool {
        return match wire {
            "responses" => (
                "/v1/responses",
                json!({"model": "", "input": prompt, "max_output_tokens": 256}),
            ),
            "messages" => (
                "/v1/messages",
                json!({"model": "", "max_tokens": 256, "messages": [{"role": "user", "content": prompt}]}),
            ),
            _ => (
                "/v1/chat/completions",
                json!({"model": "", "max_tokens": 256, "messages": [{"role": "user", "content": prompt}]}),
            ),
        };
    }
    match wire {
        "responses" => (
            "/v1/responses",
            json!({
                "model": "",
                "input": prompt,
                "max_output_tokens": 1536,
                "tool_choice": "auto",
                "tools": [{"type": "function", "name": "get_weather", "description": "Weather of a city", "parameters": schema}],
            }),
        ),
        "messages" => (
            "/v1/messages",
            json!({
                "model": "",
                "max_tokens": 1536,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{"name": "get_weather", "description": "Weather of a city", "input_schema": schema}],
            }),
        ),
        _ => (
            "/v1/chat/completions",
            json!({
                "model": "",
                "max_tokens": 1536,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": schema}}],
            }),
        ),
    }
}

fn answer_text(wire: &str, data: &Value) -> String {
    match wire {
        "responses" => {
            let mut parts = Vec::new();
            if let Some(items) = data.get("output").and_then(Value::as_array) {
                for item in items {
                    let kind = item.get("type").and_then(Value::as_str);
                    if kind.is_some() && kind != Some("message") {
                        continue;
                    }
                    if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for part in content {
                            let kind = part.get("type").and_then(Value::as_str);
                            if kind.is_none_or(|kind| kind == "output_text" || kind == "text") {
                                if let Some(text) = part.get("text").and_then(Value::as_str) {
                                    parts.push(text);
                                }
                            }
                        }
                    }
                }
            }
            if parts.is_empty() {
                data.get("output_text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string()
            } else {
                parts.concat()
            }
        }
        "messages" => data
            .get("content")
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .concat()
            })
            .unwrap_or_default(),
        _ => data
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
    }
}

fn tool_calls(wire: &str, data: &Value) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    match wire {
        "responses" => {
            if let Some(items) = data.get("output").and_then(Value::as_array) {
                for item in items {
                    if item.get("type").and_then(Value::as_str) == Some("function_call") {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .and_then(|arguments| serde_json::from_str(arguments).ok())
                            .unwrap_or_else(|| json!({}));
                        out.push((name, arguments));
                    }
                }
            }
        }
        "messages" => {
            if let Some(parts) = data.get("content").and_then(Value::as_array) {
                for part in parts {
                    if part.get("type").and_then(Value::as_str) == Some("tool_use") {
                        out.push((
                            part.get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            part.get("input").cloned().unwrap_or_else(|| json!({})),
                        ));
                    }
                }
            }
        }
        _ => {
            if let Some(calls) = data
                .pointer("/choices/0/message/tool_calls")
                .and_then(Value::as_array)
            {
                for call in calls {
                    let function = call.get("function");
                    let name = function
                        .and_then(|value| value.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let arguments = function
                        .and_then(|value| value.get("arguments"))
                        .and_then(Value::as_str)
                        .and_then(|arguments| serde_json::from_str(arguments).ok())
                        .unwrap_or_else(|| json!({}));
                    out.push((name, arguments));
                }
            }
        }
    }
    out
}

/// Perform the two checks BitInf's Connect `h` action runs.
pub fn run_harness_checks(app_id: &str, info: &ConnectInfo) -> Vec<CheckResult> {
    let target = harness_target(info);
    let wire = match app_id {
        "codex" => "responses",
        "claude-code" => "messages",
        _ => "chat",
    };
    let mut results = Vec::new();

    let (endpoint, mut body) = wire_request(app_id, "Reply with exactly one word: pong", false);
    body["model"] = Value::String(target.model.clone());
    let prompt = match http_post_json(&target.url, endpoint, &target.key, &body, CHECK_TIMEOUT) {
        Ok(data) => {
            let text = answer_text(wire, &data);
            let trimmed = text.trim();
            if trimmed.to_lowercase().contains("pong") {
                CheckResult {
                    name: "prompt",
                    ok: true,
                    detail: format!("It answered: {trimmed:?}."),
                }
            } else if trimmed.is_empty() {
                CheckResult {
                    name: "prompt",
                    ok: false,
                    detail: "The server replied but with no text.".to_string(),
                }
            } else {
                CheckResult {
                    name: "prompt",
                    ok: false,
                    detail: format!("It answered {trimmed:?}, not the word asked for."),
                }
            }
        }
        Err(error) => CheckResult {
            name: "prompt",
            ok: false,
            detail: error,
        },
    };
    results.push(prompt);

    let (endpoint, mut body) = wire_request(
        app_id,
        "What is the weather in Paris? Use the get_weather tool.",
        true,
    );
    body["model"] = Value::String(target.model.clone());
    let tool = match http_post_json(&target.url, endpoint, &target.key, &body, CHECK_TIMEOUT) {
        Ok(data) => {
            let calls = tool_calls(wire, &data);
            if let Some((name, arguments)) = calls.iter().find(|(name, arguments)| {
                name == "get_weather" && arguments.to_string().to_lowercase().contains("paris")
            }) {
                CheckResult {
                    name: "tool call",
                    ok: true,
                    detail: format!("It called {name} with {arguments}."),
                }
            } else if let Some((name, arguments)) = calls.first() {
                CheckResult {
                    name: "tool call",
                    ok: false,
                    detail: format!("It called {name} with {arguments}, not the city asked for."),
                }
            } else {
                CheckResult {
                    name: "tool call",
                    ok: false,
                    detail: "The model answered in words and did not call the tool.".to_string(),
                }
            }
        }
        Err(error) => CheckResult {
            name: "tool call",
            ok: false,
            detail: error,
        },
    };
    results.push(tool);
    results
}

/// App table and selected-app setup preview for the Connect tab.
///
/// `available_rows` is the number of content rows left below the endpoint/key
/// section. The selected row stays visible at narrow heights; when there is
/// room, the selected app's config preview follows the table.
pub fn connect_app_lines(
    info: &ConnectInfo,
    selected: usize,
    width: usize,
    available_rows: usize,
    show_key: bool,
) -> Vec<String> {
    connect_app_lines_with(info, selected, width, available_rows, show_key, |_| {
        ("Not checked".to_string(), false)
    })
}

/// App table and setup preview with an explicit `This server` check status.
pub fn connect_app_lines_with<F>(
    info: &ConnectInfo,
    selected: usize,
    width: usize,
    available_rows: usize,
    show_key: bool,
    status_for: F,
) -> Vec<String>
where
    F: Fn(&ConnectApp) -> (String, bool),
{
    if available_rows == 0 || width == 0 {
        return Vec::new();
    }
    let selected = selected % connect_app_count();
    let show_speaks = width >= 80;
    let show_tested = width >= 57;
    let mut lines = Vec::new();

    lines.push(String::new());
    let mut header = "   App".to_string();
    if show_speaks {
        header.push_str(&format!("  {:<18}", "Works with"));
    }
    if show_tested {
        header.push_str(&format!("  {:<24}", "Vendor tested"));
    }
    header.push_str("  This server");
    lines.push(fit_line(&header, width));

    let preview_budget = if available_rows >= 18 {
        (available_rows - 14).min(16)
    } else if available_rows >= 13 {
        (available_rows - 10).min(7)
    } else {
        0
    };
    let list_budget = if preview_budget > 0 {
        available_rows.saturating_sub(preview_budget + 5)
    } else {
        available_rows.saturating_sub(2)
    }
    .max(1)
    .min(connect_app_count());
    let start = selected
        .saturating_sub(list_budget / 2)
        .min(connect_app_count() - list_budget);

    for index in start..start + list_budget {
        let app = connect_app(index);
        let mut row = format!(
            "{} {}",
            if index == selected { ">" } else { " " },
            app.title
        );
        if show_speaks {
            row.push_str(&format!("  {:<18}", app.speaks));
        }
        if show_tested {
            row.push_str(&format!("  {:<24}", fit_line(app_tested(app), 24)));
        }
        let (status, _) = status_for(app);
        row.push_str("  ");
        row.push_str(&status);
        lines.push(fit_line(&row, width));
    }

    if preview_budget == 0 {
        return lines.into_iter().take(available_rows).collect();
    }

    lines.push(fit_line(
        "Vendor tested = a past test of the app version. This server = press h to check yours.",
        width,
    ));
    lines.push(String::new());

    let app = connect_app(selected);
    let path = app
        .config_path
        .unwrap_or("built into the BitInf desktop app");
    lines.push(fit_line(&format!("{} setup   {}", app.title, path), width));
    for line in app_config_preview(info, app, show_key) {
        lines.push(fit_line(&format!("  {line}"), width));
    }
    lines.truncate(available_rows);
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info() -> ConnectInfo {
        ConnectInfo {
            url: "http://127.0.0.1:8080".to_string(),
            urls: vec![
                "http://127.0.0.1:8080".to_string(),
                "http://192.168.1.5:8080".to_string(),
            ],
            lan_url: Some("http://192.168.1.5:8080".to_string()),
            key: Some("sk-bitinf-abcdefghijklmnop".to_string()),
            model: Some("qwen3.8-flash-next-iq3_xxs".to_string()),
            context: Some(32768),
        }
    }

    #[test]
    fn key_is_masked_until_toggled() {
        let key = "sk-bitinf-abcdefghijklmnop";
        let masked = mask_key(key, false);
        assert_eq!(masked, "sk-bitinf-••••");
        assert!(masked.starts_with("sk-bitinf-"));
        assert!(!masked.contains("abcdefghijklmnop"));

        let revealed = mask_key(key, true);
        assert_eq!(revealed, key);
        assert!(revealed.contains("abcdefghijklmnop"));

        let info = sample_info();
        let hidden = connect_lines(&info, 120, true, false);
        assert!(hidden[0].contains("key sk-bitinf-•••• (k show)"));
        assert!(!hidden.join("\n").contains("abcdefghijklmnop"));

        let shown = connect_lines(&info, 120, true, true);
        assert!(shown[0].contains("key sk-bitinf-abcdefghijklmnop (k hide)"));
    }

    #[test]
    fn short_and_unicode_keys_are_cut_by_character() {
        assert_eq!(mask_key("short", false), "short••••");
        assert_eq!(mask_key("éééééééééééé", false), "éééééééééé••••");
        assert_eq!(mask_key("short", true), "short");
    }

    #[test]
    fn no_key_is_off_when_hidden_and_blank_when_revealed() {
        // Reference behavior: `shown = key if self.show_key else (... if key else "off")`.
        assert_eq!(mask_key("", false), "off");
        assert_eq!(mask_key("", true), "");

        let mut info = sample_info();
        info.key = None;
        let hidden = connect_lines(&info, 120, true, false);
        assert!(hidden[0].contains("key off (k show)"));
        assert!(!hidden[0].contains("sk-bitinf-"));

        let shown = connect_lines(&info, 120, true, true);
        assert!(shown[0].contains("key  (k hide)"));
        assert!(!shown.join("\n").contains("sk-bitinf-"));
    }

    #[test]
    fn empty_optional_fields_fall_back_to_bitinf_defaults() {
        let info = ConnectInfo {
            url: "http://127.0.0.1:8080".to_string(),
            urls: vec![],
            lan_url: None,
            key: Some(String::new()),
            model: Some(String::new()),
            context: Some(0),
        };
        assert_eq!(info.model_name(), "bitinf");
        assert_eq!(info.context_size(), 32768);
        let lines = connect_lines(&info, 120, false, false);
        assert_eq!(lines[0], "Connect an app");
        assert!(lines[1].contains("model bitinf"));
        assert!(lines[1].contains("key off"));
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn local_and_lan_are_formatted_with_v1() {
        let info = sample_info();
        assert_eq!(info.local_endpoint(), "http://127.0.0.1:8080");
        assert_eq!(
            info.lan_endpoint().as_deref(),
            Some("http://192.168.1.5:8080")
        );
        assert_eq!(
            info.reachable_v1_urls(),
            vec![
                "http://127.0.0.1:8080/v1".to_string(),
                "http://192.168.1.5:8080/v1".to_string()
            ]
        );

        let compact = connect_lines(&info, 120, true, false);
        assert!(compact[0]
            .contains("Connect an app  http://127.0.0.1:8080/v1  key sk-bitinf-•••• (k show)"));
        assert_eq!(compact[1], "Also http://192.168.1.5:8080/v1");

        let full = connect_lines(&info, 120, false, false);
        assert_eq!(
            full[0..3],
            [
                "Connect an app",
                "     URL http://127.0.0.1:8080/v1    model qwen3.8-flash-next-iq3_xxs    key sk-bitinf-••••  (k show)",
                "     Claude Code and other Anthropic apps use http://127.0.0.1:8080 (no /v1)",
            ]
        );
        assert_eq!(full[3], "     also reachable at http://192.168.1.5:8080/v1");
    }

    #[test]
    fn lan_url_fills_in_when_urls_only_has_the_local_address() {
        let info = ConnectInfo {
            url: "http://127.0.0.1:8080".to_string(),
            urls: vec!["http://127.0.0.1:8080".to_string()],
            lan_url: Some("http://192.168.1.5:8080".to_string()),
            key: Some("sk-bitinf-abcdefghijklmnop".to_string()),
            model: None,
            context: None,
        };
        assert_eq!(
            info.lan_endpoint().as_deref(),
            Some("http://192.168.1.5:8080")
        );
        assert_eq!(
            info.reachable_v1_urls(),
            vec![
                "http://127.0.0.1:8080/v1".to_string(),
                "http://192.168.1.5:8080/v1".to_string()
            ]
        );
        let lines = connect_lines(&info, 60, true, false);
        assert_eq!(lines[1], "Also http://192.168.1.5:8080/v1");
    }

    #[test]
    fn lan_falls_back_to_the_second_url_when_lan_url_is_absent() {
        let mut info = sample_info();
        info.lan_url = None;
        assert_eq!(
            info.lan_endpoint().as_deref(),
            Some("http://192.168.1.5:8080")
        );
        assert_eq!(
            info.endpoints(),
            vec![
                "http://127.0.0.1:8080".to_string(),
                "http://192.168.1.5:8080".to_string()
            ]
        );
        let full = connect_lines(&info, 120, false, false);
        assert!(full
            .iter()
            .any(|line| line.contains("also reachable at http://192.168.1.5:8080/v1")));
    }

    #[test]
    fn lan_falls_back_to_urls_when_lan_url_is_empty_or_local() {
        let mut info = sample_info();
        info.lan_url = Some(String::new());
        assert_eq!(
            info.lan_endpoint().as_deref(),
            Some("http://192.168.1.5:8080")
        );

        info.lan_url = Some("http://127.0.0.1:8080/".to_string());
        assert_eq!(
            info.lan_endpoint().as_deref(),
            Some("http://192.168.1.5:8080")
        );

        info.urls = vec!["http://127.0.0.1:8080/".to_string()];
        assert_eq!(info.lan_endpoint(), None);
        assert_eq!(
            info.reachable_v1_urls(),
            vec!["http://127.0.0.1:8080/v1".to_string()]
        );
    }

    #[test]
    fn reachable_urls_deduplicate_and_normalize_v1() {
        let info = ConnectInfo {
            url: "http://127.0.0.1:8080/v1/".to_string(),
            urls: vec![
                "http://127.0.0.1:8080".to_string(),
                "http://192.168.1.5:8080/v1".to_string(),
                "http://192.168.1.5:8080/".to_string(),
                "https://demo.example.test/".to_string(),
            ],
            lan_url: None,
            key: None,
            model: None,
            context: None,
        };
        assert_eq!(info.local_endpoint(), "http://127.0.0.1:8080");
        assert_eq!(
            info.reachable_v1_urls(),
            vec![
                "http://127.0.0.1:8080/v1".to_string(),
                "http://192.168.1.5:8080/v1".to_string(),
                "https://demo.example.test/v1".to_string()
            ]
        );
        assert_eq!(
            api_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            api_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080/v1"
        );
    }

    #[test]
    fn full_line_drops_the_model_first_when_the_width_is_tight() {
        let info = sample_info();
        let lines = connect_lines(&info, 68, false, false);
        assert_eq!(
            lines[1],
            "     URL http://127.0.0.1:8080/v1    key sk-bitinf-••••  (k show)"
        );
        assert!(!lines[1].contains("qwen3.8"));
        assert!(lines[1].contains("http://127.0.0.1:8080/v1"));
        assert!(lines[1].contains("sk-bitinf-••••"));
    }

    #[test]
    fn fit_line_truncates_with_an_ellipsis() {
        assert_eq!(fit_line("abcdef", 6), "abcdef");
        assert_eq!(fit_line("abcdef", 4), "abc…");
        assert_eq!(fit_line("ééééé", 4), "ééé…");
    }

    #[test]
    fn compact_decision_matches_bitinf_size_thresholds() {
        let info = sample_info();
        let narrow = connect_lines_for_size(&info, 69, 40, false);
        assert!(narrow[0].starts_with("Connect an app  http://127.0.0.1:8080/v1"));

        let short = connect_lines_for_size(&info, 120, 23, false);
        assert!(short[0].starts_with("Connect an app  http://127.0.0.1:8080/v1"));

        let full = connect_lines_for_size(&info, 70, 24, false);
        assert_eq!(full[0], "Connect an app");
        assert!(full[1].starts_with("     URL http://127.0.0.1:8080/v1"));
    }

    #[test]
    fn app_catalog_matches_reference_harness_entries() {
        assert_eq!(connect_app_count(), 9);
        assert_eq!(CONNECT_APPS[0].id, "opencode");
        assert_eq!(CONNECT_APPS[2].id, "claude-code");
        assert_eq!(CONNECT_APPS[8].id, "deepseek-harness");
        assert!(CONNECT_APPS[8].built_in);
        assert_eq!(app_tested(&CONNECT_APPS[8]), "built into BitInf");
        let ids: std::collections::BTreeSet<_> = CONNECT_APPS.iter().map(|app| app.id).collect();
        assert_eq!(ids.len(), connect_app_count());
        assert_eq!(connect_app(connect_app_count()).id, "opencode");
    }

    #[test]
    fn selected_app_row_and_preview_are_marked_and_mask_the_key() {
        let info = sample_info();
        let lines = connect_app_lines(&info, 0, 110, 30, false);
        let text = lines.join("\n");
        assert!(text.contains("> OpenCode"));
        assert!(text.contains("OpenCode setup   ~/.config/opencode/opencode.json"));
        assert!(text.contains("\"baseURL\": \"http://127.0.0.1:8080/v1\""));
        assert!(text.contains("sk-bitinf-••••"));
        assert!(!text.contains("sk-bitinf-abcdefghijklmnop"));

        let claude = connect_app_lines(&info, 2, 110, 30, false);
        let text = claude.join("\n");
        assert!(text.contains("> Claude Code"));
        assert!(text.contains("\"ANTHROPIC_BASE_URL\": \"http://127.0.0.1:8080\""));
        assert!(!text.contains("sk-bitinf-abcdefghijklmnop"));

        let revealed = connect_app_lines(&info, 2, 110, 30, true);
        assert!(revealed.join("\n").contains("sk-bitinf-abcdefghijklmnop"));
    }

    #[test]
    fn narrow_app_table_drops_columns_but_keeps_selected_row() {
        let info = sample_info();
        let lines = connect_app_lines(&info, 8, 44, 8, false);
        assert!(!lines.is_empty());
        assert!(lines.iter().all(|line| line.chars().count() <= 44));
        assert!(lines.iter().any(|line| line.contains("> DeepSeek")));
        assert!(!lines.iter().any(|line| line.contains("Works with")));
    }

    fn fresh_temp_home(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("bitinf-tui-{label}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path).expect("temp home");
        path
    }

    fn serve_check_fixture() -> (String, std::thread::JoinHandle<()>) {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind check stub");
        let port = listener.local_addr().expect("stub address").port();
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept check request");
                let mut request = Vec::new();
                let mut buffer = [0u8; 2048];
                loop {
                    let read = stream.read(&mut buffer).expect("read check request");
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&buffer[..read]);
                    if let Some(header_end) =
                        request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&request[..header_end]).to_string();
                        let content_length = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if request.len() >= header_end + 4 + content_length {
                            break;
                        }
                    }
                }
                let header_end = request
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .expect("request headers");
                let body = String::from_utf8_lossy(&request[header_end + 4..]).to_string();
                let response_body = if body.contains("get_weather") {
                    json!({
                        "choices": [{"message": {"content": null, "tool_calls": [{
                            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                        }]}}]
                    })
                } else {
                    json!({"choices": [{"message": {"content": "pong"}}]})
                };
                let payload = response_body.to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write check response");
            }
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    #[test]
    fn harness_config_generates_reference_files_and_limits() {
        let info = sample_info();
        for app in CONNECT_APPS {
            let config = harness_config(&info, app);
            assert!(!config.limits.is_empty(), "{} limits", app.id);
            if app.built_in {
                assert!(config.files.is_empty());
            } else {
                assert!(!config.files.is_empty(), "{} files", app.id);
                assert_eq!(config.files[0].path, app.config_path.unwrap());
            }
        }

        let opencode = harness_config(&info, connect_app(0));
        let value: Value = serde_json::from_str(&opencode.files[0].text).expect("opencode JSON");
        assert_eq!(
            value
                .pointer("/providers/bitinf/settings/baseURL")
                .and_then(Value::as_str),
            Some("http://127.0.0.1:8080/v1")
        );
        assert_eq!(
            value
                .pointer("/providers/bitinf/settings/apiKey")
                .and_then(Value::as_str),
            Some("sk-bitinf-abcdefghijklmnop")
        );
        let model = "qwen3.8-flash-next-iq3_xxs";
        assert_eq!(
            value
                .pointer(&format!("/providers/bitinf/models/{model}/limit/output"))
                .and_then(Value::as_u64),
            Some(4096)
        );
        assert_eq!(
            value.pointer("/compaction/buffer").and_then(Value::as_u64),
            Some(13672)
        );

        let codex = harness_config(&info, connect_app(1));
        assert!(codex.files[0].text.contains("wire_api = \"responses\""));
        assert_eq!(
            codex.env,
            vec![(
                HARNESS_API_KEY_ENV.to_string(),
                "sk-bitinf-abcdefghijklmnop".to_string()
            )]
        );

        let claude = harness_config(&info, connect_app(2));
        let env: Value = serde_json::from_str(&claude.files[0].text).expect("claude JSON");
        assert_eq!(
            env.pointer("/env/ANTHROPIC_BASE_URL")
                .and_then(Value::as_str),
            Some("http://127.0.0.1:8080")
        );
        assert_eq!(
            env.pointer("/env/CLAUDE_CODE_SIMPLE")
                .and_then(Value::as_str),
            Some("1")
        );
        assert_eq!(
            env.pointer("/env/CLAUDE_CODE_MAX_OUTPUT_TOKENS")
                .and_then(Value::as_str),
            Some("4096")
        );

        let omp = harness_config(&info, connect_app(4));
        assert_eq!(omp.files.len(), 2);
        assert!(omp.files[0]
            .text
            .contains("baseUrl: http://127.0.0.1:8080/v1"));
        assert!(omp.files[1].text.contains("thresholdTokens: 15000"));

        let pi = harness_config(&info, connect_app(5));
        assert_eq!(pi.files.len(), 2);
        let settings: Value = serde_json::from_str(&pi.files[1].text).expect("pi settings JSON");
        assert_eq!(settings["defaultProvider"], "bitinf");
    }

    #[test]
    fn write_harness_file_merges_preserves_custom_cap_and_backs_up() {
        let home = fresh_temp_home("write");
        let info = sample_info();
        let opencode = harness_config(&info, connect_app(0));
        let spec = &opencode.files[0];
        let path = expand_home(&spec.path, &home);
        std::fs::create_dir_all(path.parent().unwrap()).expect("config parent");
        let old = json!({
            "custom_setting": "keep-me",
            "providers": {
                "bitinf": {
                    "models": {
                        "qwen3.8-flash-next-iq3_xxs": {"limit": {"output": 9000}}
                    }
                }
            }
        });
        let old_text = serde_json::to_string_pretty(&old).unwrap();
        std::fs::write(&path, &old_text).expect("seed existing config");

        let first = write_harness_file(spec, &home, true, true).expect("first write");
        assert_eq!(first.action, "merged");
        assert!(first.backup.is_some(), "existing file must be backed up");
        let backup = first.backup.unwrap();
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), old_text);
        let backup_name = backup.file_name().unwrap().to_string_lossy();
        let stamp = backup_name
            .split(".bitinf-bak-")
            .nth(1)
            .expect("backup suffix");
        assert_eq!(
            stamp.len(),
            15,
            "YYYYMMDD-HHMMSS backup stamp: {backup_name}"
        );
        assert!(stamp.chars().enumerate().all(|(index, ch)| {
            if index == 8 {
                ch == '-'
            } else {
                ch.is_ascii_digit()
            }
        }));
        let merged: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(merged["custom_setting"], "keep-me");
        assert_eq!(
            merged.pointer("/providers/bitinf/models/qwen3.8-flash-next-iq3_xxs/limit/output"),
            Some(&json!(9000)),
            "a user-set output cap survives the merge"
        );
        assert_eq!(
            merged
                .pointer("/providers/bitinf/settings/baseURL")
                .and_then(Value::as_str),
            Some("http://127.0.0.1:8080/v1")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }

        let before = std::fs::read(&path).unwrap();
        let second = write_harness_file(spec, &home, true, true).expect("second write");
        assert_eq!(second.action, "unchanged");
        assert!(second.backup.is_none(), "unchanged write makes no backup");
        assert_eq!(std::fs::read(&path).unwrap(), before);

        let codex = harness_config(&info, connect_app(1));
        let created = write_harness_file(&codex.files[0], &home, true, true).expect("create");
        assert_eq!(created.action, "created");
        assert!(created.backup.is_none());
        assert!(created.path.is_file());
        assert!(created
            .path
            .to_string_lossy()
            .replace('\\', "/")
            .contains("/.codex/config.toml"));
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn osc52_clipboard_encodes_the_setup_payload() {
        assert_eq!(osc52_sequence("hello"), "\x1b]52;c;aGVsbG8=\x07");
        let info = sample_info();
        let claude = harness_config(&info, connect_app(2));
        assert!(claude.files[0].text.contains("sk-bitinf-abcdefghijklmnop"));
        assert!(mask_config_text(&claude.files[0].text, info.key_value())
            .contains("sk-bitinf-••••••••"));
    }

    #[test]
    fn run_harness_checks_validates_answer_and_tool_arguments() {
        let (url, handle) = serve_check_fixture();
        let info = ConnectInfo {
            url,
            urls: Vec::new(),
            lan_url: None,
            key: Some("sk-check".to_string()),
            model: Some("check-model".to_string()),
            context: Some(32768),
        };
        let results = run_harness_checks("opencode", &info);
        handle.join().expect("check stub finishes");
        assert_eq!(results.len(), 2);
        assert!(results[0].ok, "{:?}", results[0]);
        assert!(results[1].ok, "{:?}", results[1]);
        assert!(results[1].detail.contains("get_weather"));
        assert!(results[1].detail.contains("Paris"));
    }

    #[test]
    fn response_wire_extractors_cover_chat_responses_and_messages() {
        let responses = json!({"output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "ignore"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "pong"}]}
        ]});
        assert_eq!(answer_text("responses", &responses), "pong");
        let messages = json!({"content": [{"type": "text", "text": "pong"},
            {"type": "tool_use", "name": "get_weather", "input": {"city": "Paris"}}]});
        assert_eq!(answer_text("messages", &messages), "pong");
        assert_eq!(
            tool_calls("messages", &messages),
            vec![("get_weather".to_string(), json!({"city": "Paris"}))]
        );
        let chat = json!({"choices": [{"message": {"content": "pong", "tool_calls": [{
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
        }]}}]});
        assert_eq!(answer_text("chat", &chat), "pong");
        assert_eq!(
            tool_calls("chat", &chat),
            vec![("get_weather".to_string(), json!({"city": "Paris"}))]
        );
    }

    #[test]
    fn header_keeps_the_state_when_it_fits() {
        let info = sample_info();
        let header = info.header_line("[LIVE]", 120);
        assert!(header.starts_with(&format!("{BRAND}  Connect   http://127.0.0.1:8080  ")));
        assert!(header.ends_with("[LIVE]"));
        assert_eq!(header.chars().count(), 120);

        let clipped = info.header_line("[LIVE]", 30);
        assert_eq!(clipped, format!("{BRAND}  Connect   http://127.…"));
    }
}
