//! Provider presets and pure validation for saved API connections.
//!
//! Offline port of the baseline `app/host/server/model-providers.mjs`
//! at baseline `4f07a6b18`: the twenty `PROVIDER_CATALOG` entries, connection
//! kinds and protocols, model row normalization, base URL validation, and the
//! lookup helpers used by the draft form. Persistence, credential storage,
//! model discovery and streaming stay outside this module.

use std::fmt;
use std::net::Ipv6Addr;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The API shapes supported by the host's connection editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProviderProtocol {
    #[serde(rename = "openai-chat")]
    OpenAiChat,
    #[serde(rename = "openai-responses")]
    OpenAiResponses,
    #[serde(rename = "anthropic")]
    Anthropic,
}

impl ProviderProtocol {
    /// Every supported protocol, in the baseline's order.
    pub const ALL: [Self; 3] = [Self::OpenAiChat, Self::OpenAiResponses, Self::Anthropic];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiResponses => "openai-responses",
            Self::Anthropic => "anthropic",
        }
    }
}

impl fmt::Display for ProviderProtocol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderProtocol {
    type Err = ProviderValidationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "openai-chat" => Ok(Self::OpenAiChat),
            "openai-responses" => Ok(Self::OpenAiResponses),
            "anthropic" => Ok(Self::Anthropic),
            _ => Err(ProviderValidationError::UnsupportedProtocol),
        }
    }
}

/// A catalog preset or a connection whose endpoint is entered by the user.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    #[default]
    Provider,
    Custom,
}

/// The reasoning-format choices accepted by the baseline draft form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    Auto,
    Default,
    BitInf,
    Deepseek,
    Effort,
}

impl ReasoningFormat {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Default,
        Self::BitInf,
        Self::Deepseek,
        Self::Effort,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::BitInf => "bitinf",
            Self::Deepseek => "deepseek",
            Self::Effort => "effort",
        }
    }
}

impl fmt::Display for ReasoningFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasoningFormat {
    type Err = ProviderValidationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "default" => Ok(Self::Default),
            "bitinf" => Ok(Self::BitInf),
            "deepseek" => Ok(Self::Deepseek),
            "effort" => Ok(Self::Effort),
            _ => Err(ProviderValidationError::UnsupportedReasoningFormat),
        }
    }
}

/// One frozen entry of `PROVIDER_CATALOG`.
///
/// The baseline catalog carries no model list; models belong to each saved
/// connection and are represented by [`ModelDraft`] and [`ValidatedModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderCatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    /// Empty for presets that require the user to paste a workspace endpoint.
    pub base_url: &'static str,
    pub protocol: ProviderProtocol,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url_hint: Option<&'static str>,
}

/// Baseline `4f07a6b18` `PROVIDER_CATALOG`, in its original order.
pub static PROVIDER_CATALOG: [ProviderCatalogEntry; 20] = [
    ProviderCatalogEntry {
        id: "openai",
        name: "OpenAI",
        base_url: "https://api.openai.com/v1",
        protocol: ProviderProtocol::OpenAiResponses,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "anthropic",
        name: "Anthropic",
        base_url: "https://api.anthropic.com/v1",
        protocol: ProviderProtocol::Anthropic,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "deepseek",
        name: "DeepSeek",
        base_url: "https://api.deepseek.com",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "openrouter",
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "baseten",
        name: "Baseten",
        base_url: "https://inference.baseten.co/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "cerebras",
        name: "Cerebras",
        base_url: "https://api.cerebras.ai/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "fireworks",
        name: "Fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "google",
        name: "Google Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "groq",
        name: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "huggingface",
        name: "Hugging Face",
        base_url: "https://router.huggingface.co/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "minimax",
        name: "MiniMax",
        base_url: "https://api.minimax.io/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "mistral",
        name: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "moonshotai",
        name: "Moonshot AI · Kimi",
        base_url: "https://api.moonshot.ai/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "nvidia",
        name: "NVIDIA",
        base_url: "https://integrate.api.nvidia.com/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "qwen",
        name: "Qwen · Model Studio",
        base_url: "",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: Some(
            "Paste the OpenAI compatible base URL for your workspace and region from Model Studio.",
        ),
    },
    ProviderCatalogEntry {
        id: "qwen-us",
        name: "Qwen · US",
        base_url: "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "together",
        name: "Together AI",
        base_url: "https://api.together.ai/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "vercel-ai-gateway",
        name: "Vercel AI Gateway",
        base_url: "https://ai-gateway.vercel.sh/v1",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "xai",
        name: "xAI",
        base_url: "https://api.x.ai/v1",
        protocol: ProviderProtocol::OpenAiResponses,
        base_url_hint: None,
    },
    ProviderCatalogEntry {
        id: "zai",
        name: "Z.AI",
        base_url: "https://api.z.ai/api/paas/v4",
        protocol: ProviderProtocol::OpenAiChat,
        base_url_hint: None,
    },
];

/// The catalog in baseline order.
pub fn provider_catalog() -> &'static [ProviderCatalogEntry] {
    &PROVIDER_CATALOG
}

/// Find a preset by its exact, case-sensitive id.
pub fn get_provider(id: &str) -> Option<&'static ProviderCatalogEntry> {
    PROVIDER_CATALOG.iter().find(|entry| entry.id == id)
}

/// Resolve the catalog entry for a provider-kind draft; custom drafts never
/// select a preset, even when a stray provider id is present.
pub fn resolve_provider(
    kind: ProviderKind,
    provider_id: Option<&str>,
) -> Result<Option<&'static ProviderCatalogEntry>, ProviderValidationError> {
    match kind {
        ProviderKind::Custom => Ok(None),
        ProviderKind::Provider => provider_id
            .and_then(get_provider)
            .map(Some)
            .ok_or(ProviderValidationError::UnknownProvider),
    }
}

/// A draft's explicit protocol overrides the preset protocol. A custom draft
/// has no preset to fall back to.
pub fn resolve_protocol(
    provider: Option<&ProviderCatalogEntry>,
    requested: Option<ProviderProtocol>,
) -> Result<ProviderProtocol, ProviderValidationError> {
    requested
        .or_else(|| provider.map(|entry| entry.protocol))
        .ok_or(ProviderValidationError::UnsupportedProtocol)
}

/// A trimmed draft display name, falling back to the preset name.
pub fn resolve_connection_name(
    provider: Option<&ProviderCatalogEntry>,
    requested: Option<&str>,
) -> Result<String, ProviderValidationError> {
    let name = requested.map(|value| text(value, 160)).unwrap_or_default();
    if !name.is_empty() {
        return Ok(name);
    }
    provider
        .map(|entry| entry.name.to_owned())
        .ok_or(ProviderValidationError::MissingName)
}

/// Pick the draft URL when it is non-empty, otherwise the preset URL, and
/// normalize it. A blank Qwen preset URL therefore fails until it is supplied.
pub fn resolve_connection_base_url(
    provider: Option<&ProviderCatalogEntry>,
    requested: Option<&str>,
) -> Result<String, ProviderValidationError> {
    let selected = requested
        .filter(|value| !value.is_empty())
        .or_else(|| provider.map(|entry| entry.base_url))
        .unwrap_or("");
    normalize_base_url(selected)
}

/// Typed errors mirroring the baseline draft form's user-facing failures.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProviderValidationError {
    #[error("Enter a full http:// or https:// API address.")]
    InvalidUrl,
    #[error("Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.")]
    InvalidBaseUrl,
    #[error(
        "Enter the API base URL, without /chat/completions, /responses, /messages, or /models."
    )]
    EndpointNotBaseUrl,
    #[error("Choose a model provider.")]
    UnknownProvider,
    #[error("Choose a supported API protocol.")]
    UnsupportedProtocol,
    #[error("Choose a supported reasoning format.")]
    UnsupportedReasoningFormat,
    #[error("Give this connection a display name.")]
    MissingName,
    #[error("Add up to 100 models to one connection.")]
    TooManyModels,
    #[error("Every model needs a model ID.")]
    MissingModelId,
    #[error("Each model ID must be unique within this connection.")]
    DuplicateModelId,
    #[error("Choose at least one model or add its ID.")]
    NoModels,
}

/// One unvalidated model row from a connection draft.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDraft {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub context_max: Option<f64>,
    #[serde(default)]
    pub max_output: Option<f64>,
    #[serde(default)]
    pub vision: Option<bool>,
    #[serde(default)]
    pub reasoning: Option<bool>,
}

/// A model row after the baseline's trimming, fallback and numeric cleanup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidatedModel {
    pub id: String,
    pub name: String,
    pub context_max: Option<f64>,
    pub max_output: Option<f64>,
    pub vision: Option<bool>,
    pub reasoning: Option<bool>,
}

impl ModelDraft {
    /// Validate and normalize one row without the cross-row checks.
    pub fn validate(&self) -> Result<ValidatedModel, ProviderValidationError> {
        let id = text(&self.id, 256);
        if id.is_empty() || id.contains(['\r', '\n']) {
            return Err(ProviderValidationError::MissingModelId);
        }
        let name = self
            .name
            .as_deref()
            .map(|value| text(value, 160))
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| id.clone());
        Ok(ValidatedModel {
            id,
            name,
            context_max: numeric(self.context_max),
            max_output: numeric(self.max_output),
            vision: self.vision,
            reasoning: self.reasoning,
        })
    }
}

/// Mirrors the draft form's model loop: up to 100 rows, a trimmed 256-character
/// id, fallback name, finite non-negative numbers, and unique ids. The baseline
/// draft allows zero rows; [`validate_connection_for_save`] adds the save-time
/// non-empty check.
pub fn validate_models(
    rows: &[ModelDraft],
) -> Result<Vec<ValidatedModel>, ProviderValidationError> {
    if rows.len() > 100 {
        return Err(ProviderValidationError::TooManyModels);
    }
    let mut models = Vec::with_capacity(rows.len());
    for row in rows {
        let model = row.validate()?;
        if models
            .iter()
            .any(|existing: &ValidatedModel| existing.id == model.id)
        {
            return Err(ProviderValidationError::DuplicateModelId);
        }
        models.push(model);
    }
    Ok(models)
}

/// The structural fields of a connection draft. Id passthrough is retained, but
/// the caller owns the "id still exists" check, API-key retention, key secrecy,
/// and persistence, exactly as the host boundary does.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectionDraft {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub kind: ProviderKind,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub protocol: Option<ProviderProtocol>,
    #[serde(default)]
    pub reasoning_format: Option<ReasoningFormat>,
    #[serde(default)]
    pub models: Vec<ModelDraft>,
}

/// The draft output before credentials are attached. `reasoning_format` is
/// `None` for the omitted baseline value `auto`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidatedConnectionDraft {
    pub id: Option<String>,
    pub kind: ProviderKind,
    pub provider: Option<&'static str>,
    pub name: String,
    pub base_url: String,
    pub protocol: ProviderProtocol,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<ReasoningFormat>,
    pub models: Vec<ValidatedModel>,
}

/// Validate the catalog-selected fields of a connection draft. This mirrors
/// the pure portion of `draft(body)` in the baseline; it performs no I/O.
pub fn validate_connection_draft(
    draft: &ConnectionDraft,
) -> Result<ValidatedConnectionDraft, ProviderValidationError> {
    let provider = resolve_provider(draft.kind, draft.provider.as_deref())?;
    let protocol = resolve_protocol(provider, draft.protocol)?;
    let reasoning_format = if protocol == ProviderProtocol::OpenAiChat {
        draft.reasoning_format.unwrap_or(ReasoningFormat::Auto)
    } else {
        ReasoningFormat::Auto
    };
    let name = resolve_connection_name(provider, draft.name.as_deref())?;
    let base_url = resolve_connection_base_url(provider, draft.base_url.as_deref())?;
    let models = validate_models(&draft.models)?;
    Ok(ValidatedConnectionDraft {
        id: draft.id.clone(),
        kind: draft.kind,
        provider: provider.map(|entry| entry.id),
        name,
        base_url,
        protocol,
        reasoning_format: (reasoning_format != ReasoningFormat::Auto).then_some(reasoning_format),
        models,
    })
}

/// The save-time counterpart of [`validate_connection_draft`].
pub fn validate_connection_for_save(
    draft: &ConnectionDraft,
) -> Result<ValidatedConnectionDraft, ProviderValidationError> {
    let connection = validate_connection_draft(draft)?;
    if connection.models.is_empty() {
        return Err(ProviderValidationError::NoModels);
    }
    Ok(connection)
}

/// Normalize an API base URL using the baseline's rules:
/// trim and cap at 2048 characters, require HTTP(S), reject credentials, query
/// and fragment, reject endpoint suffixes, then remove trailing slashes.
///
/// The full WHATWG URL parser (IDN conversion and every percent-encoding
/// case) is intentionally not reproduced; this local parser covers host case,
/// default ports, backslash separators, dot segments and trailing slashes.
pub fn normalize_base_url(value: &str) -> Result<String, ProviderValidationError> {
    let raw = text(value, 2048);
    let (scheme, rest) = raw
        .split_once("://")
        .ok_or(ProviderValidationError::InvalidUrl)?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(ProviderValidationError::InvalidBaseUrl);
    }
    if rest.is_empty() {
        return Err(ProviderValidationError::InvalidUrl);
    }
    if rest.contains(['?', '#']) {
        return Err(ProviderValidationError::InvalidBaseUrl);
    }

    // WHATWG treats backslashes as path separators for special schemes.
    let rest = rest.replace('\\', "/");
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest.as_str(), String::new()),
    };
    if authority.is_empty() {
        return Err(ProviderValidationError::InvalidUrl);
    }

    let host_port = match authority.rsplit_once('@') {
        Some((userinfo, host_port)) => {
            let (username, password) = userinfo.split_once(':').unwrap_or((userinfo, ""));
            if !username.is_empty() || !password.is_empty() {
                return Err(ProviderValidationError::InvalidBaseUrl);
            }
            host_port
        }
        None => authority,
    };
    if host_port.is_empty() || host_port.contains('@') {
        return Err(ProviderValidationError::InvalidUrl);
    }

    let normalized_host_port = normalize_authority(&scheme, host_port)?;
    let mut path = normalize_path(&path).ok_or(ProviderValidationError::InvalidUrl)?;
    let without_trailing_slashes = path.trim_end_matches('/');
    if ["/chat/completions", "/responses", "/messages", "/models"]
        .iter()
        .any(|suffix| without_trailing_slashes.ends_with(suffix))
    {
        return Err(ProviderValidationError::EndpointNotBaseUrl);
    }
    path.truncate(without_trailing_slashes.len());
    Ok(format!("{scheme}://{normalized_host_port}{path}"))
}

fn normalize_authority(scheme: &str, authority: &str) -> Result<String, ProviderValidationError> {
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed
            .find(']')
            .ok_or(ProviderValidationError::InvalidUrl)?;
        let host = &bracketed[..end];
        let address = Ipv6Addr::from_str(host).map_err(|_| ProviderValidationError::InvalidUrl)?;
        let rest = &bracketed[end + 1..];
        let port = if rest.is_empty() {
            None
        } else {
            Some(
                rest.strip_prefix(':')
                    .ok_or(ProviderValidationError::InvalidUrl)?,
            )
        };
        (format!("[{address}]"), port)
    } else {
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => {
                if port.contains(':') {
                    return Err(ProviderValidationError::InvalidUrl);
                }
                (host, Some(port))
            }
            None => (authority, None),
        };
        if host.is_empty()
            || host
                .chars()
                .any(|ch| ch.is_whitespace() || ch.is_control() || "<>\"{}|^`".contains(ch))
        {
            return Err(ProviderValidationError::InvalidUrl);
        }
        (host.to_ascii_lowercase(), port)
    };

    let port = match port {
        None | Some("") => None,
        Some(port) => {
            if !port.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(ProviderValidationError::InvalidUrl);
            }
            let port = port
                .parse::<u16>()
                .map_err(|_| ProviderValidationError::InvalidUrl)?;
            let default = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
            (!default).then_some(port)
        }
    };
    Ok(match port {
        Some(port) => format!("{host}:{port}"),
        None => host,
    })
}

/// Resolve `.` and `..` path segments. Returns `None` for malformed control
/// characters so they cannot pass as a usable endpoint.
fn normalize_path(path: &str) -> Option<String> {
    if path.is_empty() {
        return Some(String::new());
    }
    if path.chars().any(|ch| ch.is_control()) {
        return None;
    }
    let mut segments: Vec<&str> = Vec::new();
    for segment in path.split('/').skip(1) {
        match segment {
            "." => {}
            ".." => {
                segments.pop();
            }
            _ => segments.push(segment),
        }
    }
    let trailing_slash = matches!(path.rsplit('/').next(), Some("." | "..")) || path.ends_with('/');
    let mut normalized = String::from("/");
    normalized.push_str(&segments.join("/"));
    if trailing_slash && !normalized.ends_with('/') {
        normalized.push('/');
    }
    Some(normalized)
}

/// Portable approximation of the baseline `text(value, max)`: trim surrounding
/// whitespace, then cap at `max` Unicode scalar values.
fn text(value: &str, max: usize) -> String {
    value.trim().chars().take(max).collect()
}

/// Baseline `numeric`: only finite, non-negative numbers survive.
fn numeric(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite() && *number >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const EXPECTED: [(&str, &str, &str, ProviderProtocol); 20] = [
        (
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            ProviderProtocol::OpenAiResponses,
        ),
        (
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com/v1",
            ProviderProtocol::Anthropic,
        ),
        (
            "deepseek",
            "DeepSeek",
            "https://api.deepseek.com",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "baseten",
            "Baseten",
            "https://inference.baseten.co/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "cerebras",
            "Cerebras",
            "https://api.cerebras.ai/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "fireworks",
            "Fireworks",
            "https://api.fireworks.ai/inference/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "google",
            "Google Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "groq",
            "Groq",
            "https://api.groq.com/openai/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "huggingface",
            "Hugging Face",
            "https://router.huggingface.co/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "minimax",
            "MiniMax",
            "https://api.minimax.io/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "mistral",
            "Mistral",
            "https://api.mistral.ai/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "moonshotai",
            "Moonshot AI · Kimi",
            "https://api.moonshot.ai/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "nvidia",
            "NVIDIA",
            "https://integrate.api.nvidia.com/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "qwen",
            "Qwen · Model Studio",
            "",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "qwen-us",
            "Qwen · US",
            "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "together",
            "Together AI",
            "https://api.together.ai/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "vercel-ai-gateway",
            "Vercel AI Gateway",
            "https://ai-gateway.vercel.sh/v1",
            ProviderProtocol::OpenAiChat,
        ),
        (
            "xai",
            "xAI",
            "https://api.x.ai/v1",
            ProviderProtocol::OpenAiResponses,
        ),
        (
            "zai",
            "Z.AI",
            "https://api.z.ai/api/paas/v4",
            ProviderProtocol::OpenAiChat,
        ),
    ];

    #[test]
    fn catalog_matches_all_twenty_baseline_entries_in_order() {
        assert_eq!(provider_catalog().len(), 20);
        assert_eq!(PROVIDER_CATALOG.len(), EXPECTED.len());
        for (entry, (id, name, base_url, protocol)) in PROVIDER_CATALOG.iter().zip(EXPECTED.iter())
        {
            assert_eq!(entry.id, *id);
            assert_eq!(entry.name, *name);
            assert_eq!(entry.base_url, *base_url);
            assert_eq!(entry.protocol, *protocol);
            assert!(!entry.id.trim().is_empty());
            assert!(!entry.name.trim().is_empty());
        }
    }

    #[test]
    fn catalog_fields_are_unique_and_preset_urls_normalize_unchanged() {
        let mut ids = std::collections::BTreeSet::new();
        for entry in provider_catalog() {
            assert!(ids.insert(entry.id), "duplicate id {}", entry.id);
            if entry.base_url.is_empty() {
                assert_eq!(entry.id, "qwen");
                assert!(entry.base_url_hint.is_some());
            } else {
                assert_eq!(entry.base_url_hint, None, "unexpected hint {}", entry.id);
                assert!(entry.base_url.starts_with("https://"));
                assert_eq!(normalize_base_url(entry.base_url).unwrap(), entry.base_url);
            }
        }
        assert_eq!(ids.len(), 20);
        assert_eq!(
            get_provider("qwen").unwrap().base_url_hint,
            Some(
                "Paste the OpenAI compatible base URL for your workspace and region from Model Studio."
            )
        );
        assert_eq!(
            PROVIDER_CATALOG
                .iter()
                .filter(|entry| entry.protocol == ProviderProtocol::OpenAiResponses)
                .map(|entry| entry.id)
                .collect::<Vec<_>>(),
            vec!["openai", "xai"]
        );
        assert_eq!(
            PROVIDER_CATALOG
                .iter()
                .filter(|entry| entry.protocol == ProviderProtocol::Anthropic)
                .map(|entry| entry.id)
                .collect::<Vec<_>>(),
            vec!["anthropic"]
        );
    }

    #[test]
    fn catalog_serializes_baseline_camel_case_and_omits_absent_hints() {
        assert_eq!(
            serde_json::to_value(get_provider("openai").unwrap()).unwrap(),
            json!({
                "id": "openai",
                "name": "OpenAI",
                "baseUrl": "https://api.openai.com/v1",
                "protocol": "openai-responses"
            })
        );
        assert_eq!(
            serde_json::to_value(get_provider("qwen").unwrap()).unwrap(),
            json!({
                "id": "qwen",
                "name": "Qwen · Model Studio",
                "baseUrl": "",
                "protocol": "openai-chat",
                "baseUrlHint": "Paste the OpenAI compatible base URL for your workspace and region from Model Studio."
            })
        );
    }

    #[test]
    fn lookup_is_exact_and_enumeration_preserves_order() {
        assert_eq!(get_provider("deepseek").unwrap().name, "DeepSeek");
        assert_eq!(
            get_provider("vercel-ai-gateway").unwrap().name,
            "Vercel AI Gateway"
        );
        assert!(get_provider("DeepSeek").is_none());
        assert!(get_provider(" deepseek").is_none());
        assert!(get_provider("missing").is_none());
        assert_eq!(
            provider_catalog()
                .iter()
                .map(|entry| entry.id)
                .collect::<Vec<_>>(),
            EXPECTED.iter().map(|entry| entry.0).collect::<Vec<_>>()
        );
        assert_eq!(provider_catalog().first().unwrap().id, "openai");
        assert_eq!(provider_catalog().last().unwrap().id, "zai");
    }

    #[test]
    fn provider_kind_resolution_requires_a_preset_for_provider_only() {
        assert_eq!(
            resolve_provider(ProviderKind::Provider, Some("anthropic"))
                .unwrap()
                .unwrap()
                .id,
            "anthropic"
        );
        assert_eq!(
            resolve_provider(ProviderKind::Provider, None),
            Err(ProviderValidationError::UnknownProvider)
        );
        assert_eq!(
            resolve_provider(ProviderKind::Provider, Some("openai-compatible")),
            Err(ProviderValidationError::UnknownProvider)
        );
        assert_eq!(
            resolve_provider(ProviderKind::Custom, Some("openai")),
            Ok(None)
        );
    }

    #[test]
    fn protocol_and_reasoning_format_parse_strictly_and_round_trip_serde() {
        for protocol in ProviderProtocol::ALL {
            assert_eq!(protocol.as_str().parse(), Ok(protocol));
            let encoded = serde_json::to_string(&protocol).unwrap();
            assert_eq!(encoded, format!("\"{}\"", protocol.as_str()));
            assert_eq!(
                serde_json::from_str::<ProviderProtocol>(&encoded).unwrap(),
                protocol
            );
        }
        assert_eq!(
            "chat".parse::<ProviderProtocol>(),
            Err(ProviderValidationError::UnsupportedProtocol)
        );
        assert_eq!(
            resolve_protocol(get_provider("anthropic"), None),
            Ok(ProviderProtocol::Anthropic)
        );
        assert_eq!(
            resolve_protocol(get_provider("openai"), Some(ProviderProtocol::OpenAiChat)),
            Ok(ProviderProtocol::OpenAiChat)
        );
        assert_eq!(
            resolve_protocol(None, None),
            Err(ProviderValidationError::UnsupportedProtocol)
        );

        for format in ReasoningFormat::ALL {
            assert_eq!(format.as_str().parse(), Ok(format));
            let encoded = serde_json::to_string(&format).unwrap();
            assert_eq!(encoded, format!("\"{}\"", format.as_str()));
            assert_eq!(
                serde_json::from_str::<ReasoningFormat>(&encoded).unwrap(),
                format
            );
        }
        assert_eq!(
            "openrouter".parse::<ReasoningFormat>(),
            Err(ProviderValidationError::UnsupportedReasoningFormat)
        );
    }

    #[test]
    fn base_urls_are_normalized_and_forbidden_shapes_are_typed_errors() {
        for (input, expected) in [
            ("https://api.openai.com/v1/", "https://api.openai.com/v1"),
            (
                " https://API.OPENAI.COM:443/v1// ",
                "https://api.openai.com/v1",
            ),
            (
                "http://192.168.1.20:1234/v1/",
                "http://192.168.1.20:1234/v1",
            ),
            ("http://localhost:80", "http://localhost"),
            ("https://example.com", "https://example.com"),
            (
                "https://example.com/a/./b/../v1/",
                "https://example.com/a/v1",
            ),
            ("https://[::1]:443/v1/", "https://[::1]/v1"),
        ] {
            assert_eq!(normalize_base_url(input).unwrap(), expected, "{input}");
        }

        for input in [
            "file:///tmp",
            "https://user:pass@example.com/v1",
            "https://user@example.com/v1",
            "https://a/v1?key=secret",
            "https://a/v1#fragment",
        ] {
            assert_eq!(
                normalize_base_url(input),
                Err(ProviderValidationError::InvalidBaseUrl),
                "{input}"
            );
        }
        for input in [
            "https://a/v1/chat/completions",
            "https://a/v1/chat/completions/",
            "https://a/v1/responses",
            "https://a/v1/messages",
            "https://a/v1/models/",
        ] {
            assert_eq!(
                normalize_base_url(input),
                Err(ProviderValidationError::EndpointNotBaseUrl),
                "{input}"
            );
        }
        for input in [
            "",
            "   ",
            "not a url",
            "https://",
            "https:///v1",
            "https://a:99999",
        ] {
            assert_eq!(
                normalize_base_url(input),
                Err(ProviderValidationError::InvalidUrl),
                "{input}"
            );
        }
    }

    #[test]
    fn model_rows_trim_default_and_sanitize_numbers_like_the_baseline() {
        let rows = vec![ModelDraft {
            id: "  my-model  ".into(),
            name: Some("  My Model  ".into()),
            context_max: Some(128_000.0),
            max_output: Some(8192.5),
            vision: Some(true),
            reasoning: Some(false),
        }];
        assert_eq!(
            validate_models(&rows).unwrap(),
            vec![ValidatedModel {
                id: "my-model".into(),
                name: "My Model".into(),
                context_max: Some(128_000.0),
                max_output: Some(8192.5),
                vision: Some(true),
                reasoning: Some(false),
            }]
        );

        let rows = vec![ModelDraft {
            id: "x".into(),
            name: Some("   ".into()),
            context_max: Some(-1.0),
            max_output: Some(f64::NAN),
            ..ModelDraft::default()
        }];
        assert_eq!(
            validate_models(&rows).unwrap(),
            vec![ValidatedModel {
                id: "x".into(),
                name: "x".into(),
                context_max: None,
                max_output: None,
                vision: None,
                reasoning: None,
            }]
        );
    }

    #[test]
    fn model_rows_enforce_limits_ids_and_uniqueness() {
        assert!(validate_models(&[]).unwrap().is_empty());
        assert_eq!(
            validate_models(&[ModelDraft::default()]),
            Err(ProviderValidationError::MissingModelId)
        );
        assert_eq!(
            validate_models(&[ModelDraft {
                id: "line\r\nbreak".into(),
                ..ModelDraft::default()
            }]),
            Err(ProviderValidationError::MissingModelId)
        );
        assert_eq!(
            validate_models(&[
                ModelDraft {
                    id: " same ".into(),
                    ..ModelDraft::default()
                },
                ModelDraft {
                    id: "same".into(),
                    ..ModelDraft::default()
                },
            ]),
            Err(ProviderValidationError::DuplicateModelId)
        );

        let hundred = (0..100)
            .map(|index| ModelDraft {
                id: format!("model-{index}"),
                ..ModelDraft::default()
            })
            .collect::<Vec<_>>();
        assert_eq!(validate_models(&hundred).unwrap().len(), 100);
        let mut hundred_one = hundred;
        hundred_one.push(ModelDraft {
            id: "model-100".into(),
            ..ModelDraft::default()
        });
        assert_eq!(
            validate_models(&hundred_one),
            Err(ProviderValidationError::TooManyModels)
        );
    }

    #[test]
    fn provider_draft_uses_catalog_defaults_and_keeps_model_data() {
        let draft = ConnectionDraft {
            id: Some("connection-1".into()),
            kind: ProviderKind::Provider,
            provider: Some("deepseek".into()),
            models: vec![ModelDraft {
                id: " deepseek-chat ".into(),
                name: Some("DeepSeek Chat".into()),
                context_max: Some(128_000.0),
                max_output: Some(-4.0),
                vision: None,
                reasoning: Some(true),
            }],
            ..ConnectionDraft::default()
        };
        let validated = validate_connection_for_save(&draft).unwrap();
        assert_eq!(validated.id.as_deref(), Some("connection-1"));
        assert_eq!(validated.kind, ProviderKind::Provider);
        assert_eq!(validated.provider, Some("deepseek"));
        assert_eq!(validated.name, "DeepSeek");
        assert_eq!(validated.base_url, "https://api.deepseek.com");
        assert_eq!(validated.protocol, ProviderProtocol::OpenAiChat);
        assert_eq!(validated.reasoning_format, None);
        assert_eq!(validated.models[0].id, "deepseek-chat");
        assert_eq!(validated.models[0].name, "DeepSeek Chat");
        assert_eq!(validated.models[0].max_output, None);
    }

    #[test]
    fn custom_and_override_drafts_follow_the_baselines_precedence() {
        let custom = ConnectionDraft {
            kind: ProviderKind::Custom,
            provider: Some("openai".into()),
            name: Some("  Other PC  ".into()),
            base_url: Some("http://192.168.1.20:1234/v1/".into()),
            protocol: Some(ProviderProtocol::OpenAiChat),
            reasoning_format: Some(ReasoningFormat::Deepseek),
            models: vec![ModelDraft {
                id: "my-model".into(),
                ..ModelDraft::default()
            }],
            ..ConnectionDraft::default()
        };
        let validated = validate_connection_for_save(&custom).unwrap();
        assert_eq!(validated.kind, ProviderKind::Custom);
        assert_eq!(validated.provider, None);
        assert_eq!(validated.name, "Other PC");
        assert_eq!(validated.base_url, "http://192.168.1.20:1234/v1");
        assert_eq!(validated.protocol, ProviderProtocol::OpenAiChat);
        assert_eq!(validated.reasoning_format, Some(ReasoningFormat::Deepseek));

        let override_draft = ConnectionDraft {
            kind: ProviderKind::Provider,
            provider: Some("openai".into()),
            name: Some("My endpoint".into()),
            base_url: Some("https://proxy.example/v1/".into()),
            protocol: Some(ProviderProtocol::Anthropic),
            reasoning_format: Some(ReasoningFormat::Deepseek),
            models: vec![ModelDraft {
                id: "claude".into(),
                ..ModelDraft::default()
            }],
            ..ConnectionDraft::default()
        };
        let validated = validate_connection_for_save(&override_draft).unwrap();
        assert_eq!(validated.provider, Some("openai"));
        assert_eq!(validated.name, "My endpoint");
        assert_eq!(validated.base_url, "https://proxy.example/v1");
        assert_eq!(validated.protocol, ProviderProtocol::Anthropic);
        assert_eq!(validated.reasoning_format, None);
    }

    #[test]
    fn draft_errors_match_baseline_order_and_save_adds_the_model_check() {
        let no_provider = ConnectionDraft::default();
        assert_eq!(
            validate_connection_draft(&no_provider),
            Err(ProviderValidationError::UnknownProvider)
        );

        let custom_no_protocol = ConnectionDraft {
            kind: ProviderKind::Custom,
            name: Some("Custom".into()),
            base_url: Some("http://localhost:1234/v1".into()),
            ..ConnectionDraft::default()
        };
        assert_eq!(
            validate_connection_draft(&custom_no_protocol),
            Err(ProviderValidationError::UnsupportedProtocol)
        );

        let custom_no_name = ConnectionDraft {
            kind: ProviderKind::Custom,
            base_url: Some("http://localhost:1234/v1".into()),
            protocol: Some(ProviderProtocol::OpenAiChat),
            ..ConnectionDraft::default()
        };
        assert_eq!(
            validate_connection_draft(&custom_no_name),
            Err(ProviderValidationError::MissingName)
        );

        let qwen_without_url = ConnectionDraft {
            kind: ProviderKind::Provider,
            provider: Some("qwen".into()),
            protocol: None,
            ..ConnectionDraft::default()
        };
        assert_eq!(
            validate_connection_draft(&qwen_without_url),
            Err(ProviderValidationError::InvalidUrl)
        );

        let empty_models = ConnectionDraft {
            kind: ProviderKind::Provider,
            provider: Some("openai".into()),
            ..ConnectionDraft::default()
        };
        let validated = validate_connection_draft(&empty_models).unwrap();
        assert_eq!(validated.name, "OpenAI");
        assert!(validated.models.is_empty());
        assert_eq!(
            validate_connection_for_save(&empty_models),
            Err(ProviderValidationError::NoModels)
        );

        let empty_url_falls_back = ConnectionDraft {
            kind: ProviderKind::Provider,
            provider: Some("openai".into()),
            base_url: Some(String::new()),
            ..ConnectionDraft::default()
        };
        assert_eq!(
            validate_connection_draft(&empty_url_falls_back)
                .unwrap()
                .base_url,
            "https://api.openai.com/v1"
        );
    }

    #[test]
    fn draft_json_uses_camel_case_and_typed_enums() {
        let draft: ConnectionDraft = serde_json::from_value(json!({
            "kind": "custom",
            "name": "Local",
            "baseUrl": "http://localhost:1234/v1/",
            "protocol": "openai-chat",
            "models": [{
                "id": "local-model",
                "contextMax": 32768,
                "maxOutput": 4096,
                "vision": false,
                "reasoning": true
            }]
        }))
        .unwrap();
        let validated = validate_connection_for_save(&draft).unwrap();
        assert_eq!(validated.protocol, ProviderProtocol::OpenAiChat);
        assert_eq!(validated.base_url, "http://localhost:1234/v1");
        assert_eq!(validated.models[0].context_max, Some(32768.0));
        assert_eq!(validated.models[0].max_output, Some(4096.0));
        assert_eq!(validated.models[0].vision, Some(false));
        assert_eq!(validated.models[0].reasoning, Some(true));

        let encoded = serde_json::to_value(&validated).unwrap();
        assert_eq!(encoded["provider"], serde_json::Value::Null);
        assert!(encoded.get("reasoningFormat").is_none());
        assert_eq!(encoded["models"][0]["contextMax"], json!(32768.0));
        assert!(serde_json::from_value::<ConnectionDraft>(json!({
            "kind": "custom",
            "protocol": "not-a-protocol"
        }))
        .is_err());
    }
}
