//! Feed fetching and update decisions for BitInf.
//!
//! Port slice of Upstream `terminal/control/feed.py` (`feed_name`,
//! `fetch`, `verify_and_parse`), `feed_models.py` / `updater.py`
//! (`decide_engine`, `decide_control`, `decide_app`, `pending_changes`) and
//! `engine_update.py` at baseline `4f07a6b18`.
//!
//! What this module does:
//!
//! - [`fetch_feed`] resolves a feed source the way Upstream does (an explicit
//!   `*.json` URL, or a directory-style source with `upstream-feed.json` /
//!   `upstream-feed-linux-aarch64.json` appended), fetches the document and its
//!   detached `.sig` over HTTPS or loopback HTTP, applies a request timeout and
//!   a hard byte bound, parses with [`Feed::parse`], and applies the channel,
//!   expiry and sequence guards.
//! - Signature verification is a hook: [`FeedVerifier`]. Upstream signs the feed
//!   with Ed25519 (`signing.py`: `{"alg":"ed25519","key_id","value"}` over the
//!   exact payload bytes). No Ed25519 implementation or crypto crate is
//!   available to this crate, so [`fetch_feed`] never pretends a signature was
//!   checked: without a verifier it returns
//!   [`VerificationOutcome::Unverified`] with a reason, while still parsing
//!   and guarding the feed. A verifier that reports a present-but-invalid
//!   signature makes the fetch fail with [`FeedFetchError::Verification`].
//!   [`PinnedSha256Verifier`] is a real built-in verifier for an out-of-band
//!   pinned payload hash.
//! - [`plan_update`] compares installed versions with what the feed offers and
//!   returns a typed [`UpdatePlan`] with separate engine, Control and app
//!   decisions, their Upstream status words and the pending change lines.
//!
//! Differences from Upstream, on purpose:
//!
//! - Only network sources are fetched here (`https://`, or `http://` to a
//!   loopback host). Local folder / `file://` sources and the automatic-fetch
//!   network policy cache belong to other slices.
//! - Redirects are not followed; a 3xx answer is an HTTP status error.
//! - Engine selection checks platform, backend, `min_runtime` and the NVIDIA
//!   `min_driver` from the supplied [`UpdateContext`], and keeps the installed
//!   CUDA/HIP variant among equal versions. GPU architecture / gfx coverage,
//!   driver probing, locally installed copies, failed-before marks and the
//!   active-Control override are not computed here; callers pass the resolved
//!   installed versions in [`UpdateContext`].

use std::fmt;
use std::net::IpAddr;
use std::time::Duration;

use chrono::{DateTime, Utc};
use reqwest::{Client, Response, StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::feed::{
    app_version_key, version_key, AppPlatformEntry, ControlPackage, EnginePackage, Feed, FeedError,
    AARCH64_FEED_NAME, FEED_NAME, SIGNATURE_SUFFIX,
};

/// Default request timeout, matching `feed.fetch(timeout=30)`.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Default document limit, matching `transfer.SMALL_LIMIT` (8 MiB).
pub const DEFAULT_MAX_FEED_BYTES: u64 = 8 << 20;
/// Detached signatures are a small JSON document; this bound is tighter than
/// the feed limit on purpose.
pub const DEFAULT_MAX_SIGNATURE_BYTES: u64 = 64 * 1024;

// --------------------------------------------------------------------------- errors

/// The detached signature was present but did not verify, or the verifier
/// could not process it. A [`FeedVerifier`] returns this only for a real
/// verification failure; "I have no key material" is
/// [`VerificationOutcome::Unverified`], not an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError(pub String);

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VerifyError {}

/// Everything that can go wrong while reading a feed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedFetchError {
    /// Unsupported scheme, malformed URL, or plain HTTP to a non-loopback host.
    InvalidUrl(String),
    /// Connecting, sending or reading the response failed (includes timeout).
    Request { url: String, message: String },
    /// The server answered with a non-success status.
    HttpStatus { url: String, status: u16 },
    /// The document exceeded its byte bound (declared length or streamed bytes).
    TooLarge { url: String, limit: u64 },
    /// `require_signature` is set and no detached `.sig` was served.
    MissingSignature { url: String },
    /// A verifier rejected the payload or its signature.
    Verification(VerifyError),
    /// The payload parsed but failed a feed guard, or was not a valid feed.
    Feed(FeedError),
}

impl FeedFetchError {
    /// CLI exit code convention of the Python feed path: validation errors 5,
    /// unreachable/oversized reads 6.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidUrl(_) | Self::Verification(_) => 5,
            Self::Request { .. }
            | Self::HttpStatus { .. }
            | Self::TooLarge { .. }
            | Self::MissingSignature { .. } => 6,
            Self::Feed(error) => error.exit_code(),
        }
    }
}

impl fmt::Display for FeedFetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(message) => f.write_str(message),
            Self::Request { url, message } => {
                write!(f, "the update feed could not be read from {url}: {message}")
            }
            Self::HttpStatus { url, status } => write!(f, "{url} answered HTTP {status}"),
            Self::TooLarge { url, limit } => write!(f, "{url} is larger than {limit} bytes"),
            Self::MissingSignature { url } => {
                write!(f, "the update feed's signature file {url} was not served")
            }
            Self::Verification(error) => {
                write!(f, "the update feed is not trusted: {error}")
            }
            Self::Feed(error) => f.write_str(error.message()),
        }
    }
}

impl std::error::Error for FeedFetchError {}

impl From<FeedError> for FeedFetchError {
    fn from(error: FeedError) -> Self {
        Self::Feed(error)
    }
}

impl From<VerifyError> for FeedFetchError {
    fn from(error: VerifyError) -> Self {
        Self::Verification(error)
    }
}

// --------------------------------------------------------------------------- verification hook

/// How a payload was authenticated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationMethod {
    /// Detached Ed25519 signature in Upstream's `.sig` format (through a
    /// supplied [`FeedVerifier`]).
    Ed25519,
    /// SHA-256 pin supplied out of band ([`PinnedSha256Verifier`]).
    Sha256Pin,
    /// Any other verifier implementation.
    Custom,
}

/// Result of verifying a fetched feed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VerificationOutcome {
    /// The payload was authenticated. `key_id` is the signing key when the
    /// verifier knows one (empty for a hash pin).
    Verified {
        method: VerificationMethod,
        key_id: String,
    },
    /// The payload was read but nothing authenticated it. The reason is always
    /// present so callers never mistake this for a verified feed.
    Unverified { reason: String },
}

impl VerificationOutcome {
    pub fn is_verified(&self) -> bool {
        matches!(self, Self::Verified { .. })
    }

    pub fn key_id(&self) -> Option<&str> {
        match self {
            Self::Verified { key_id, .. } if !key_id.is_empty() => Some(key_id),
            _ => None,
        }
    }
}

/// Hook that checks a fetched feed.
///
/// `signature` is the raw bytes of the detached `.sig` document when the
/// source served one, otherwise `None`. Implementations that check Upstream's
/// Ed25519 signature parse that JSON (`alg`, `key_id`, base64 `value`) and
/// verify it over the exact `payload` bytes with a trusted key:
///
/// - return `Ok(Verified { method: Ed25519, key_id })` only after a successful
///   check;
/// - return `Ok(Unverified { reason })` when the implementation has no key
///   material or no signature to check;
/// - return `Err(VerifyError)` when a signature is present and wrong.
///
/// A verifier must not treat "no signature" as verified.
pub trait FeedVerifier: Send + Sync {
    fn verify(
        &self,
        payload: &[u8],
        signature: Option<&[u8]>,
        source: &str,
    ) -> Result<VerificationOutcome, VerifyError>;
}

/// Lower-case hex SHA-256 of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Verifies the exact feed payload against an out-of-band SHA-256 pin.
///
/// This checks the payload bytes only. The detached `.sig` (if served) is not
/// checked by this verifier; a successful result therefore reports
/// [`VerificationMethod::Sha256Pin`], never `Ed25519`. Combine it with a
/// signature verifier in a custom [`FeedVerifier`] when both are wanted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedSha256Verifier {
    expected_sha256: String,
}

impl PinnedSha256Verifier {
    pub fn new(expected_sha256: impl Into<String>) -> Self {
        Self {
            expected_sha256: expected_sha256.into().trim().to_ascii_lowercase(),
        }
    }

    pub fn expected_sha256(&self) -> &str {
        &self.expected_sha256
    }
}

impl FeedVerifier for PinnedSha256Verifier {
    fn verify(
        &self,
        payload: &[u8],
        _signature: Option<&[u8]>,
        _source: &str,
    ) -> Result<VerificationOutcome, VerifyError> {
        let actual = sha256_hex(payload);
        if actual.eq_ignore_ascii_case(&self.expected_sha256) {
            Ok(VerificationOutcome::Verified {
                method: VerificationMethod::Sha256Pin,
                key_id: String::new(),
            })
        } else {
            Err(VerifyError(format!(
                "the update feed's SHA-256 is {actual}, expected {}",
                self.expected_sha256
            )))
        }
    }
}

// --------------------------------------------------------------------------- URL and fetch

/// The feed file name for a platform, as `feed.feed_name`.
pub fn feed_name(platform: Option<&str>) -> &'static str {
    if platform == Some("linux-aarch64") {
        AARCH64_FEED_NAME
    } else {
        FEED_NAME
    }
}

fn host_is_loopback(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if bare.eq_ignore_ascii_case("localhost") || bare.to_ascii_lowercase().ends_with(".localhost") {
        return true;
    }
    bare.parse::<IpAddr>()
        .is_ok_and(|address| address.is_loopback())
}

fn validate_feed_url(url: &Url) -> Result<(), FeedFetchError> {
    match url.scheme() {
        "https" => Ok(()),
        "http" => {
            if url.host_str().is_some_and(host_is_loopback) {
                Ok(())
            } else {
                Err(FeedFetchError::InvalidUrl(format!(
                    "{url} uses plain http for a non-loopback host; the update feed requires https"
                )))
            }
        }
        other => Err(FeedFetchError::InvalidUrl(format!(
            "{url} uses the unsupported scheme {other:?}; the update feed is read from https (or loopback http)"
        ))),
    }
}

/// Resolve a feed source to the exact document URL.
///
/// A source whose last path segment already ends in `.json` is used as given
/// (whatever the platform). Otherwise the platform's feed file name is
/// appended, matching `feed.fetch`'s directory-style handling.
pub fn resolve_feed_url(source: &str, platform: Option<&str>) -> Result<String, FeedFetchError> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(FeedFetchError::InvalidUrl(
            "the update feed source is empty".to_string(),
        ));
    }
    let location = if trimmed
        .rsplit('/')
        .next()
        .is_some_and(|last| last.ends_with(".json"))
    {
        trimmed.to_string()
    } else {
        format!("{}/{}", trimmed.trim_end_matches('/'), feed_name(platform))
    };
    let url = Url::parse(&location)
        .map_err(|error| FeedFetchError::InvalidUrl(format!("{location}: {error}")))?;
    validate_feed_url(&url)?;
    Ok(url.to_string())
}

/// Options of one feed read.
#[derive(Debug, Clone)]
pub struct FetchOptions {
    /// Per-request timeout, covering connect, headers and the whole body.
    pub timeout: Duration,
    /// Hard bound for the feed document in bytes.
    pub max_feed_bytes: u64,
    /// Hard bound for the detached `.sig` document in bytes.
    pub max_signature_bytes: u64,
    /// Whether a missing detached signature is an error (Upstream's behaviour).
    /// With `false`, a 404/410 `.sig` yields an unverified result instead.
    pub require_signature: bool,
    /// Guard: the feed's channel must equal this value.
    pub expected_channel: Option<String>,
    /// Guard: a feed with a lower sequence than this is refused as a replay.
    pub last_sequence: Option<u64>,
    /// Clock for the expiry guard; defaults to `Utc::now()`.
    pub now: Option<DateTime<Utc>>,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_FETCH_TIMEOUT,
            max_feed_bytes: DEFAULT_MAX_FEED_BYTES,
            max_signature_bytes: DEFAULT_MAX_SIGNATURE_BYTES,
            require_signature: true,
            expected_channel: None,
            last_sequence: None,
            now: None,
        }
    }
}

/// A feed read from the network, with its verification outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct FetchedFeed {
    /// Parsed feed. `source` is the exact document URL, `raw` the payload
    /// bytes and `signature` the detached `.sig` bytes when one was served.
    pub feed: Feed,
    /// What was actually verified; never assumed.
    pub verification: VerificationOutcome,
    /// Number of payload bytes read.
    pub payload_bytes: usize,
    /// Number of detached signature bytes, when served.
    pub signature_bytes: Option<usize>,
}

async fn send(client: &Client, url: &str) -> Result<Response, FeedFetchError> {
    client
        .get(url)
        .send()
        .await
        .map_err(|error| FeedFetchError::Request {
            url: url.to_string(),
            message: error.to_string(),
        })
}

async fn read_bounded(
    mut response: Response,
    url: &str,
    limit: u64,
) -> Result<Vec<u8>, FeedFetchError> {
    if let Some(length) = response.content_length() {
        if length > limit {
            return Err(FeedFetchError::TooLarge {
                url: url.to_string(),
                limit,
            });
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| FeedFetchError::Request {
            url: url.to_string(),
            message: error.to_string(),
        })?
    {
        let new_len = body.len() as u64 + chunk.len() as u64;
        if new_len > limit {
            return Err(FeedFetchError::TooLarge {
                url: url.to_string(),
                limit,
            });
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Fetch, parse and guard a feed.
///
/// `source` is a feed URL (or a directory-style URL; see
/// [`resolve_feed_url`]); `platform` selects the appended feed file name.
/// The payload and its detached `.sig` are each fetched with `options.timeout`
/// and bounded separately by `max_feed_bytes` / `max_signature_bytes`.
///
/// Verification happens before parsing through `verifier`, if any. Without
/// one the result carries [`VerificationOutcome::Unverified`]; with a
/// rejecting verifier the call fails. A verified key id becomes
/// `feed.key_id`; for an unverified read `feed.key_id` is empty.
///
/// The feed guards run after parsing: channel (when configured), expiry by
/// the supplied clock, and sequence downgrade.
pub async fn fetch_feed(
    source: &str,
    platform: Option<&str>,
    verifier: Option<&dyn FeedVerifier>,
    options: &FetchOptions,
) -> Result<FetchedFeed, FeedFetchError> {
    let location = resolve_feed_url(source, platform)?;
    let client = Client::builder()
        .timeout(options.timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|error| FeedFetchError::Request {
            url: location.clone(),
            message: error.to_string(),
        })?;

    let response = send(&client, &location).await?;
    let status = response.status();
    if !status.is_success() {
        return Err(FeedFetchError::HttpStatus {
            url: location,
            status: status.as_u16(),
        });
    }
    let payload = read_bounded(response, &location, options.max_feed_bytes).await?;

    let signature_url = format!("{location}{SIGNATURE_SUFFIX}");
    let signature_response = send(&client, &signature_url).await?;
    let signature_status = signature_response.status();
    let signature = if signature_status.is_success() {
        Some(
            read_bounded(
                signature_response,
                &signature_url,
                options.max_signature_bytes,
            )
            .await?,
        )
    } else if signature_status == StatusCode::NOT_FOUND || signature_status == StatusCode::GONE {
        None
    } else {
        return Err(FeedFetchError::HttpStatus {
            url: signature_url,
            status: signature_status.as_u16(),
        });
    };
    if signature.is_none() && options.require_signature {
        return Err(FeedFetchError::MissingSignature { url: signature_url });
    }

    let verification = match verifier {
        Some(verifier) => verifier
            .verify(&payload, signature.as_deref(), &location)
            .map_err(FeedFetchError::Verification)?,
        None => VerificationOutcome::Unverified {
            reason: if signature.is_some() {
                "no feed verifier was supplied; the detached .sig was fetched but not checked"
                    .to_string()
            } else {
                "no feed verifier was supplied and no detached .sig was served".to_string()
            },
        },
    };
    let signature_bytes = signature.as_ref().map(Vec::len);
    let payload_bytes = payload.len();
    let key_id = verification.key_id().unwrap_or("").to_string();

    let mut feed = Feed::parse(&payload, &location, &key_id)?;

    if let Some(channel) = options.expected_channel.as_deref() {
        feed.check_channel(channel)?;
    }
    let now = options.now.unwrap_or_else(Utc::now);
    if feed.expires_at.is_some() && feed.is_expired_at(now) {
        let expires_at = feed.expires_at.as_deref().unwrap_or("");
        return Err(FeedError::invalid(format!(
            "the update feed expired on {expires_at} by this PC's clock ({}). If that is not today's date, your PC clock is wrong. Set the date and time right (Windows: Settings, Time & language, Date & time, Set time automatically) and try again. Otherwise the update source needs to publish a new feed; nothing was downloaded.",
            now.format("%Y-%m-%d")
        ))
        .into());
    }
    feed.check_sequence(options.last_sequence)?;
    feed.signature = signature.unwrap_or_default();

    Ok(FetchedFeed {
        feed,
        verification,
        payload_bytes,
        signature_bytes,
    })
}

// --------------------------------------------------------------------------- update decisions

/// Installed engine identity used for the update comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledEngine {
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub variant: String,
}

/// What is installed on this PC and which engine backend it needs.
///
/// `installed_control` is the active Control version when one is recorded,
/// else the running Control version (Upstream's `decide_control` rule).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateContext {
    pub platform: String,
    /// Backend this PC needs: `metal`, `cuda`, `hip`, `sycl` or `cpu`.
    pub backend: String,
    pub installed_engine: Option<InstalledEngine>,
    pub installed_control: Option<String>,
    pub installed_app: Option<String>,
    /// Control version for the engine package `min_runtime` check.
    pub runtime_version: Option<String>,
    /// NVIDIA driver version for the engine package `min_driver.nvidia` check.
    pub nvidia_driver: Option<String>,
}

/// Status words ported from Upstream's update decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpdateStatus {
    NotInFeed,
    NoneForThisPc,
    Install,
    Current,
    Available,
    UnknownInstalled,
}

/// Engine part of an [`UpdatePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineDecision {
    pub installed: Option<InstalledEngine>,
    /// The package the feed offers for this context (newest fitting version).
    pub offered: Option<EnginePackage>,
    pub status: UpdateStatus,
    pub download_bytes: u64,
    /// Set when the feed only offers an older version than the installed one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Why other feed packages were not eligible (platform, backend, runtime,
    /// driver); empty when every package fit.
    pub reasons: Vec<String>,
}

/// Control part of an [`UpdatePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlDecision {
    pub installed: Option<String>,
    pub offered: Option<ControlPackage>,
    pub status: UpdateStatus,
    pub download_bytes: u64,
}

/// App part of an [`UpdatePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppDecision {
    pub installed: Option<String>,
    pub offered_version: Option<String>,
    pub entry: Option<AppPlatformEntry>,
    pub status: UpdateStatus,
    pub notes: String,
    pub download_bytes: u64,
}

/// Typed answer to "what would an update do?", computed from the feed and
/// the local installed versions without downloading anything else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdatePlan {
    pub feed_sequence: u64,
    pub channel: String,
    pub generated_at: String,
    pub key_id: String,
    pub source: String,
    pub engine: EngineDecision,
    pub control: ControlDecision,
    pub app: AppDecision,
    /// Human-readable engine/Control changes, Upstream `pending_changes` shape.
    pub pending_changes: Vec<String>,
}

impl UpdatePlan {
    pub fn from_feed(feed: &Feed, context: &UpdateContext) -> Result<Self, FeedError> {
        let engine = decide_engine(feed, context)?;
        let control = decide_control(feed, context)?;
        let app = decide_app(feed, context)?;
        let pending_changes = pending_changes(&engine, &control);
        Ok(Self {
            feed_sequence: feed.sequence,
            channel: feed.channel.clone(),
            generated_at: feed.generated_at.clone(),
            key_id: feed.key_id.clone(),
            source: feed.source.clone(),
            engine,
            control,
            app,
            pending_changes,
        })
    }

    /// True when there is an engine or Control change to install/switch to.
    pub fn has_changes(&self) -> bool {
        !self.pending_changes.is_empty()
    }
}

/// Compute an [`UpdatePlan`] from a parsed feed and installed versions.
pub fn plan_update(feed: &Feed, context: &UpdateContext) -> Result<UpdatePlan, FeedError> {
    UpdatePlan::from_feed(feed, context)
}

/// The tolerant version key Upstream uses for runtime/driver versions
/// (`engine_component._version_key`): split on `.`, `-`, `+`; non-numeric
/// parts count as zero. Compared as a Python tuple, i.e. lexicographically.
fn loose_version_key(value: &str) -> Vec<u64> {
    value
        .split(['.', '-', '+'])
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

fn engine_fit_reasons(
    package: &EnginePackage,
    context: &UpdateContext,
) -> Result<Vec<String>, FeedError> {
    let mut reasons = Vec::new();
    if package.platform != context.platform {
        reasons.push(format!(
            "{} is for {}, this PC is {}",
            package.label(),
            package.platform,
            context.platform
        ));
        return Ok(reasons);
    }
    if package.backend != context.backend {
        reasons.push(format!(
            "{} is a {} engine, this PC needs {}",
            package.label(),
            package.backend,
            context.backend
        ));
        return Ok(reasons);
    }
    if let (Some(needed), Some(have)) = (
        package.min_runtime.as_deref(),
        context.runtime_version.as_deref(),
    ) {
        if loose_version_key(have) < loose_version_key(needed) {
            reasons.push(format!(
                "{} needs control {} or newer, this is {}",
                package.label(),
                needed,
                have
            ));
        }
    }
    if package.backend == "cuda" {
        if let (Some(needed), Some(have)) = (
            package.min_driver.get("nvidia").map(String::as_str),
            context.nvidia_driver.as_deref(),
        ) {
            if loose_version_key(have) < loose_version_key(needed) {
                reasons.push(format!(
                    "{} needs NVIDIA driver {} or newer, this PC has {}",
                    package.label(),
                    needed,
                    have
                ));
            }
        }
    }
    Ok(reasons)
}

fn engine_rank_key(package: &EnginePackage) -> Result<([u64; 4], Vec<u64>), FeedError> {
    let version = version_key(&package.version)?;
    let driver = loose_version_key(
        package
            .min_driver
            .get("nvidia")
            .map(String::as_str)
            .unwrap_or("0"),
    );
    Ok((version, driver))
}

fn select_offered_engine<'a>(
    feed: &'a Feed,
    context: &UpdateContext,
) -> Result<(Option<&'a EnginePackage>, Vec<String>), FeedError> {
    let mut fitting: Vec<&EnginePackage> = Vec::new();
    let mut reasons = Vec::new();
    for package in &feed.engine {
        let why = engine_fit_reasons(package, context)?;
        if why.is_empty() {
            fitting.push(package);
        } else {
            reasons.extend(why);
        }
    }
    if fitting.is_empty() {
        return Ok((None, reasons));
    }

    // Newest version first; for equal versions the build needing the newer
    // NVIDIA driver (Upstream's CUDA tie-break after the arch checks).
    let mut best = fitting[0];
    let mut best_key = engine_rank_key(best)?;
    for package in fitting.iter().skip(1) {
        let key = engine_rank_key(package)?;
        if key > best_key {
            best = package;
            best_key = key;
        }
    }

    // An update never switches the installed CUDA/HIP build family when the
    // feed has that same version of the installed variant.
    if let Some(installed) = &context.installed_engine {
        if (best.backend == "cuda" || best.backend == "hip")
            && installed.backend == best.backend
            && !installed.variant.is_empty()
            && installed.variant != best.variant
            && version_key(&installed.version)? == version_key(&best.version)?
        {
            if let Some(same) = fitting.iter().find(|package| {
                package.backend == installed.backend
                    && package.variant == installed.variant
                    && version_key(&package.version)
                        .map(|key| key == version_key(&best.version).unwrap_or_default())
                        .unwrap_or(false)
            }) {
                best = same;
            }
        }
    }

    Ok((Some(best), reasons))
}

/// Port of `updater.decide_engine` for the feed-only part.
fn decide_engine(feed: &Feed, context: &UpdateContext) -> Result<EngineDecision, FeedError> {
    let installed = context.installed_engine.clone();
    let (offered, reasons) = select_offered_engine(feed, context)?;
    let mut decision = EngineDecision {
        installed: installed.clone(),
        offered: offered.cloned(),
        status: UpdateStatus::NoneForThisPc,
        download_bytes: 0,
        note: None,
        reasons,
    };
    let Some(offered) = offered else {
        if feed.engine.is_empty() {
            decision.status = UpdateStatus::NotInFeed;
        }
        return Ok(decision);
    };
    decision.download_bytes = offered.size;
    let Some(installed) = installed else {
        decision.status = UpdateStatus::Install;
        return Ok(decision);
    };
    let have = version_key(&installed.version)?;
    let want = version_key(&offered.version)?;
    if want < have {
        decision.status = UpdateStatus::Current;
        decision.note = Some(format!(
            "the feed offers {}, older than the installed {}; an update never downgrades",
            offered.version, installed.version
        ));
    } else if want == have {
        decision.status = UpdateStatus::Current;
    } else {
        decision.status = UpdateStatus::Available;
    }
    Ok(decision)
}

/// Port of `updater.decide_control`: the first control package for this
/// platform; missing installed version means available.
fn decide_control(feed: &Feed, context: &UpdateContext) -> Result<ControlDecision, FeedError> {
    let installed = context
        .installed_control
        .clone()
        .filter(|version| !version.is_empty());
    let mut decision = ControlDecision {
        installed,
        offered: None,
        status: UpdateStatus::NotInFeed,
        download_bytes: 0,
    };
    let Some(package) = feed
        .control
        .iter()
        .find(|package| package.platform == context.platform)
    else {
        return Ok(decision);
    };
    decision.offered = Some(package.clone());
    decision.download_bytes = package.size;
    match &decision.installed {
        None => decision.status = UpdateStatus::Available,
        Some(have) => {
            let offered = version_key(&package.version)?;
            let installed = version_key(have)?;
            decision.status = if offered > installed {
                UpdateStatus::Available
            } else {
                UpdateStatus::Current
            };
        }
    }
    Ok(decision)
}

/// Port of `updater.decide_app`: prerelease-aware app versions and the
/// platform entry from the feed.
fn decide_app(feed: &Feed, context: &UpdateContext) -> Result<AppDecision, FeedError> {
    let installed = context
        .installed_app
        .clone()
        .filter(|version| !version.is_empty());
    let mut decision = AppDecision {
        installed,
        offered_version: None,
        entry: None,
        status: UpdateStatus::NotInFeed,
        notes: String::new(),
        download_bytes: 0,
    };
    let Some(app) = &feed.app else {
        return Ok(decision);
    };
    let Some(entry) = app.for_platform(&context.platform) else {
        decision.status = UpdateStatus::NoneForThisPc;
        return Ok(decision);
    };
    decision.offered_version = Some(app.version.clone());
    decision.entry = Some(entry.clone());
    decision.notes = app.notes.clone();
    decision.download_bytes = entry.size.max(0) as u64;
    match &decision.installed {
        None => decision.status = UpdateStatus::UnknownInstalled,
        Some(have) => {
            decision.status = if app_version_key(&app.version)? > app_version_key(have)? {
                UpdateStatus::Available
            } else {
                UpdateStatus::Current
            };
        }
    }
    Ok(decision)
}

fn pending_changes(engine: &EngineDecision, control: &ControlDecision) -> Vec<String> {
    let mut out = Vec::new();
    if matches!(
        engine.status,
        UpdateStatus::Install | UpdateStatus::Available
    ) {
        if let Some(offered) = &engine.offered {
            match engine
                .installed
                .as_ref()
                .map(|installed| installed.version.as_str())
                .filter(|version| !version.is_empty())
            {
                Some(have) => out.push(format!("engine {have} -> {}", offered.version)),
                None => out.push(format!("engine {}", offered.version)),
            }
        }
    }
    if control.status == UpdateStatus::Available {
        if let Some(offered) = &control.offered {
            match control
                .installed
                .as_deref()
                .filter(|version| !version.is_empty())
            {
                Some(have) => out.push(format!("Control {have} -> {}", offered.version)),
                None => out.push(format!("Control {}", offered.version)),
            }
        }
    }
    out
}

// --------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    // ---- localhost mock HTTP server

    #[derive(Clone)]
    struct MockRoute {
        path: String,
        status: u16,
        body: Vec<u8>,
        content_length: bool,
    }

    impl MockRoute {
        fn ok(path: &str, body: impl Into<Vec<u8>>) -> Self {
            Self {
                path: path.to_string(),
                status: 200,
                body: body.into(),
                content_length: true,
            }
        }

        fn status(path: &str, status: u16) -> Self {
            Self {
                path: path.to_string(),
                status,
                body: b"error body".to_vec(),
                content_length: true,
            }
        }
    }

    async fn start_mock(routes: Vec<MockRoute>) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            for route in routes {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let mut request = Vec::new();
                let mut buffer = [0u8; 1024];
                loop {
                    match socket.read(&mut buffer).await {
                        Ok(0) | Err(_) => break,
                        Ok(read) => {
                            request.extend_from_slice(&buffer[..read]);
                            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                                break;
                            }
                        }
                    }
                }
                let text = String::from_utf8_lossy(&request);
                let path = text.split_whitespace().nth(1).unwrap_or("");
                let (status, body, has_length) = if path == route.path {
                    (route.status, route.body, route.content_length)
                } else {
                    (404, b"not found".to_vec(), true)
                };
                let reason = match status {
                    200 => "OK",
                    404 => "Not Found",
                    410 => "Gone",
                    500 => "Internal Server Error",
                    _ => "Error",
                };
                let mut head =
                    format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n");
                if has_length {
                    head.push_str(&format!("Content-Length: {}\r\n", body.len()));
                }
                head.push_str("Connection: close\r\n\r\n");
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(&body).await;
                let _ = socket.shutdown().await;
            }
        });
        (format!("http://{address}"), task)
    }

    async fn start_slow_server() -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut buffer = [0u8; 1024];
            let _ = socket.read(&mut buffer).await;
            tokio::time::sleep(Duration::from_secs(5)).await;
            let body = b"{}";
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(body).await;
        });
        (format!("http://{address}"), task)
    }

    // ---- feed fixtures

    fn engine_json(version: &str, variant: &str) -> Value {
        json!({
            "version": version,
            "platform": "linux-x86_64",
            "backend": "cuda",
            "variant": variant,
            "archs": ["sm_86"],
            "min_driver": {"nvidia": "570.0"},
            "min_runtime": "0.1.40",
            "build_id": format!("build-{version}"),
            "format": "tar.gz",
            "url": format!("engine-{version}-{variant}.tar.gz"),
            "size": 10,
            "sha256": SHA_A,
            "manifest_sha256": SHA_B,
            "installed_bytes": 20,
            "notes": ""
        })
    }

    fn control_json() -> Value {
        json!({
            "platform": "linux-x86_64",
            "format": "tar.gz",
            "url": "control.tar.gz",
            "size": 11,
            "sha256": SHA_A,
            "installed_bytes": 20,
            "entry": crate::legacy_compat::CONTROL_ENTRY
        })
    }

    fn app_json(version: &str) -> Value {
        json!({
            "version": version,
            "notes": "app notes",
            "pub_date": "2026-11-01T00:00:00Z",
            "platforms": {
                "linux-x86_64": {
                    "url": "app.tar.gz",
                    "signature": "app-signature",
                    "sha256": SHA_A,
                    "size": 42
                },
                "darwin-aarch64": {
                    "url": "app.dmg",
                    "signature": "app-signature-2",
                    "sha256": SHA_B,
                    "size": 43
                }
            }
        })
    }

    fn feed_doc(engines: Vec<Value>, control: Option<&str>, app: Option<Value>) -> Value {
        let mut doc = json!({
            "schema_version": 1,
            "channel": "stable",
            "sequence": 7,
            "generated_at": "2026-11-06T00:00:00Z",
            "expires_at": null,
            "engine": {"packages": engines}
        });
        if let Some(version) = control {
            doc["control"] = json!({
                "version": version,
                "packages": [control_json()]
            });
        }
        if let Some(app) = app {
            doc["app"] = app;
        }
        doc
    }

    fn sig_bytes() -> Vec<u8> {
        br#"{"alg":"ed25519","key_id":"test-key","value":"AAAA"}"#.to_vec()
    }

    async fn fetch_fixture(
        payload: Vec<u8>,
        options: &FetchOptions,
    ) -> Result<FetchedFeed, FeedFetchError> {
        let (base, task) = start_mock(vec![
            MockRoute::ok("/feed.json", payload),
            MockRoute::ok("/feed.json.sig", sig_bytes()),
        ])
        .await;
        let result = fetch_feed(&format!("{base}/feed.json"), None, None, options).await;
        task.abort();
        result
    }

    fn parsed_feed(doc: &Value) -> Feed {
        Feed::parse(
            doc.to_string().as_bytes(),
            concat!("http://127.0.0.1/str", "ata-feed.json"),
            "test-key",
        )
        .unwrap()
    }

    fn context() -> UpdateContext {
        UpdateContext {
            platform: "linux-x86_64".to_string(),
            backend: "cuda".to_string(),
            installed_engine: Some(InstalledEngine {
                version: "0.2.11".to_string(),
                platform: "linux-x86_64".to_string(),
                backend: "cuda".to_string(),
                variant: "cuda12".to_string(),
            }),
            installed_control: Some("0.2.8".to_string()),
            installed_app: Some("0.2.9-beta".to_string()),
            runtime_version: Some("0.2.8".to_string()),
            nvidia_driver: Some("570.0".to_string()),
        }
    }

    // ---- fetch tests

    #[tokio::test]
    async fn fetch_reads_feed_and_signature_from_loopback_and_reports_unverified() {
        let doc = feed_doc(
            vec![engine_json("0.2.12", "cuda13")],
            Some("0.2.9"),
            Some(app_json("0.2.9")),
        );
        let payload = serde_json::to_vec(&doc).unwrap();
        let sig = sig_bytes();
        let (base, task) = start_mock(vec![
            MockRoute::ok(concat!("/str", "ata-feed.json"), payload.clone()),
            MockRoute::ok(concat!("/str", "ata-feed.json.sig"), sig.clone()),
        ])
        .await;
        let options = FetchOptions {
            expected_channel: Some("stable".to_string()),
            last_sequence: Some(7),
            now: Some("2026-12-01T00:00:00Z".parse().unwrap()),
            ..FetchOptions::default()
        };

        let fetched = fetch_feed(&base, Some("linux-x86_64"), None, &options)
            .await
            .unwrap();
        task.abort();

        assert_eq!(fetched.feed.sequence, 7);
        assert_eq!(fetched.feed.channel, "stable");
        assert_eq!(fetched.feed.control[0].version, "0.2.9");
        assert_eq!(fetched.feed.engine.len(), 1);
        assert_eq!(fetched.feed.engine[0].version, "0.2.12");
        assert_eq!(fetched.feed.app.as_ref().unwrap().version, "0.2.9");
        assert_eq!(
            fetched.feed.source,
            format!(concat!("{base}/str", "ata-feed.json"), base = base)
        );
        assert_eq!(fetched.feed.raw, payload);
        assert_eq!(fetched.feed.signature, sig);
        assert_eq!(fetched.feed.key_id, "");
        assert_eq!(fetched.payload_bytes, payload.len());
        assert_eq!(fetched.signature_bytes, Some(sig.len()));
        assert_eq!(
            fetched.verification,
            VerificationOutcome::Unverified {
                reason:
                    "no feed verifier was supplied; the detached .sig was fetched but not checked"
                        .to_string()
            }
        );
        assert!(!fetched.verification.is_verified());
    }

    struct KeyVerifier {
        reject: bool,
    }

    impl FeedVerifier for KeyVerifier {
        fn verify(
            &self,
            payload: &[u8],
            signature: Option<&[u8]>,
            source: &str,
        ) -> Result<VerificationOutcome, VerifyError> {
            assert!(!payload.is_empty());
            assert_eq!(signature, Some(sig_bytes().as_slice()));
            assert!(source.ends_with(concat!("/str", "ata-feed.json")));
            if self.reject {
                Err(VerifyError("the signature does not match".to_string()))
            } else {
                Ok(VerificationOutcome::Verified {
                    method: VerificationMethod::Ed25519,
                    key_id: "test-key".to_string(),
                })
            }
        }
    }

    #[tokio::test]
    async fn feed_verifier_decides_verified_or_untrusted() {
        let doc = feed_doc(vec![], Some("0.2.9"), None);
        let payload = serde_json::to_vec(&doc).unwrap();

        let (base, task) = start_mock(vec![
            MockRoute::ok(concat!("/str", "ata-feed.json"), payload.clone()),
            MockRoute::ok(concat!("/str", "ata-feed.json.sig"), sig_bytes()),
        ])
        .await;
        let fetched = fetch_feed(
            &base,
            Some("linux-x86_64"),
            Some(&KeyVerifier { reject: false }),
            &FetchOptions::default(),
        )
        .await
        .unwrap();
        task.abort();
        assert_eq!(
            fetched.verification,
            VerificationOutcome::Verified {
                method: VerificationMethod::Ed25519,
                key_id: "test-key".to_string()
            }
        );
        assert_eq!(fetched.feed.key_id, "test-key");

        let (base, task) = start_mock(vec![
            MockRoute::ok(concat!("/str", "ata-feed.json"), payload),
            MockRoute::ok(concat!("/str", "ata-feed.json.sig"), sig_bytes()),
        ])
        .await;
        let error = fetch_feed(
            &base,
            Some("linux-x86_64"),
            Some(&KeyVerifier { reject: true }),
            &FetchOptions::default(),
        )
        .await
        .unwrap_err();
        task.abort();
        assert_eq!(
            error,
            FeedFetchError::Verification(VerifyError("the signature does not match".to_string()))
        );
        assert_eq!(
            error.to_string(),
            "the update feed is not trusted: the signature does not match"
        );
        assert_eq!(error.exit_code(), 5);
    }

    #[tokio::test]
    async fn pinned_sha256_verifier_checks_payload_bytes() {
        let doc = feed_doc(vec![], Some("0.2.9"), None);
        let payload = serde_json::to_vec(&doc).unwrap();
        let good = PinnedSha256Verifier::new(sha256_hex(&payload).to_uppercase());
        let (base, task) = start_mock(vec![
            MockRoute::ok("/f.json", payload.clone()),
            MockRoute::status("/f.json.sig", 404),
        ])
        .await;
        let options = FetchOptions {
            require_signature: false,
            ..FetchOptions::default()
        };
        let fetched = fetch_feed(&format!("{base}/f.json"), None, Some(&good), &options)
            .await
            .unwrap();
        task.abort();
        assert_eq!(
            fetched.verification,
            VerificationOutcome::Verified {
                method: VerificationMethod::Sha256Pin,
                key_id: String::new()
            }
        );
        assert_eq!(fetched.signature_bytes, None);
        assert_eq!(fetched.feed.control[0].version, "0.2.9");

        let bad = PinnedSha256Verifier::new("0".repeat(64));
        let (base, task) = start_mock(vec![
            MockRoute::ok("/f.json", payload),
            MockRoute::status("/f.json.sig", 404),
        ])
        .await;
        let error = fetch_feed(&format!("{base}/f.json"), None, Some(&bad), &options)
            .await
            .unwrap_err();
        task.abort();
        match error {
            FeedFetchError::Verification(message) => {
                assert!(message.0.contains("expected 0000"), "{message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[tokio::test]
    async fn missing_feed_signature_and_http_failures_are_typed() {
        let (base, task) = start_mock(vec![MockRoute::status("/missing.json", 404)]).await;
        let error = fetch_feed(
            &format!("{base}/missing.json"),
            None,
            None,
            &FetchOptions::default(),
        )
        .await
        .unwrap_err();
        task.abort();
        assert!(matches!(
            error,
            FeedFetchError::HttpStatus { status: 404, .. }
        ));
        assert_eq!(error.exit_code(), 6);

        let doc = feed_doc(vec![], None, None);
        let payload = serde_json::to_vec(&doc).unwrap();
        let (base, task) = start_mock(vec![
            MockRoute::ok("/feed.json", payload.clone()),
            MockRoute::status("/feed.json.sig", 404),
        ])
        .await;
        let error = fetch_feed(
            &format!("{base}/feed.json"),
            None,
            None,
            &FetchOptions::default(),
        )
        .await
        .unwrap_err();
        task.abort();
        assert!(matches!(error, FeedFetchError::MissingSignature { .. }));
        assert!(error.to_string().contains("/feed.json.sig"));

        // With signatures optional the same feed parses and says unverified.
        let (base, task) = start_mock(vec![
            MockRoute::ok("/feed.json", payload),
            MockRoute::status("/feed.json.sig", 404),
        ])
        .await;
        let options = FetchOptions {
            require_signature: false,
            ..FetchOptions::default()
        };
        let fetched = fetch_feed(&format!("{base}/feed.json"), None, None, &options)
            .await
            .unwrap();
        task.abort();
        assert_eq!(
            fetched.verification,
            VerificationOutcome::Unverified {
                reason: "no feed verifier was supplied and no detached .sig was served".to_string()
            }
        );

        // A broken signature endpoint (not 404/410) is an HTTP error.
        let doc = feed_doc(vec![], None, None);
        let (base, task) = start_mock(vec![
            MockRoute::ok("/feed.json", serde_json::to_vec(&doc).unwrap()),
            MockRoute::status("/feed.json.sig", 500),
        ])
        .await;
        let error = fetch_feed(
            &format!("{base}/feed.json"),
            None,
            None,
            &FetchOptions::default(),
        )
        .await
        .unwrap_err();
        task.abort();
        assert!(matches!(
            error,
            FeedFetchError::HttpStatus { status: 500, .. }
        ));
    }

    #[tokio::test]
    async fn oversized_feed_bodies_are_refused_by_length_and_by_stream() {
        let body = vec![b'a'; 64];
        let options = FetchOptions {
            max_feed_bytes: 32,
            ..FetchOptions::default()
        };

        // Declared Content-Length is checked before reading the body.
        let (base, task) = start_mock(vec![MockRoute::ok("/feed.json", body.clone())]).await;
        let error = fetch_feed(&format!("{base}/feed.json"), None, None, &options)
            .await
            .unwrap_err();
        task.abort();
        match error {
            FeedFetchError::TooLarge { limit, .. } => assert_eq!(limit, 32),
            other => panic!("unexpected error: {other:?}"),
        }

        // No Content-Length: the streamed bytes are counted and refused.
        let (base, task) = start_mock(vec![MockRoute {
            path: "/feed.json".to_string(),
            status: 200,
            body,
            content_length: false,
        }])
        .await;
        let error = fetch_feed(&format!("{base}/feed.json"), None, None, &options)
            .await
            .unwrap_err();
        task.abort();
        match error {
            FeedFetchError::TooLarge { limit, .. } => assert_eq!(limit, 32),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[tokio::test]
    async fn malformed_feed_guard_and_signature_errors_are_typed() {
        let options = FetchOptions::default();

        let error = fetch_fixture(b"not json".to_vec(), &options)
            .await
            .unwrap_err();
        match error {
            FeedFetchError::Feed(FeedError::Invalid(message)) => {
                assert_eq!(message, "the update feed is not valid JSON")
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let doc = feed_doc(vec![], None, None);
        let options = FetchOptions {
            expected_channel: Some("beta".to_string()),
            ..FetchOptions::default()
        };
        let error = fetch_fixture(serde_json::to_vec(&doc).unwrap(), &options)
            .await
            .unwrap_err();
        match error {
            FeedFetchError::Feed(FeedError::Invalid(message)) => {
                assert!(message.contains("channel"), "{message}")
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let mut expired = feed_doc(vec![], None, None);
        expired["expires_at"] = json!("2026-01-01T00:00:00Z");
        let options = FetchOptions {
            now: Some("2026-12-01T00:00:00Z".parse().unwrap()),
            ..FetchOptions::default()
        };
        let error = fetch_fixture(serde_json::to_vec(&expired).unwrap(), &options)
            .await
            .unwrap_err();
        match error {
            FeedFetchError::Feed(FeedError::Invalid(message)) => {
                assert!(
                    message.starts_with(
                        "the update feed expired on 2026-01-01T00:00:00Z by this PC's clock (2026-12-01)."
                    ),
                    "{message}"
                )
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let doc = feed_doc(vec![], None, None);
        let options = FetchOptions {
            last_sequence: Some(8),
            ..FetchOptions::default()
        };
        let error = fetch_fixture(serde_json::to_vec(&doc).unwrap(), &options)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("older than"));
        assert_eq!(error.exit_code(), 5);
        match error {
            FeedFetchError::Feed(FeedError::Downgrade {
                sequence, accepted, ..
            }) => {
                assert_eq!(sequence, 7);
                assert_eq!(accepted, 8);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[tokio::test]
    async fn request_timeout_is_reported_as_a_request_error() {
        let (base, task) = start_slow_server().await;
        let options = FetchOptions {
            timeout: Duration::from_millis(100),
            ..FetchOptions::default()
        };
        let url = format!("{base}/feed.json");
        let error = fetch_feed(&url, None, None, &options).await.unwrap_err();
        task.abort();
        match error {
            FeedFetchError::Request {
                url: failed,
                message,
            } => {
                assert_eq!(failed, url);
                assert!(!message.is_empty());
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn feed_url_resolution_matches_bitinf_and_loopback_http_rule() {
        assert_eq!(
            resolve_feed_url("http://127.0.0.1:8080", Some("linux-x86_64")).unwrap(),
            concat!("http://127.0.0.1:8080/str", "ata-feed.json")
        );
        assert_eq!(
            resolve_feed_url("http://127.0.0.1:8080/", Some("linux-aarch64")).unwrap(),
            concat!("http://127.0.0.1:8080/str", "ata-feed-linux-aarch64.json")
        );
        assert_eq!(
            resolve_feed_url("http://[::1]:8080", None).unwrap(),
            concat!("http://[::1]:8080/str", "ata-feed.json")
        );
        assert_eq!(
            resolve_feed_url("http://localhost:8080", None).unwrap(),
            concat!("http://localhost:8080/str", "ata-feed.json")
        );
        assert_eq!(
            resolve_feed_url("https://example.com/custom.json", Some("linux-aarch64")).unwrap(),
            "https://example.com/custom.json"
        );
        assert_eq!(
            resolve_feed_url("https://example.com/releases", None).unwrap(),
            concat!("https://example.com/releases/str", "ata-feed.json")
        );
        assert!(matches!(
            resolve_feed_url("http://example.com/feed.json", None),
            Err(FeedFetchError::InvalidUrl(_))
        ));
        assert!(matches!(
            resolve_feed_url("file:///tmp/feed.json", None),
            Err(FeedFetchError::InvalidUrl(_))
        ));
        assert!(matches!(
            resolve_feed_url("", None),
            Err(FeedFetchError::InvalidUrl(_))
        ));
        assert_eq!(
            feed_name(Some("linux-aarch64")),
            crate::legacy_compat::AARCH64_FEED_FILE
        );
        assert_eq!(
            feed_name(Some("macos-arm64")),
            crate::legacy_compat::FEED_FILE
        );
        assert_eq!(feed_name(None), crate::legacy_compat::FEED_FILE);
    }

    // ---- update decision tests

    #[test]
    fn update_plan_marks_newer_engine_control_and_app_available() {
        let mut driver_gated = engine_json("0.2.13", "cuda13");
        driver_gated["min_driver"] = json!({"nvidia": "580.0"});
        let mut runtime_gated = engine_json("0.2.14", "cuda13");
        runtime_gated["min_runtime"] = json!("0.3.0");
        let mut foreign = engine_json("0.2.15", "cuda13");
        foreign["platform"] = json!("windows-x86_64");

        let doc = feed_doc(
            vec![
                engine_json("0.2.11", "cuda12"),
                engine_json("0.2.12", "cuda13"),
                driver_gated,
                runtime_gated,
                foreign,
            ],
            Some("0.2.9"),
            Some(app_json("0.2.9")),
        );
        let feed = parsed_feed(&doc);
        let plan = plan_update(&feed, &context()).unwrap();

        assert_eq!(plan.feed_sequence, 7);
        assert_eq!(plan.channel, "stable");
        assert_eq!(plan.generated_at, "2026-11-06T00:00:00Z");
        assert_eq!(plan.key_id, "test-key");
        assert_eq!(
            plan.source,
            concat!("http://127.0.0.1/str", "ata-feed.json")
        );

        assert_eq!(plan.engine.status, UpdateStatus::Available);
        assert_eq!(plan.engine.offered.as_ref().unwrap().version, "0.2.12");
        assert_eq!(plan.engine.offered.as_ref().unwrap().variant, "cuda13");
        assert_eq!(plan.engine.installed.as_ref().unwrap().version, "0.2.11");
        assert_eq!(plan.engine.download_bytes, 10);
        assert!(plan
            .engine
            .reasons
            .iter()
            .any(|reason| reason.contains("0.2.13") && reason.contains("NVIDIA driver 580.0")));
        assert!(plan
            .engine
            .reasons
            .iter()
            .any(|reason| reason.contains("0.2.14") && reason.contains("control 0.3.0")));
        assert!(plan
            .engine
            .reasons
            .iter()
            .any(|reason| reason.contains("0.2.15") && reason.contains("is for windows-x86_64")));

        assert_eq!(plan.control.status, UpdateStatus::Available);
        assert_eq!(plan.control.installed.as_deref(), Some("0.2.8"));
        assert_eq!(plan.control.offered.as_ref().unwrap().version, "0.2.9");
        assert_eq!(plan.control.download_bytes, 11);

        // 0.2.9 > 0.2.9-beta: prerelease sorts below the release.
        assert_eq!(plan.app.status, UpdateStatus::Available);
        assert_eq!(plan.app.installed.as_deref(), Some("0.2.9-beta"));
        assert_eq!(plan.app.offered_version.as_deref(), Some("0.2.9"));
        assert_eq!(plan.app.notes, "app notes");
        assert_eq!(plan.app.download_bytes, 42);
        assert_eq!(plan.app.entry.as_ref().unwrap().url, "app.tar.gz");

        assert_eq!(
            plan.pending_changes,
            vec![
                "engine 0.2.11 -> 0.2.12".to_string(),
                "Control 0.2.8 -> 0.2.9".to_string()
            ]
        );
        assert!(plan.has_changes());

        // The plan is a typed serializable value.
        let value = serde_json::to_value(&plan).unwrap();
        assert_eq!(value["engine"]["status"], "available");
        assert_eq!(value["control"]["status"], "available");
        assert_eq!(value["app"]["status"], "available");
        assert_eq!(value["pending_changes"][0], "engine 0.2.11 -> 0.2.12");
        let round_trip: UpdatePlan = serde_json::from_value(value).unwrap();
        assert_eq!(round_trip, plan);
    }

    #[test]
    fn update_plan_keeps_current_files_and_never_downgrades() {
        let doc = feed_doc(
            vec![engine_json("0.2.10", "cuda12")],
            Some("0.2.8"),
            Some(app_json("0.2.8")),
        );
        let feed = parsed_feed(&doc);
        let plan = plan_update(&feed, &context()).unwrap();

        assert_eq!(plan.engine.status, UpdateStatus::Current);
        assert_eq!(plan.engine.offered.as_ref().unwrap().version, "0.2.10");
        assert_eq!(plan.engine.download_bytes, 10);
        assert_eq!(
            plan.engine.note.as_deref(),
            Some("the feed offers 0.2.10, older than the installed 0.2.11; an update never downgrades")
        );
        assert_eq!(plan.control.status, UpdateStatus::Current);
        assert_eq!(plan.app.status, UpdateStatus::Current);
        assert!(plan.pending_changes.is_empty());
        assert!(!plan.has_changes());

        let mut equal = context();
        equal.installed_engine.as_mut().unwrap().version = "0.2.10".to_string();
        equal.installed_app = Some("0.2.8".to_string());
        let equal_plan = plan_update(&feed, &equal).unwrap();
        assert_eq!(equal_plan.engine.status, UpdateStatus::Current);
        assert!(equal_plan.engine.note.is_none());
        assert_eq!(equal_plan.app.status, UpdateStatus::Current);
        assert!(equal_plan.pending_changes.is_empty());
    }

    #[test]
    fn update_plan_reports_install_and_unknown_installed() {
        let doc = feed_doc(
            vec![engine_json("0.2.10", "cuda13")],
            Some("0.2.8"),
            Some(app_json("0.2.8")),
        );
        let feed = parsed_feed(&doc);
        let mut fresh = context();
        fresh.installed_engine = None;
        fresh.installed_control = None;
        fresh.installed_app = None;
        fresh.runtime_version = None;
        fresh.nvidia_driver = None;
        let plan = plan_update(&feed, &fresh).unwrap();

        assert_eq!(plan.engine.status, UpdateStatus::Install);
        assert_eq!(plan.engine.offered.as_ref().unwrap().version, "0.2.10");
        assert_eq!(plan.engine.download_bytes, 10);
        assert_eq!(plan.control.status, UpdateStatus::Available);
        assert_eq!(plan.control.offered.as_ref().unwrap().version, "0.2.8");
        assert_eq!(plan.app.status, UpdateStatus::UnknownInstalled);
        assert_eq!(plan.app.offered_version.as_deref(), Some("0.2.8"));
        assert_eq!(
            plan.pending_changes,
            vec!["engine 0.2.10".to_string(), "Control 0.2.8".to_string()]
        );
    }

    #[test]
    fn update_plan_reports_not_in_feed_and_none_for_this_pc() {
        let empty = parsed_feed(&feed_doc(vec![], None, None));
        let plan = plan_update(&empty, &context()).unwrap();
        assert_eq!(plan.engine.status, UpdateStatus::NotInFeed);
        assert_eq!(plan.control.status, UpdateStatus::NotInFeed);
        assert_eq!(plan.app.status, UpdateStatus::NotInFeed);
        assert!(plan.engine.offered.is_none());
        assert!(plan.control.offered.is_none());
        assert!(plan.app.offered_version.is_none());
        assert!(plan.pending_changes.is_empty());

        // A hip package for this platform cannot go to a cuda PC.
        let mut hip = engine_json("0.2.12", "gfx1201");
        hip["backend"] = json!("hip");
        let control = {
            let mut value = control_json();
            value["platform"] = json!("windows-x86_64");
            value
        };
        let mut app = app_json("0.2.9");
        app["platforms"] = json!({
            "windows-x86_64": {
                "url": "app.exe",
                "signature": "sig",
                "sha256": SHA_A,
                "size": 42
            }
        });
        let mut doc = feed_doc(vec![hip], Some("0.2.9"), Some(app));
        doc["control"]["packages"] = json!([control]);
        let feed = parsed_feed(&doc);
        let mut wrong_backend = context();
        wrong_backend.installed_engine = None;
        let plan = plan_update(&feed, &wrong_backend).unwrap();

        assert_eq!(plan.engine.status, UpdateStatus::NoneForThisPc);
        assert!(plan.engine.offered.is_none());
        assert!(plan
            .engine
            .reasons
            .iter()
            .any(|reason| reason.contains("is a hip engine, this PC needs cuda")));
        assert_eq!(plan.control.status, UpdateStatus::NotInFeed);
        assert!(plan.control.offered.is_none());
        assert_eq!(plan.app.status, UpdateStatus::NoneForThisPc);
        assert!(plan.app.offered_version.is_none());
        assert!(plan.app.entry.is_none());
        assert!(plan.pending_changes.is_empty());
    }

    #[test]
    fn engine_selection_keeps_the_installed_variant_among_equal_versions() {
        let doc = feed_doc(
            vec![
                engine_json("0.2.12", "cuda12"),
                engine_json("0.2.12", "cuda13"),
            ],
            None,
            None,
        );
        let feed = parsed_feed(&doc);
        let plan = plan_update(&feed, &context()).unwrap();
        // Installed 0.2.11 variant cuda12; feed has 0.2.12 in both variants.
        // The newer version wins over the installed variant.
        assert_eq!(plan.engine.offered.as_ref().unwrap().version, "0.2.12");
        assert_eq!(plan.engine.status, UpdateStatus::Available);

        let mut same = context();
        same.installed_engine.as_mut().unwrap().version = "0.2.12".to_string();
        let plan = plan_update(&feed, &same).unwrap();
        assert_eq!(plan.engine.status, UpdateStatus::Current);
        assert_eq!(
            plan.engine.offered.as_ref().unwrap().variant,
            "cuda12",
            "the installed variant is kept among equal versions"
        );
    }

    #[test]
    fn loose_versions_compare_like_python_tuples() {
        assert!(loose_version_key("0.2.8") < loose_version_key("0.2.10"));
        assert_eq!(loose_version_key("570.0-extra"), vec![570, 0, 0]);
        assert_eq!(loose_version_key("0"), vec![0]);
        assert!(loose_version_key("0.1.40") < loose_version_key("0.1.40.1"));
    }
}
