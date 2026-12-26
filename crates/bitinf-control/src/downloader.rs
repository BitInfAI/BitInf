//! Resumable single-file HTTP downloads.
//!
//! This is the network-transfer slice of Upstream's downloader (`setup.py`'s resumable
//! `.part` file, `download_files.py`'s checksum gate, `download_service.py`'s cancellation
//! and progress, and `atomic.py`'s final rename). It deliberately stops at one file: the
//! queue, worker and source selection stay outside this module.
//!
//! Bytes always arrive in `<destination>.part`. A stopped or failed transfer keeps that
//! file (the next run sends `Range: bytes=<len>-`), while a completed transfer is checked
//! against the pinned size/SHA-256 and then renamed over the destination with
//! [`crate::download::atomic_replace`]. A checksum or size failure removes the bad
//! `.part` and leaves any previous destination untouched.

use crate::download::{atomic_replace, safe_destination, verify_file_hashes, DownloadError};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use reqwest::{Client, Response, StatusCode};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Default retries after the first failed request for a file.
pub const DEFAULT_MAX_RETRIES: usize = 3;
/// Default wait before the first retry; later waits double up to [`DEFAULT_MAX_RETRY_BACKOFF`].
pub const DEFAULT_RETRY_BACKOFF: Duration = Duration::from_millis(250);
/// Default ceiling for a retry wait.
pub const DEFAULT_MAX_RETRY_BACKOFF: Duration = Duration::from_secs(5);
/// Default bound for establishing a connection.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// Default bound for response headers, and for each body-chunk wait.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// How many times and how patiently a transfer retries temporary failures.
#[derive(Debug, Clone)]
pub struct DownloadConfig {
    /// Retries after the first failed request. `0` makes every request single-shot.
    pub max_retries: usize,
    /// Backoff before the first retry; doubled for each further consecutive failure.
    pub retry_backoff: Duration,
    /// Upper bound on one retry wait.
    pub max_retry_backoff: Duration,
    /// TCP/TLS connection timeout.
    pub connect_timeout: Duration,
    /// Timeout for response headers and for waiting on each body chunk.
    pub idle_timeout: Duration,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            retry_backoff: DEFAULT_RETRY_BACKOFF,
            max_retry_backoff: DEFAULT_MAX_RETRY_BACKOFF,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
        }
    }
}

/// A resumable download of exactly one URL into one destination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadRequest {
    pub url: String,
    /// The root against which `file.to` (or `file.name`) is validated.
    pub root: PathBuf,
    pub file: crate::download::FileSpec,
}

impl DownloadRequest {
    pub fn new(
        url: impl Into<String>,
        root: impl Into<PathBuf>,
        file: crate::download::FileSpec,
    ) -> Self {
        Self {
            url: url.into(),
            root: root.into(),
            file,
        }
    }
}

/// What a running download reports to its caller. Events are delivered synchronously on
/// the downloading task; keep the callback quick (send them to a channel if needed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadEvent {
    Started {
        url: String,
        destination: PathBuf,
        resume_offset: u64,
        expected_total: Option<u64>,
    },
    /// Emitted after each chunk, and once with the part's initial offset before the first
    /// chunk. `total_bytes` can become known from a response when the manifest had no size.
    Progress {
        downloaded: u64,
        total_bytes: Option<u64>,
    },
    Verifying {
        destination: PathBuf,
        bytes: u64,
    },
    Finished {
        destination: PathBuf,
        bytes: u64,
        resumed_from: u64,
    },
}

/// Result of a completed and atomically finalized download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadOutcome {
    pub destination: PathBuf,
    pub bytes: u64,
    /// Bytes already present in `.part` before the first request.
    pub resumed_from: u64,
    /// HTTP requests made, including failed/retried requests.
    pub attempts: usize,
    /// Whether a pinned SHA-256 (primary or alternate) was checked.
    pub hash_verified: bool,
}

/// Cooperative cancellation flag. Once cancelled, it stays cancelled; create a fresh
/// token to resume the retained `.part` later.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Resolves when [`cancel`](Self::cancel) is called. The short poll interval lets
    /// callers combine this future with a body read without needing an extra async
    /// primitive.
    pub async fn cancelled(&self) {
        while !self.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

/// The on-disk state used to decide where a transfer resumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartState {
    /// Bytes physically present in the `.part` file.
    pub existing_bytes: u64,
    /// Published length, when the manifest pins one.
    pub expected_total: Option<u64>,
    /// Offset to request. Normally `existing_bytes`; a part longer than the pinned total
    /// cannot belong to this file and restarts at zero.
    pub resume_offset: u64,
}

impl PartState {
    #[must_use]
    pub fn new(existing_bytes: u64, expected_total: Option<u64>) -> Self {
        let resume_offset = match expected_total {
            Some(total) if existing_bytes > total => 0,
            _ => existing_bytes,
        };
        Self {
            existing_bytes,
            expected_total,
            resume_offset,
        }
    }

    /// Inspect `<destination>.part`. A missing part is an empty, resumable-from-zero
    /// state; a symlink or non-regular file is rejected.
    pub fn inspect(part_path: &Path, expected_total: Option<u64>) -> Result<Self, DownloaderError> {
        let metadata = match std::fs::symlink_metadata(part_path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::new(0, expected_total));
            }
            Err(error) => return Err(DownloadError::from(error).into()),
        };
        if metadata.file_type().is_symlink() {
            return Err(DownloadError::UnsafePath(format!(
                "partial download is a symbolic link: {}",
                part_path.display()
            ))
            .into());
        }
        if !metadata.is_file() {
            return Err(DownloadError::InvalidSpec(format!(
                "partial download is not a regular file: {}",
                part_path.display()
            ))
            .into());
        }
        Ok(Self::new(metadata.len(), expected_total))
    }
}

/// Build the value for an HTTP `Range` header. The transfer itself omits the header at
/// offset zero; this helper is public so callers can inspect/log the request plan.
#[must_use]
pub fn range_header(offset: u64) -> String {
    format!("bytes={offset}-")
}

/// The path of a download's resumable temporary file: `<file name>.part`, next to the
/// destination (Upstream's `.part` naming).
pub fn part_path(destination: &Path) -> Result<PathBuf, DownloaderError> {
    let Some(name) = destination.file_name() else {
        return Err(DownloadError::InvalidSpec(format!(
            "download destination has no file name: {}",
            destination.display()
        ))
        .into());
    };
    let mut part_name = name.to_os_string();
    part_name.push(".part");
    Ok(destination.with_file_name(part_name))
}

/// A parsed `Content-Range: bytes <start>-<end>/<total|*>` response header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentRange {
    pub start: u64,
    pub end: u64,
    /// `None` for `/*` (the server does not know the complete length).
    pub total: Option<u64>,
}

impl ContentRange {
    /// Number of bytes this response's range declares.
    #[must_use]
    pub fn byte_len(self) -> u64 {
        self.end.saturating_sub(self.start).saturating_add(1)
    }
}

/// Parse a single, inclusive byte `Content-Range`. Multi-range bodies and non-`bytes`
/// units are rejected; an unknown total (`/*`) is accepted.
pub fn parse_content_range(value: &str) -> Result<ContentRange, String> {
    let mut words = value.split_whitespace();
    let unit = words
        .next()
        .ok_or_else(|| "content-range is empty".to_string())?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return Err(format!("unsupported content-range unit: {unit}"));
    }
    let range = words
        .next()
        .ok_or_else(|| "content-range has no byte range".to_string())?;
    if words.next().is_some() {
        return Err(format!("content-range has extra fields: {value}"));
    }
    let (start, end) = range
        .split_once('-')
        .ok_or_else(|| format!("content-range range has no '-': {range}"))?;
    let start = parse_u64_digits(start, "content-range start")?;
    let (end, total) = end
        .split_once('/')
        .ok_or_else(|| format!("content-range range has no '/': {range}"))?;
    let end = parse_u64_digits(end, "content-range end")?;
    if start > end {
        return Err(format!("content-range start {start} is after end {end}"));
    }
    if start == 0 && end == u64::MAX {
        return Err("content-range length does not fit in u64".to_string());
    }
    let total = if total == "*" {
        None
    } else {
        let total = parse_u64_digits(total, "content-range total")?;
        if total <= end {
            return Err(format!(
                "content-range total {total} does not cover end {end}"
            ));
        }
        Some(total)
    };
    Ok(ContentRange { start, end, total })
}

fn parse_u64_digits(value: &str, what: &str) -> Result<u64, String> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!("invalid {what}: {value:?}"));
    }
    value
        .parse::<u64>()
        .map_err(|error| format!("invalid {what}: {value:?} ({error})"))
}

/// Errors from resumable transfers, verification, and finalization.
#[derive(Debug)]
pub enum DownloaderError {
    /// A path, spec, checksum, or file helper error from `download.rs`.
    Download(DownloadError),
    /// The HTTP client could not construct or send a request.
    Http(reqwest::Error),
    /// The server answered with a final, non-retryable HTTP status.
    HttpStatus { status: u16 },
    /// A response header or body did not match what the request promised.
    InvalidResponse(String),
    /// The caller's cancellation token was set. `.part` is retained for a later resume.
    Cancelled,
    /// All retries for the current failure were used. `.part` is retained.
    RetriesExhausted { attempts: usize, last_error: String },
    /// A blocking checksum task could not be joined.
    VerificationTask(String),
}

impl fmt::Display for DownloaderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Download(error) => error.fmt(formatter),
            Self::Http(error) => write!(formatter, "http error: {error}"),
            Self::HttpStatus { status } => write!(formatter, "server answered HTTP {status}"),
            Self::InvalidResponse(message) => {
                write!(formatter, "invalid download response: {message}")
            }
            Self::Cancelled => formatter.write_str("download cancelled"),
            Self::RetriesExhausted {
                attempts,
                last_error,
            } => write!(
                formatter,
                "download failed after {attempts} attempt(s): {last_error}"
            ),
            Self::VerificationTask(message) => {
                write!(formatter, "checksum task failed: {message}")
            }
        }
    }
}

impl std::error::Error for DownloaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Download(error) => Some(error),
            Self::Http(error) => Some(error),
            _ => None,
        }
    }
}

impl From<DownloadError> for DownloaderError {
    fn from(error: DownloadError) -> Self {
        Self::Download(error)
    }
}

impl From<std::io::Error> for DownloaderError {
    fn from(error: std::io::Error) -> Self {
        DownloadError::from(error).into()
    }
}

impl From<reqwest::Error> for DownloaderError {
    fn from(error: reqwest::Error) -> Self {
        Self::Http(error)
    }
}

/// A reqwest client plus retry policy. Clone is cheap (the client is shared).
#[derive(Debug, Clone)]
pub struct Downloader {
    client: Client,
    config: DownloadConfig,
}

impl Downloader {
    /// Build a client with the connect timeout from `config` and default redirect policy.
    pub fn new(config: DownloadConfig) -> Result<Self, DownloaderError> {
        let client = Client::builder()
            .connect_timeout(config.connect_timeout)
            .user_agent(concat!("bitinf/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self { client, config })
    }

    /// Use a caller-built client (useful for proxy/TLS policy or localhost test clients).
    #[must_use]
    pub fn from_client(client: Client, config: DownloadConfig) -> Self {
        Self { client, config }
    }

    /// Download one file, resuming its `.part`, verifying its pinned hash when supplied,
    /// and atomically replacing the destination only after successful verification.
    ///
    /// The returned future is cancellation-aware: cancellation before or during transfer
    /// returns [`DownloaderError::Cancelled`] and leaves `.part` for a later attempt.
    /// Retryable failures also leave `.part`; checksum/size failures remove it. Hashing
    /// runs on `spawn_blocking` so a large model does not occupy an async worker.
    pub async fn download<F>(
        &self,
        request: DownloadRequest,
        cancellation: &CancellationToken,
        mut on_event: F,
    ) -> Result<DownloadOutcome, DownloaderError>
    where
        F: FnMut(DownloadEvent),
    {
        if request.file.name.is_empty() {
            return Err(
                DownloadError::InvalidSpec("file entry has an empty name".to_string()).into(),
            );
        }
        if request.file.sha256.as_deref() == Some("") {
            return Err(DownloadError::InvalidSpec("expected sha256 is empty".to_string()).into());
        }
        let destination = destination_for(&request)?;
        let part = part_path(&destination)?;
        let expected_total = (request.file.bytes > 0).then_some(request.file.bytes);
        let initial = PartState::inspect(&part, expected_total)?;
        let resumed_from = initial.resume_offset;

        if cancellation.is_cancelled() {
            return Err(DownloaderError::Cancelled);
        }
        on_event(DownloadEvent::Started {
            url: request.url.clone(),
            destination: destination.clone(),
            resume_offset: resumed_from,
            expected_total,
        });
        on_event(DownloadEvent::Progress {
            downloaded: resumed_from,
            total_bytes: expected_total,
        });

        let mut attempts = 0usize;
        let mut failures = 0usize;
        let mut effective_total = expected_total;

        loop {
            if cancellation.is_cancelled() {
                return Err(DownloaderError::Cancelled);
            }
            let state = PartState::inspect(&part, expected_total)?;
            if expected_total == Some(state.resume_offset) {
                break;
            }

            attempts += 1;
            match self
                .fetch_attempt(
                    &request.url,
                    &part,
                    state.resume_offset,
                    expected_total,
                    cancellation,
                    &mut on_event,
                )
                .await
            {
                Ok(outcome) => {
                    failures = 0;
                    effective_total = outcome.total_bytes;
                    if outcome.partial {
                        continue;
                    }
                    break;
                }
                Err(AttemptError::Cancelled) => return Err(DownloaderError::Cancelled),
                Err(AttemptError::Retryable(message)) => {
                    failures += 1;
                    if failures > self.config.max_retries {
                        return Err(DownloaderError::RetriesExhausted {
                            attempts,
                            last_error: message,
                        });
                    }
                    let delay = retry_delay(&self.config, failures);
                    if self.wait_or_cancel(cancellation, delay).await {
                        return Err(DownloaderError::Cancelled);
                    }
                }
                Err(AttemptError::Terminal(error)) => return Err(error),
            }
        }

        if cancellation.is_cancelled() {
            return Err(DownloaderError::Cancelled);
        }

        // The transfer loop only exits once the local part covers the known total (or an
        // unknown-length response ended). Verify the assembled part before renaming it.
        let part_state = PartState::inspect(&part, expected_total)?;
        if let Some(total) = effective_total {
            if part_state.existing_bytes != total {
                let error = DownloadError::SizeMismatch {
                    path: part.clone(),
                    expected: total,
                    actual: part_state.existing_bytes,
                };
                remove_verified_part(&part).await;
                return Err(error.into());
            }
        }

        let hash_verified = if let Some(expected_sha256) = request.file.sha256.as_deref() {
            on_event(DownloadEvent::Verifying {
                destination: destination.clone(),
                bytes: part_state.existing_bytes,
            });
            let verification_path = part.clone();
            let expected_sha256 = expected_sha256.to_string();
            let alternates = request.file.alt_sha256.clone();
            let expected_bytes = request.file.bytes;
            let result = tokio::task::spawn_blocking(move || {
                verify_file_hashes(
                    &verification_path,
                    expected_bytes,
                    &expected_sha256,
                    &alternates,
                )
            })
            .await
            .map_err(|error| DownloaderError::VerificationTask(error.to_string()))?;
            if let Err(error) = result {
                if is_corrupt_part(&error) {
                    remove_verified_part(&part).await;
                }
                return Err(error.into());
            }
            true
        } else {
            if let Some(expected) = expected_total {
                if part_state.existing_bytes != expected {
                    let error = DownloadError::SizeMismatch {
                        path: part.clone(),
                        expected,
                        actual: part_state.existing_bytes,
                    };
                    remove_verified_part(&part).await;
                    return Err(error.into());
                }
            }
            false
        };

        if cancellation.is_cancelled() {
            return Err(DownloaderError::Cancelled);
        }
        atomic_replace(&part, &destination)?;
        let bytes = part_state.existing_bytes;
        on_event(DownloadEvent::Finished {
            destination: destination.clone(),
            bytes,
            resumed_from,
        });
        Ok(DownloadOutcome {
            destination,
            bytes,
            resumed_from,
            attempts,
            hash_verified,
        })
    }

    /// Make one HTTP request, validate its status/range, and append its body to `.part`.
    /// A connection/body failure after some bytes were written is retryable; the next
    /// outer-loop attempt re-reads the part length and asks for the remaining range.
    async fn fetch_attempt<F>(
        &self,
        url: &str,
        part: &Path,
        offset: u64,
        expected_total: Option<u64>,
        cancellation: &CancellationToken,
        on_event: &mut F,
    ) -> Result<FetchOutcome, AttemptError>
    where
        F: FnMut(DownloadEvent),
    {
        let mut builder = self.client.get(url).header(ACCEPT_ENCODING, "identity");
        if offset > 0 {
            builder = builder.header(RANGE, range_header(offset));
        }
        let send_result = tokio::select! {
            _ = cancellation.cancelled() => return Err(AttemptError::Cancelled),
            result = tokio::time::timeout(self.config.idle_timeout, builder.send()) => result,
        };
        let mut response = match send_result {
            Err(_) => {
                return Err(AttemptError::Retryable(
                    "timed out waiting for response headers".to_string(),
                ));
            }
            Ok(Err(error)) if error.is_builder() || error.is_redirect() => {
                return Err(AttemptError::Terminal(DownloaderError::Http(error)));
            }
            Ok(Err(error)) => {
                return Err(AttemptError::Retryable(format!("request failed: {error}")));
            }
            Ok(Ok(response)) => response,
        };

        let status = response.status();
        if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
            let code = status.as_u16();
            if retryable_status(code) {
                return Err(AttemptError::Retryable(format!(
                    "server answered HTTP {code}"
                )));
            }
            return Err(AttemptError::Terminal(DownloaderError::HttpStatus {
                status: code,
            }));
        }

        let content_length = response_header_u64(&response, CONTENT_LENGTH)?;
        let content_range = match response.headers().get(CONTENT_RANGE) {
            Some(value) => Some(parse_content_range_header(value)?),
            None => None,
        };

        let (write_offset, total, body_limit) = if status == StatusCode::PARTIAL_CONTENT {
            let range = content_range.ok_or_else(|| {
                AttemptError::Terminal(DownloaderError::InvalidResponse(
                    "HTTP 206 response has no Content-Range".to_string(),
                ))
            })?;
            if range.start != offset {
                return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                    format!(
                        "server resumed at byte {} instead of requested offset {offset}",
                        range.start
                    ),
                )));
            }
            if let (Some(pinned), Some(remote)) = (expected_total, range.total) {
                if pinned != remote {
                    return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                        format!(
                            "Content-Range total {remote} differs from the published size {pinned}"
                        ),
                    )));
                }
            }
            if let Some(length) = content_length {
                if length != range.byte_len() {
                    return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                        format!(
                            "Content-Length {length} differs from Content-Range length {}",
                            range.byte_len()
                        ),
                    )));
                }
            }
            let total = expected_total.or(range.total);
            if let Some(total) = total {
                if range
                    .start
                    .checked_add(range.byte_len())
                    .is_none_or(|end| end > total)
                {
                    return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                        format!(
                            "Content-Range {}-{} does not fit within total {total}",
                            range.start, range.end
                        ),
                    )));
                }
            }
            (offset, total, Some(range.byte_len()))
        } else {
            // A server that ignores `Range` sends the whole representation. Accept that
            // fallback, but truncate the old part before writing byte zero so the body is
            // never appended after existing partial bytes.
            if let Some(length) = content_length {
                if let Some(pinned) = expected_total {
                    if length != pinned {
                        return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                            format!(
                                "Content-Length {length} differs from the published size {pinned}"
                            ),
                        )));
                    }
                }
            }
            let total = expected_total.or(content_length);
            let limit = content_length.or(expected_total);
            (0, total, limit)
        };

        let mut options = tokio::fs::OpenOptions::new();
        options.write(true).create(true);
        if write_offset == 0 {
            options.truncate(true);
        } else {
            options.append(true);
        }
        let mut file = options.open(part).await.map_err(terminal_io)?;
        let mut downloaded = write_offset;
        if write_offset == 0 && offset > 0 {
            // The server declined the range request; tell observers that the old partial
            // bytes were discarded rather than silently jumping backwards.
            on_event(DownloadEvent::Progress {
                downloaded: 0,
                total_bytes: total,
            });
        }

        let mut received = 0u64;
        loop {
            let chunk_result = tokio::select! {
                _ = cancellation.cancelled() => {
                    file.flush().await.map_err(terminal_io)?;
                    return Err(AttemptError::Cancelled);
                }
                result = tokio::time::timeout(self.config.idle_timeout, response.chunk()) => result,
            };
            let next = match chunk_result {
                Err(_) => {
                    file.flush().await.map_err(terminal_io)?;
                    return Err(AttemptError::Retryable(format!(
                        "timed out waiting for body bytes at offset {downloaded}"
                    )));
                }
                Ok(Err(error)) => {
                    file.flush().await.map_err(terminal_io)?;
                    return Err(AttemptError::Retryable(format!(
                        "body read failed at offset {downloaded}: {error}"
                    )));
                }
                Ok(Ok(next)) => next,
            };
            let Some(chunk) = next else {
                break;
            };
            if chunk.is_empty() {
                continue;
            }
            if let Some(limit) = body_limit {
                let remaining = limit.saturating_sub(received);
                if (chunk.len() as u64) > remaining {
                    file.flush().await.map_err(terminal_io)?;
                    return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
                        format!("response body exceeds its declared length at offset {downloaded}"),
                    )));
                }
            }
            file.write_all(&chunk).await.map_err(terminal_io)?;
            received += chunk.len() as u64;
            downloaded = write_offset + received;
            on_event(DownloadEvent::Progress {
                downloaded,
                total_bytes: total,
            });
        }
        file.flush().await.map_err(terminal_io)?;
        drop(file);

        if let Some(limit) = body_limit {
            if received != limit {
                return Err(AttemptError::Retryable(format!(
                    "response ended after {received} of {limit} body bytes"
                )));
            }
        }
        if status == StatusCode::OK {
            if let Some(total) = total {
                if downloaded != total {
                    return Err(AttemptError::Retryable(format!(
                        "full response ended at {downloaded} of {total} bytes"
                    )));
                }
            }
        }
        let partial = total.is_some_and(|total| downloaded < total);
        if partial && received == 0 {
            return Err(AttemptError::Retryable(format!(
                "server returned no bytes at offset {offset}"
            )));
        }
        Ok(FetchOutcome {
            total_bytes: total,
            partial,
        })
    }

    async fn wait_or_cancel(&self, cancellation: &CancellationToken, delay: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + delay;
        loop {
            if cancellation.is_cancelled() {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            tokio::time::sleep(remaining.min(Duration::from_millis(25))).await;
        }
    }
}

struct FetchOutcome {
    total_bytes: Option<u64>,
    partial: bool,
}

enum AttemptError {
    Cancelled,
    Retryable(String),
    Terminal(DownloaderError),
}

fn destination_for(request: &DownloadRequest) -> Result<PathBuf, DownloaderError> {
    let relative = match request.file.to.as_deref() {
        Some(path) if !path.as_os_str().is_empty() => path,
        _ => Path::new(&request.file.name),
    };
    let destination = safe_destination(&request.root, relative)?;
    if let Ok(metadata) = std::fs::symlink_metadata(&destination) {
        if !metadata.is_file() {
            return Err(DownloadError::InvalidSpec(format!(
                "download destination is not a regular file: {}",
                destination.display()
            ))
            .into());
        }
    }
    let Some(parent) = destination.parent() else {
        return Err(DownloadError::InvalidSpec(format!(
            "download destination has no parent folder: {}",
            destination.display()
        ))
        .into());
    };
    match std::fs::metadata(parent) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            return Err(DownloadError::InvalidSpec(format!(
                "download destination parent is not a folder: {}",
                parent.display()
            ))
            .into());
        }
        Err(error) => return Err(DownloadError::from(error).into()),
    }
    Ok(destination)
}

fn response_header_u64(
    response: &Response,
    name: reqwest::header::HeaderName,
) -> Result<Option<u64>, AttemptError> {
    let Some(value) = response.headers().get(name) else {
        return Ok(None);
    };
    let text = value.to_str().map_err(|_| {
        AttemptError::Terminal(DownloaderError::InvalidResponse(
            "header is not valid text".to_string(),
        ))
    })?;
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(AttemptError::Terminal(DownloaderError::InvalidResponse(
            format!("invalid Content-Length: {text:?}"),
        )));
    }
    text.parse::<u64>().map(Some).map_err(|error| {
        AttemptError::Terminal(DownloaderError::InvalidResponse(format!(
            "invalid Content-Length: {text:?} ({error})"
        )))
    })
}

fn parse_content_range_header(
    value: &reqwest::header::HeaderValue,
) -> Result<ContentRange, AttemptError> {
    let text = value.to_str().map_err(|_| {
        AttemptError::Terminal(DownloaderError::InvalidResponse(
            "Content-Range is not valid text".to_string(),
        ))
    })?;
    parse_content_range(text)
        .map_err(|message| AttemptError::Terminal(DownloaderError::InvalidResponse(message)))
}

fn retryable_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504)
}

fn retry_delay(config: &DownloadConfig, failures: usize) -> Duration {
    let exponent = failures.saturating_sub(1).min(31) as u32;
    config
        .retry_backoff
        .saturating_mul(1u32 << exponent)
        .min(config.max_retry_backoff)
}

fn terminal_io(error: std::io::Error) -> AttemptError {
    AttemptError::Terminal(DownloadError::from(error).into())
}

fn is_corrupt_part(error: &DownloadError) -> bool {
    matches!(
        error,
        DownloadError::Checksum { .. } | DownloadError::SizeMismatch { .. }
    )
}

async fn remove_verified_part(part: &Path) {
    let _ = tokio::fs::remove_file(part).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::download::FileSpec;
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::task::JoinHandle;

    fn sha_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn file(name: &str, bytes: &[u8], expected_sha: Option<String>) -> FileSpec {
        FileSpec {
            name: name.to_string(),
            to: None,
            bytes: bytes.len() as u64,
            sha256: expected_sha,
            alt_sha256: Vec::new(),
            key: None,
            role: None,
        }
    }

    #[derive(Clone)]
    enum MockPolicy {
        HonorRange,
        IgnoreRange,
        FailFirst(Arc<AtomicUsize>),
        TruncateFirst(Arc<AtomicBool>),
    }

    struct MockServer {
        url: String,
        requests: Arc<Mutex<Vec<Option<String>>>>,
        task: JoinHandle<()>,
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl MockServer {
        async fn start(body: Vec<u8>, policy: MockPolicy) -> Self {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let address = listener.local_addr().unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let recorded = Arc::clone(&requests);
            let task = tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        break;
                    };
                    let body = body.clone();
                    let policy = policy.clone();
                    let recorded = Arc::clone(&recorded);
                    tokio::spawn(async move {
                        handle_mock(stream, &body, &policy, &recorded).await;
                    });
                }
            });
            Self {
                url: format!("http://{address}/model.bin"),
                requests,
                task,
            }
        }

        fn requests(&self) -> Vec<Option<String>> {
            self.requests.lock().unwrap().clone()
        }
    }

    async fn handle_mock(
        mut stream: TcpStream,
        body: &[u8],
        policy: &MockPolicy,
        requests: &Mutex<Vec<Option<String>>>,
    ) {
        let request = read_request(&mut stream).await;
        let range = request.lines().skip(1).find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("range")
                .then(|| value.trim().to_string())
        });
        requests.lock().unwrap().push(range.clone());

        if let MockPolicy::FailFirst(remaining) = policy {
            if remaining
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                send_response(&mut stream, "503 Service Unavailable", &[], b"", None).await;
                return;
            }
        }

        let mut start = 0usize;
        let mut status = "200 OK";
        let mut content_range = None;
        if !matches!(policy, MockPolicy::IgnoreRange) {
            if let Some(value) = range.as_deref() {
                if let Some(parsed) = value
                    .strip_prefix("bytes=")
                    .and_then(|rest| rest.strip_suffix('-'))
                    .and_then(|digits| digits.parse::<usize>().ok())
                {
                    if parsed >= body.len() {
                        let range = format!("bytes */{}", body.len());
                        send_response(
                            &mut stream,
                            "416 Range Not Satisfiable",
                            &[("Content-Range", &range)],
                            b"",
                            Some(0),
                        )
                        .await;
                        return;
                    }
                    start = parsed;
                    status = "206 Partial Content";
                    content_range = Some(format!(
                        "bytes {start}-{}/{len}",
                        body.len() - 1,
                        len = body.len()
                    ));
                }
            }
        }

        let payload = &body[start..];
        let headers = content_range
            .as_deref()
            .map(|value| vec![("Content-Range", value)])
            .unwrap_or_default();
        let truncate =
            matches!(policy, MockPolicy::TruncateFirst(flag) if !flag.swap(true, Ordering::SeqCst));
        let sent = if truncate {
            &payload[..payload.len() / 2]
        } else {
            payload
        };
        send_response(&mut stream, status, &headers, sent, Some(payload.len())).await;
    }

    async fn read_request(stream: &mut TcpStream) -> String {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let read = stream.read(&mut chunk).await.unwrap_or(0);
            if read == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..read]);
            if bytes.windows(4).any(|window| window == b"\r\n\r\n") || bytes.len() >= 16 * 1024 {
                break;
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    async fn send_response(
        stream: &mut TcpStream,
        status: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
        advertised_length: Option<usize>,
    ) {
        let length = advertised_length.unwrap_or(body.len());
        let mut head = format!(
            "HTTP/1.1 {status}\r\nConnection: close\r\nAccept-Ranges: bytes\r\nContent-Length: {length}\r\n"
        );
        for (name, value) in extra_headers {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        let _ = stream.write_all(head.as_bytes()).await;
        let _ = stream.write_all(body).await;
        let _ = stream.shutdown().await;
    }

    fn test_downloader(max_retries: usize) -> Downloader {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        Downloader::from_client(
            client,
            DownloadConfig {
                max_retries,
                retry_backoff: Duration::from_millis(10),
                max_retry_backoff: Duration::from_millis(50),
                connect_timeout: Duration::from_secs(2),
                idle_timeout: Duration::from_secs(2),
            },
        )
    }

    fn test_timeout() -> Duration {
        Duration::from_secs(5)
    }

    #[test]
    fn range_header_and_part_state_offset_math() {
        assert_eq!(range_header(0), "bytes=0-");
        assert_eq!(range_header(7), "bytes=7-");
        assert_eq!(range_header(u64::MAX), format!("bytes={}-", u64::MAX));

        let resume = PartState::new(7, Some(16));
        assert_eq!(resume.existing_bytes, 7);
        assert_eq!(resume.expected_total, Some(16));
        assert_eq!(resume.resume_offset, 7);

        let complete = PartState::new(16, Some(16));
        assert_eq!(complete.resume_offset, 16);

        // A part longer than the published file cannot be resumed.
        let oversized = PartState::new(17, Some(16));
        assert_eq!(oversized.existing_bytes, 17);
        assert_eq!(oversized.resume_offset, 0);

        let unknown = PartState::new(17, None);
        assert_eq!(unknown.expected_total, None);
        assert_eq!(unknown.resume_offset, 17);

        assert_eq!(
            part_path(Path::new("/models/qwen.gguf")).unwrap(),
            Path::new("/models/qwen.gguf.part")
        );
        assert!(matches!(
            part_path(Path::new("/")),
            Err(DownloaderError::Download(DownloadError::InvalidSpec(_)))
        ));
    }

    #[test]
    fn content_range_parser_accepts_single_ranges_and_rejects_malformed_values() {
        assert_eq!(
            parse_content_range("bytes 0-99/100").unwrap(),
            ContentRange {
                start: 0,
                end: 99,
                total: Some(100)
            }
        );
        assert_eq!(
            parse_content_range("BYTES 4-9/10").unwrap(),
            ContentRange {
                start: 4,
                end: 9,
                total: Some(10)
            }
        );
        assert_eq!(parse_content_range("bytes 0-0/1").unwrap().byte_len(), 1);
        assert_eq!(
            parse_content_range("bytes 100-199/*").unwrap(),
            ContentRange {
                start: 100,
                end: 199,
                total: None
            }
        );

        for malformed in [
            "",
            "items 0-9/10",
            "bytes",
            "bytes 0-9",
            "bytes 9-0/10",
            "bytes 0-9/9",
            "bytes 0-9/0",
            "bytes -1-9/10",
            "bytes 0--1/10",
            "bytes 0-9/10 extra",
            "bytes 0-9/10, 20-29/30",
            "bytes 0-18446744073709551615/*",
            "bytes 18446744073709551616-18446744073709551616/18446744073709551617",
        ] {
            assert!(
                parse_content_range(malformed).is_err(),
                "accepted malformed Content-Range: {malformed:?}"
            );
        }
    }

    #[test]
    fn inspection_rejects_symlinked_part_and_treats_missing_as_zero() {
        let directory = tempfile::tempdir().unwrap();
        let part = directory.path().join("model.bin.part");
        assert_eq!(
            PartState::inspect(&part, Some(5)).unwrap(),
            PartState::new(0, Some(5))
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let victim = directory.path().join("victim");
            std::fs::write(&victim, b"abcdef").unwrap();
            symlink(&victim, &part).unwrap();
            assert!(matches!(
                PartState::inspect(&part, Some(6)),
                Err(DownloaderError::Download(DownloadError::UnsafePath(_)))
            ));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn resumes_part_with_range_and_atomically_finalizes() {
        let body = b"0123456789abcdefghijklmnopqrstuvwxyz".to_vec();
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let destination = root.join("model.bin");
        let part = root.join("model.bin.part");
        std::fs::write(&part, &body[..7]).unwrap();
        let server = MockServer::start(body.clone(), MockPolicy::HonorRange).await;
        let checksum = sha_hex(&body);
        let request = DownloadRequest::new(
            server.url.clone(),
            &root,
            file("model.bin", &body, Some(checksum)),
        );
        let cancellation = CancellationToken::new();
        let mut events = Vec::new();

        let outcome = tokio::time::timeout(
            test_timeout(),
            test_downloader(2).download(request, &cancellation, |event| events.push(event)),
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert!(!part.exists());
        assert_eq!(outcome.destination, destination);
        assert_eq!(outcome.bytes, body.len() as u64);
        assert_eq!(outcome.resumed_from, 7);
        assert_eq!(outcome.attempts, 1);
        assert!(outcome.hash_verified);
        assert_eq!(server.requests(), vec![Some("bytes=7-".to_string())]);
        assert!(events.iter().any(|event| matches!(
            event,
            DownloadEvent::Progress { downloaded, total_bytes: Some(total) }
                if *downloaded == body.len() as u64 && *total == body.len() as u64
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            DownloadEvent::Verifying { bytes, .. } if *bytes == body.len() as u64
        )));
        assert!(matches!(
            events.last(),
            Some(DownloadEvent::Finished { .. })
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn checksum_failure_removes_part_and_keeps_existing_destination() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let destination = root.join("model.bin");
        let part = root.join("model.bin.part");
        std::fs::write(&destination, b"previous complete file").unwrap();
        let body = b"corrupt bytes from the server".to_vec();
        let server = MockServer::start(body.clone(), MockPolicy::HonorRange).await;
        let request = DownloadRequest::new(
            server.url.clone(),
            &root,
            file("model.bin", &body, Some(sha_hex(b"expected bytes"))),
        );

        let error = tokio::time::timeout(
            test_timeout(),
            test_downloader(2).download(request, &CancellationToken::new(), |_| {}),
        )
        .await
        .unwrap()
        .unwrap_err();

        assert!(
            matches!(
                error,
                DownloaderError::Download(DownloadError::Checksum { .. })
            ),
            "{error:?}"
        );
        assert!(!part.exists(), "bad .part must be removed");
        assert_eq!(
            std::fs::read(&destination).unwrap(),
            b"previous complete file"
        );
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retries_a_truncated_body_from_the_bytes_already_written() {
        let body = b"retry-after-a-short-response-0123456789".to_vec();
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let destination = root.join("model.bin");
        let server = MockServer::start(
            body.clone(),
            MockPolicy::TruncateFirst(Arc::new(AtomicBool::new(false))),
        )
        .await;
        let request = DownloadRequest::new(
            server.url.clone(),
            &root,
            file("model.bin", &body, Some(sha_hex(&body))),
        );

        let outcome = tokio::time::timeout(
            test_timeout(),
            test_downloader(2).download(request, &CancellationToken::new(), |_| {}),
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert_eq!(outcome.attempts, 2);
        assert_eq!(outcome.resumed_from, 0);
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0], None);
        assert_eq!(requests[1], Some(format!("bytes={}-", body.len() / 2)));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retries_retryable_status_and_ignored_range_restarts_safely() {
        let body = b"full body after a 503".to_vec();
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let failures = Arc::new(AtomicUsize::new(1));
        let server =
            MockServer::start(body.clone(), MockPolicy::FailFirst(Arc::clone(&failures))).await;
        let request = DownloadRequest::new(
            server.url.clone(),
            &root,
            file("model.bin", &body, Some(sha_hex(&body))),
        );

        let outcome = tokio::time::timeout(
            test_timeout(),
            test_downloader(1).download(request, &CancellationToken::new(), |_| {}),
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(std::fs::read(root.join("model.bin")).unwrap(), body);
        assert_eq!(outcome.attempts, 2);
        assert_eq!(server.requests(), vec![None, None]);

        // The pre-existing part is stale; this server ignores Range, so the downloader
        // must truncate it rather than append the full body after it.
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let part = root.join("model.bin.part");
        std::fs::write(&part, b"stale partial bytes").unwrap();
        let server = MockServer::start(body.clone(), MockPolicy::IgnoreRange).await;
        let request = DownloadRequest::new(
            server.url.clone(),
            &root,
            file("model.bin", &body, Some(sha_hex(&body))),
        );
        let outcome = tokio::time::timeout(
            test_timeout(),
            test_downloader(0).download(request, &CancellationToken::new(), |_| {}),
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(std::fs::read(root.join("model.bin")).unwrap(), body);
        assert_eq!(outcome.attempts, 1);
        assert_eq!(outcome.resumed_from, b"stale partial bytes".len() as u64);
        assert_eq!(
            server.requests(),
            vec![Some(format!("bytes={}-", b"stale partial bytes".len()))]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_during_a_stalled_body_keeps_written_bytes() {
        let body = b"0123456789".to_vec();
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let part = root.join("model.bin.part");
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server_body = body.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _ = read_request(&mut stream).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                server_body.len()
            );
            stream.write_all(head.as_bytes()).await.unwrap();
            stream.write_all(&server_body[..4]).await.unwrap();
            stream.flush().await.unwrap();
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        let request = DownloadRequest::new(
            format!("http://{address}/model.bin"),
            &root,
            file("model.bin", &body, Some(sha_hex(&body))),
        );
        let cancellation = CancellationToken::new();
        let progress = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&progress);
        let task = tokio::spawn({
            let downloader = test_downloader(1);
            let token = cancellation.clone();
            async move {
                downloader
                    .download(request, &token, move |event| {
                        if let DownloadEvent::Progress { downloaded, .. } = event {
                            seen.store(downloaded, Ordering::SeqCst);
                        }
                    })
                    .await
            }
        });
        tokio::time::timeout(test_timeout(), async {
            while progress.load(Ordering::SeqCst) < 4 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        cancellation.cancel();

        let result = tokio::time::timeout(test_timeout(), task)
            .await
            .unwrap()
            .unwrap();
        server.abort();

        assert!(
            matches!(result, Err(DownloaderError::Cancelled)),
            "{result:?}"
        );
        assert_eq!(std::fs::read(&part).unwrap(), &body[..4]);
        assert!(!root.join("model.bin").exists());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_before_start_keeps_part_and_skips_the_network() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let part = root.join("model.bin.part");
        std::fs::write(&part, b"keep me").unwrap();
        let body = b"not requested".to_vec();
        let request = DownloadRequest::new(
            "http://127.0.0.1:9/never-used",
            &root,
            file("model.bin", &body, Some(sha_hex(&body))),
        );
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = tokio::time::timeout(
            test_timeout(),
            test_downloader(1).download(request, &cancellation, |_| {}),
        )
        .await
        .unwrap()
        .unwrap_err();

        assert!(matches!(error, DownloaderError::Cancelled));
        assert_eq!(std::fs::read(&part).unwrap(), b"keep me");
        assert!(!root.join("model.bin").exists());
    }
}
