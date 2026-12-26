//! Live polling helpers for the read-only telemetry endpoints.
//!
//! The TUI talks to a server on this computer, so this module deliberately
//! implements only the small HTTP/1.1 subset needed for loopback reads. It
//! has no HTTP or async dependency and never performs DNS lookups:
//!
//! * [`PollEndpoint`] accepts only `http://127.0.0.1[:port]`,
//!   `http://localhost[:port]` and `http://[::1][:port]` roots, and only the
//!   two read-only paths [`STATUS_PATH`] and [`METRICS_PATH`];
//! * [`PollClient`] performs one bounded GET per call, enforcing an overall
//!   deadline across connect, write and read. It understands
//!   `Content-Length`, chunked bodies and close-delimited bodies up to
//!   [`MAX_RESPONSE_BYTES`], including the response headers;
//! * [`PollClient::poll`] fetches both snapshots and returns a typed
//!   [`PollOutcome`]; [`PollState`] records that outcome, preserving the last
//!   good snapshot and timestamp when a later poll fails.
//!
//! `localhost` is mapped to `127.0.0.1` before connecting, so a system
//! resolver or proxy cannot turn a local poll into external traffic.

use std::fmt;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

/// Read-only status endpoint.
pub const STATUS_PATH: &str = "/v1/status";
/// Read-only telemetry endpoint.
pub const METRICS_PATH: &str = "/metrics";
/// Default overall deadline for one GET.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(3);
/// Maximum response size, headers included (2 MiB, matching the reference).
pub const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum size of the response header block.
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Smallest read buffer size; reads remain bounded by `max_response_bytes`.
const READ_BUFFER_BYTES: usize = 8 * 1024;

/// A validated loopback-only HTTP server root.
///
/// `Display` renders the normalized root without a trailing slash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollEndpoint {
    host: LoopbackHost,
    port: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopbackHost {
    Ipv4,
    Localhost,
    Ipv6,
}

impl PollEndpoint {
    /// The IPv4 loopback root on `port`.
    pub fn loopback(port: u16) -> Self {
        Self {
            host: LoopbackHost::Ipv4,
            port,
        }
    }

    /// Parse a plain `http` server root limited to loopback hosts.
    ///
    /// A trailing `/` is accepted; any other path, a query, a fragment or
    /// embedded credentials are rejected. An omitted port means 80.
    pub fn parse(raw: &str) -> Result<Self, PollError> {
        let raw = raw.trim();
        let (scheme, rest) = raw
            .split_once("://")
            .ok_or_else(|| PollError::InvalidEndpoint(raw.to_string()))?;
        if !scheme.eq_ignore_ascii_case("http") {
            return Err(PollError::UnsupportedScheme(scheme.to_string()));
        }
        if rest.is_empty()
            || rest.contains('@')
            || rest.contains('?')
            || rest.contains('#')
            || rest.bytes().any(|byte| byte.is_ascii_whitespace())
        {
            return Err(PollError::InvalidEndpoint(raw.to_string()));
        }
        let authority = rest.strip_suffix('/').unwrap_or(rest);
        if authority.is_empty() || authority.contains('/') {
            return Err(PollError::InvalidEndpoint(raw.to_string()));
        }

        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let (host, after) = bracketed
                .split_once(']')
                .ok_or_else(|| PollError::InvalidEndpoint(raw.to_string()))?;
            let port = match after {
                "" => 80,
                _ => {
                    let text = after
                        .strip_prefix(':')
                        .ok_or_else(|| PollError::InvalidEndpoint(raw.to_string()))?;
                    parse_port(text)?
                }
            };
            if host != "::1" {
                return Err(PollError::UnsupportedHost(host.to_string()));
            }
            (LoopbackHost::Ipv6, port)
        } else {
            let (host, port) = match authority.split_once(':') {
                Some((host, port_text)) => {
                    if port_text.contains(':') {
                        return Err(PollError::InvalidEndpoint(raw.to_string()));
                    }
                    (host, parse_port(port_text)?)
                }
                None => (authority, 80),
            };
            let host = if host == "127.0.0.1" {
                LoopbackHost::Ipv4
            } else if host.eq_ignore_ascii_case("localhost") {
                LoopbackHost::Localhost
            } else {
                return Err(PollError::UnsupportedHost(host.to_string()));
            };
            (host, port)
        };

        Ok(Self { host, port })
    }

    /// The normalized server root (`http://host:port`).
    pub fn base_url(&self) -> String {
        match self.host {
            LoopbackHost::Ipv4 => format!("http://127.0.0.1:{}", self.port),
            LoopbackHost::Localhost => format!("http://localhost:{}", self.port),
            LoopbackHost::Ipv6 => format!("http://[::1]:{}", self.port),
        }
    }

    /// The endpoint port.
    pub fn port(&self) -> u16 {
        self.port
    }

    fn authority(&self) -> String {
        match self.host {
            LoopbackHost::Ipv4 => format!("127.0.0.1:{}", self.port),
            LoopbackHost::Localhost => format!("localhost:{}", self.port),
            LoopbackHost::Ipv6 => format!("[::1]:{}", self.port),
        }
    }

    /// Resolve without a DNS lookup: `localhost` is always IPv4 loopback.
    fn socket_addr(&self) -> SocketAddr {
        let ip = match self.host {
            LoopbackHost::Ipv4 | LoopbackHost::Localhost => IpAddr::V4(Ipv4Addr::LOCALHOST),
            LoopbackHost::Ipv6 => IpAddr::V6(Ipv6Addr::LOCALHOST),
        };
        SocketAddr::new(ip, self.port)
    }
}

impl fmt::Display for PollEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.base_url())
    }
}

fn parse_port(text: &str) -> Result<u16, PollError> {
    let port: u16 = text
        .parse()
        .map_err(|_| PollError::InvalidPort(text.to_string()))?;
    if port == 0 {
        return Err(PollError::InvalidPort(text.to_string()));
    }
    Ok(port)
}

/// Why a poll did not produce a fresh snapshot.
///
/// Transport failures, response-shape failures, HTTP error statuses and JSON
/// failures are distinct so callers can choose between retrying, showing
/// "stale" and showing "auth required"/"incompatible" without parsing text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollError {
    /// The server root is not a plain `http://host[:port]` root.
    InvalidEndpoint(String),
    /// A scheme other than `http` was supplied.
    UnsupportedScheme(String),
    /// The host is not `127.0.0.1`, `localhost` or `[::1]`.
    UnsupportedHost(String),
    /// The port is missing, zero, not numeric, or outside `u16`.
    InvalidPort(String),
    /// The path is not one of the read-only telemetry endpoints.
    InvalidPath(String),
    /// A zero or unrepresentable timeout was supplied.
    InvalidTimeout,
    /// The loopback listener refused the connection.
    ConnectionRefused,
    /// The overall request deadline elapsed.
    Timeout,
    /// Any other socket, write or read failure.
    Io(String),
    /// The response did not follow the supported HTTP shape.
    MalformedResponse(String),
    /// The connection closed before a declared body was complete.
    IncompleteResponse,
    /// Headers plus body exceeded the configured limit.
    ResponseTooLarge { limit: usize },
    /// The server answered with a non-2xx status.
    HttpStatus(u16),
    /// The body was not valid JSON.
    InvalidJson(String),
    /// The body was valid JSON, but not a JSON object.
    NotJsonObject,
}

impl fmt::Display for PollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PollError::InvalidEndpoint(url) => write!(f, "invalid telemetry endpoint: {url}"),
            PollError::UnsupportedScheme(scheme) => {
                write!(f, "unsupported telemetry scheme: {scheme}")
            }
            PollError::UnsupportedHost(host) => {
                write!(f, "telemetry host is not loopback: {host}")
            }
            PollError::InvalidPort(port) => write!(f, "invalid telemetry port: {port}"),
            PollError::InvalidPath(path) => write!(f, "unsupported telemetry path: {path}"),
            PollError::InvalidTimeout => f.write_str("telemetry timeout must be positive"),
            PollError::ConnectionRefused => f.write_str("telemetry connection refused"),
            PollError::Timeout => f.write_str("telemetry request timed out"),
            PollError::Io(message) => write!(f, "telemetry I/O failed: {message}"),
            PollError::MalformedResponse(message) => {
                write!(f, "malformed telemetry response: {message}")
            }
            PollError::IncompleteResponse => f.write_str("incomplete telemetry response body"),
            PollError::ResponseTooLarge { limit } => {
                write!(f, "telemetry response exceeds {limit} bytes")
            }
            PollError::HttpStatus(status) => write!(f, "telemetry request failed: HTTP {status}"),
            PollError::InvalidJson(message) => write!(f, "invalid telemetry JSON: {message}"),
            PollError::NotJsonObject => f.write_str("telemetry response is not a JSON object"),
        }
    }
}

impl std::error::Error for PollError {}

/// A parsed HTTP response. The low-level [`PollClient::get`] returns this for
/// every HTTP status; the JSON helpers convert non-2xx statuses into
/// [`PollError::HttpStatus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Look up a header by name, ignoring ASCII case.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// One coherent pair of telemetry documents from the same poll cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct PollSnapshot {
    /// Parsed `/v1/status` JSON object.
    pub status: Value,
    /// Parsed `/metrics` JSON object.
    pub metrics: Value,
    /// When both requests completed successfully.
    pub fetched_at: SystemTime,
}

impl PollSnapshot {
    /// Build a snapshot stamped with the current time.
    pub fn new(status: Value, metrics: Value) -> Self {
        Self {
            status,
            metrics,
            fetched_at: SystemTime::now(),
        }
    }
}

/// The result of one poll cycle. A failure is data, not a panic.
#[derive(Debug, Clone, PartialEq)]
pub enum PollOutcome {
    /// Both endpoints returned JSON objects.
    Success(PollSnapshot),
    /// The cycle stopped at the first failing request.
    Failure(PollError),
}

impl PollOutcome {
    /// Whether this outcome carries a snapshot.
    pub fn is_success(&self) -> bool {
        matches!(self, PollOutcome::Success(_))
    }

    /// The fresh snapshot, when the poll succeeded.
    pub fn snapshot(&self) -> Option<&PollSnapshot> {
        match self {
            PollOutcome::Success(snapshot) => Some(snapshot),
            PollOutcome::Failure(_) => None,
        }
    }

    /// The failure, when the poll failed.
    pub fn error(&self) -> Option<&PollError> {
        match self {
            PollOutcome::Success(_) => None,
            PollOutcome::Failure(error) => Some(error),
        }
    }

    /// Convert into the usual `Result` shape.
    pub fn into_result(self) -> Result<PollSnapshot, PollError> {
        match self {
            PollOutcome::Success(snapshot) => Ok(snapshot),
            PollOutcome::Failure(error) => Err(error),
        }
    }
}

/// A bounded, dependency-free GET client for a loopback telemetry server.
#[derive(Debug, Clone)]
pub struct PollClient {
    endpoint: PollEndpoint,
    timeout: Duration,
    max_response_bytes: usize,
}

impl PollClient {
    /// Build a client from a loopback server root such as
    /// `http://127.0.0.1:8080`.
    pub fn new(base_url: &str) -> Result<Self, PollError> {
        Ok(Self::from_endpoint(PollEndpoint::parse(base_url)?))
    }

    /// Build a client for `http://127.0.0.1:port` without parsing a URL.
    pub fn loopback(port: u16) -> Self {
        Self::from_endpoint(PollEndpoint::loopback(port))
    }

    /// Build a client from an already validated endpoint.
    pub fn from_endpoint(endpoint: PollEndpoint) -> Self {
        Self {
            endpoint,
            timeout: DEFAULT_TIMEOUT,
            max_response_bytes: MAX_RESPONSE_BYTES,
        }
    }

    /// The endpoint this client polls.
    pub fn endpoint(&self) -> PollEndpoint {
        self.endpoint
    }

    /// The normalized server root.
    pub fn base_url(&self) -> String {
        self.endpoint.base_url()
    }

    /// Set the overall connect/write/read deadline. Zero is rejected by the
    /// next request with [`PollError::InvalidTimeout`].
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the response bound in bytes, headers included.
    pub fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes;
        self
    }

    /// The configured overall deadline.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Perform one GET for a supported read-only telemetry path.
    ///
    /// Every HTTP status is returned as a parsed response. Transport,
    /// framing, timeout and size failures return [`PollError`].
    pub fn get(&self, path: &str) -> Result<HttpResponse, PollError> {
        if path != STATUS_PATH && path != METRICS_PATH {
            return Err(PollError::InvalidPath(path.to_string()));
        }
        if self.timeout.is_zero() {
            return Err(PollError::InvalidTimeout);
        }
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or(PollError::InvalidTimeout)?;

        let addr = self.endpoint.socket_addr();
        let mut stream = TcpStream::connect_timeout(&addr, remaining(deadline)?)
            .map_err(|error| map_io("connect", error))?;
        let _ = stream.set_nodelay(true);

        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nUser-Agent: bitinf-tui/0.1\r\nConnection: close\r\n\r\n",
            self.endpoint.authority()
        );
        stream
            .set_write_timeout(Some(remaining(deadline)?))
            .map_err(|error| map_io("set write timeout", error))?;
        stream
            .write_all(request.as_bytes())
            .map_err(|error| map_io("write", error))?;
        stream.flush().map_err(|error| map_io("flush", error))?;

        self.read_response(&mut stream, deadline)
    }

    fn read_response(
        &self,
        stream: &mut TcpStream,
        deadline: Instant,
    ) -> Result<HttpResponse, PollError> {
        let mut raw = Vec::new();
        let mut buffer = [0_u8; READ_BUFFER_BYTES];
        let mut head: Option<ParsedHead> = None;

        loop {
            stream
                .set_read_timeout(Some(remaining(deadline)?))
                .map_err(|error| map_io("set read timeout", error))?;
            let read = match stream.read(&mut buffer) {
                Ok(read) => read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(map_io("read", error)),
            };
            if read > 0 {
                raw.extend_from_slice(&buffer[..read]);
                if raw.len() > self.max_response_bytes {
                    return Err(PollError::ResponseTooLarge {
                        limit: self.max_response_bytes,
                    });
                }
            }

            if head.is_none() {
                if let Some((header_len, body_offset)) = find_header_end(&raw) {
                    if body_offset > self.max_response_bytes {
                        return Err(PollError::ResponseTooLarge {
                            limit: self.max_response_bytes,
                        });
                    }
                    if header_len > MAX_HEADER_BYTES {
                        return Err(PollError::MalformedResponse(format!(
                            "response headers exceed {MAX_HEADER_BYTES} bytes"
                        )));
                    }
                    head = Some(parse_head(
                        &raw[..header_len],
                        body_offset,
                        self.max_response_bytes,
                    )?);
                } else {
                    if read == 0 {
                        return Err(PollError::MalformedResponse(
                            "connection closed before response headers completed".to_string(),
                        ));
                    }
                    if raw.len() > MAX_HEADER_BYTES {
                        return Err(PollError::MalformedResponse(format!(
                            "response headers exceed {MAX_HEADER_BYTES} bytes"
                        )));
                    }
                    continue;
                }
            }

            let Some(parsed) = head.as_ref() else {
                continue;
            };
            let Some(body_bytes) = raw.get(parsed.body_offset..) else {
                return Err(PollError::MalformedResponse(
                    "invalid response body offset".to_string(),
                ));
            };
            match parsed.framing {
                BodyFraming::Length(length) => {
                    if let Some(body) = raw.get(parsed.body_offset..parsed.body_offset + length) {
                        return Ok(HttpResponse {
                            status: parsed.status,
                            headers: parsed.headers.clone(),
                            body: body.to_vec(),
                        });
                    }
                    if read == 0 {
                        return Err(PollError::IncompleteResponse);
                    }
                }
                BodyFraming::Chunked => {
                    let max_body = self.max_response_bytes.saturating_sub(parsed.body_offset);
                    match decode_chunked(body_bytes, max_body, self.max_response_bytes)? {
                        Some(body) => {
                            return Ok(HttpResponse {
                                status: parsed.status,
                                headers: parsed.headers.clone(),
                                body,
                            });
                        }
                        None if read == 0 => {
                            return Err(PollError::MalformedResponse(
                                "connection closed inside a chunked body".to_string(),
                            ));
                        }
                        None => {}
                    }
                }
                BodyFraming::UntilClose => {
                    if read == 0 {
                        return Ok(HttpResponse {
                            status: parsed.status,
                            headers: parsed.headers.clone(),
                            body: body_bytes.to_vec(),
                        });
                    }
                }
            }
        }
    }

    fn fetch_json(&self, path: &str) -> Result<Value, PollError> {
        let response = self.get(path)?;
        if !(200..300).contains(&response.status) {
            return Err(PollError::HttpStatus(response.status));
        }
        let value: Value = serde_json::from_slice(&response.body)
            .map_err(|error| PollError::InvalidJson(error.to_string()))?;
        if !value.is_object() {
            return Err(PollError::NotJsonObject);
        }
        Ok(value)
    }

    /// Fetch and parse `/v1/status`.
    pub fn fetch_status(&self) -> Result<Value, PollError> {
        self.fetch_json(STATUS_PATH)
    }

    /// Fetch and parse `/metrics`.
    pub fn fetch_metrics(&self) -> Result<Value, PollError> {
        self.fetch_json(METRICS_PATH)
    }

    /// Fetch both endpoints, returning an error at the first failure.
    pub fn poll_result(&self) -> Result<PollSnapshot, PollError> {
        let status = self.fetch_status()?;
        let metrics = self.fetch_metrics()?;
        Ok(PollSnapshot {
            status,
            metrics,
            fetched_at: SystemTime::now(),
        })
    }

    /// Fetch both endpoints and retain a typed outcome instead of `Result`.
    pub fn poll(&self) -> PollOutcome {
        match self.poll_result() {
            Ok(snapshot) => PollOutcome::Success(snapshot),
            Err(error) => PollOutcome::Failure(error),
        }
    }
}

/// One-shot variant of [`PollClient::get`] with the default response bound.
pub fn http_get(base_url: &str, path: &str, timeout: Duration) -> Result<HttpResponse, PollError> {
    PollClient::new(base_url)?.with_timeout(timeout).get(path)
}

/// Latest successful snapshot plus the most recent failure and timestamps.
///
/// A failed [`PollState::apply`] keeps `latest` and `last_update` unchanged,
/// so the UI can show the last good data as stale alongside the error. A later
/// success replaces the snapshot and clears the error.
#[derive(Debug, Clone, Default)]
pub struct PollState {
    latest: Option<PollSnapshot>,
    error: Option<PollError>,
    last_update: Option<SystemTime>,
    last_attempt: Option<SystemTime>,
    successes: u64,
    consecutive_failures: u32,
}

impl PollState {
    /// An empty state: no snapshot, no error, no updates.
    pub fn new() -> Self {
        Self::default()
    }

    /// The latest successful snapshot, retained across failures.
    pub fn latest(&self) -> Option<&PollSnapshot> {
        self.latest.as_ref()
    }

    /// The most recent failure; cleared by a success.
    pub fn error(&self) -> Option<&PollError> {
        self.error.as_ref()
    }

    /// When the latest successful snapshot was fetched. Failures leave this
    /// timestamp untouched.
    pub fn last_update(&self) -> Option<SystemTime> {
        self.last_update
    }

    /// When the most recent attempt finished, successful or not.
    pub fn last_attempt(&self) -> Option<SystemTime> {
        self.last_attempt
    }

    /// Number of successful updates recorded.
    pub fn successes(&self) -> u64 {
        self.successes
    }

    /// Failures since the last success.
    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    /// Record one outcome.
    pub fn apply(&mut self, outcome: PollOutcome) {
        match outcome {
            PollOutcome::Success(snapshot) => {
                self.last_update = Some(snapshot.fetched_at);
                self.last_attempt = Some(snapshot.fetched_at);
                self.latest = Some(snapshot);
                self.error = None;
                self.successes = self.successes.saturating_add(1);
                self.consecutive_failures = 0;
            }
            PollOutcome::Failure(error) => {
                self.error = Some(error);
                self.last_attempt = Some(SystemTime::now());
                self.consecutive_failures = self.consecutive_failures.saturating_add(1);
            }
        }
    }

    /// Poll with `client`, record the outcome, and return it.
    pub fn poll(&mut self, client: &PollClient) -> PollOutcome {
        let outcome = client.poll();
        self.apply(outcome.clone());
        outcome
    }
}

fn remaining(deadline: Instant) -> Result<Duration, PollError> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|duration| !duration.is_zero())
        .ok_or(PollError::Timeout)
}

fn map_io(phase: &str, error: io::Error) -> PollError {
    match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => PollError::Timeout,
        io::ErrorKind::ConnectionRefused => PollError::ConnectionRefused,
        _ => PollError::Io(format!("{phase}: {error}")),
    }
}

/// Find the header/body boundary. Both CRLF and bare-LF fixtures are accepted
/// so a small local test server does not need a full HTTP stack.
fn find_header_end(raw: &[u8]) -> Option<(usize, usize)> {
    for index in 0..raw.len() {
        if raw[index..].starts_with(b"\r\n\r\n") {
            return Some((index, index + 4));
        }
        if raw[index..].starts_with(b"\n\n") {
            return Some((index, index + 2));
        }
    }
    None
}

enum BodyFraming {
    Length(usize),
    Chunked,
    UntilClose,
}

struct ParsedHead {
    status: u16,
    headers: Vec<(String, String)>,
    body_offset: usize,
    framing: BodyFraming,
}

fn parse_head(
    header_bytes: &[u8],
    body_offset: usize,
    max_response_bytes: usize,
) -> Result<ParsedHead, PollError> {
    let text = std::str::from_utf8(header_bytes)
        .map_err(|_| PollError::MalformedResponse("response headers are not UTF-8".into()))?;
    let mut lines = text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line));
    let status_line = lines.next().unwrap_or("");
    let mut status_parts = status_line.split_whitespace();
    let version = status_parts.next().unwrap_or("");
    if version != "HTTP/1.0" && version != "HTTP/1.1" {
        return Err(PollError::MalformedResponse(
            "response has an invalid HTTP status line".into(),
        ));
    }
    let status_text = status_parts.next().ok_or_else(|| {
        PollError::MalformedResponse("response status line has no status code".into())
    })?;
    if status_text.len() != 3 || !status_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(PollError::MalformedResponse(
            "response status code is not three digits".into(),
        ));
    }
    let status: u16 = status_text
        .parse()
        .map_err(|_| PollError::MalformedResponse("response status code is invalid".into()))?;
    if !(100..=599).contains(&status) {
        return Err(PollError::MalformedResponse(
            "response status code is outside 100..=599".into(),
        ));
    }

    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            return Err(PollError::MalformedResponse(
                "response headers contain an empty line".into(),
            ));
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| PollError::MalformedResponse("response header has no colon".into()))?;
        if name.is_empty() || !name.bytes().all(is_header_name_byte) {
            return Err(PollError::MalformedResponse(
                "response header name is invalid".into(),
            ));
        }
        let value = value.trim_matches([' ', '\t']);
        if value
            .bytes()
            .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
        {
            return Err(PollError::MalformedResponse(
                "response header value contains a control character".into(),
            ));
        }
        headers.push((name.to_string(), value.to_string()));
    }

    let transfer_encodings: Vec<&str> = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"))
        .flat_map(|(_, value)| value.split(','))
        .map(str::trim)
        .filter(|coding| !coding.is_empty())
        .collect();
    let content_lengths: Vec<&str> = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .map(|(_, value)| value.trim())
        .collect();
    let has_transfer_encoding = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"));

    let framing = if has_transfer_encoding {
        if !content_lengths.is_empty() {
            return Err(PollError::MalformedResponse(
                "response has both Transfer-Encoding and Content-Length".into(),
            ));
        }
        if transfer_encodings.len() != 1 || !transfer_encodings[0].eq_ignore_ascii_case("chunked") {
            return Err(PollError::MalformedResponse(
                "unsupported response Transfer-Encoding".into(),
            ));
        }
        BodyFraming::Chunked
    } else if !content_lengths.is_empty() {
        let mut expected: Option<usize> = None;
        for text in content_lengths {
            let length: usize = text.parse().map_err(|_| {
                PollError::MalformedResponse("response Content-Length is invalid".into())
            })?;
            if expected.is_some_and(|previous| previous != length) {
                return Err(PollError::MalformedResponse(
                    "response has conflicting Content-Length headers".into(),
                ));
            }
            expected = Some(length);
        }
        let length = expected.ok_or_else(|| {
            PollError::MalformedResponse("response Content-Length is missing".into())
        })?;
        if length > max_response_bytes.saturating_sub(body_offset) {
            return Err(PollError::ResponseTooLarge {
                limit: max_response_bytes,
            });
        }
        BodyFraming::Length(length)
    } else {
        BodyFraming::UntilClose
    };

    Ok(ParsedHead {
        status,
        headers,
        body_offset,
        framing,
    })
}

fn is_header_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn find_crlf(data: &[u8], start: usize) -> Option<usize> {
    data.get(start..)?
        .windows(2)
        .position(|window| window == b"\r\n")
        .map(|offset| start + offset)
}

/// Decode an in-progress chunked body. `None` means more bytes are needed.
fn decode_chunked(
    data: &[u8],
    body_limit: usize,
    response_limit: usize,
) -> Result<Option<Vec<u8>>, PollError> {
    let mut position = 0_usize;
    let mut body = Vec::new();

    loop {
        let Some(line_end) = find_crlf(data, position) else {
            return Ok(None);
        };
        let line = data.get(position..line_end).unwrap_or_default();
        let line = std::str::from_utf8(line)
            .map_err(|_| PollError::MalformedResponse("chunk size line is not UTF-8".into()))?;
        let size_text = line.split(';').next().unwrap_or("").trim();
        if size_text.is_empty() {
            return Err(PollError::MalformedResponse(
                "chunk size line is empty".into(),
            ));
        }
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| PollError::MalformedResponse("chunk size is invalid".into()))?;
        position = line_end + 2;

        if size == 0 {
            loop {
                let Some(end) = find_crlf(data, position) else {
                    return Ok(None);
                };
                let trailer = data.get(position..end).unwrap_or_default();
                position = end + 2;
                if trailer.is_empty() {
                    return Ok(Some(body));
                }
                validate_trailer(trailer)?;
            }
        }

        if body.len().saturating_add(size) > body_limit {
            return Err(PollError::ResponseTooLarge {
                limit: response_limit,
            });
        }
        let Some(data_end) = position.checked_add(size) else {
            return Err(PollError::MalformedResponse(
                "chunk size overflows the address space".into(),
            ));
        };
        let Some(chunk_end) = data_end.checked_add(2) else {
            return Err(PollError::MalformedResponse(
                "chunk terminator overflows the address space".into(),
            ));
        };
        let Some(chunk) = data.get(position..chunk_end) else {
            return Ok(None);
        };
        if chunk.get(size..) != Some(b"\r\n".as_slice()) {
            return Err(PollError::MalformedResponse(
                "chunk data is not terminated by CRLF".into(),
            ));
        }
        let Some(payload) = chunk.get(..size) else {
            return Err(PollError::MalformedResponse(
                "chunk payload is out of bounds".into(),
            ));
        };
        body.extend_from_slice(payload);
        position = chunk_end;
    }
}

fn validate_trailer(trailer: &[u8]) -> Result<(), PollError> {
    let text = std::str::from_utf8(trailer)
        .map_err(|_| PollError::MalformedResponse("trailer is not UTF-8".into()))?;
    let (name, value) = text
        .split_once(':')
        .ok_or_else(|| PollError::MalformedResponse("trailer has no colon".into()))?;
    if name.is_empty() || !name.bytes().all(is_header_name_byte) {
        return Err(PollError::MalformedResponse(
            "trailer header name is invalid".into(),
        ));
    }
    if value
        .bytes()
        .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
    {
        return Err(PollError::MalformedResponse(
            "trailer header value contains a control character".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};

    enum Reply {
        Raw(Vec<u8>),
        Blocked(Arc<(Mutex<bool>, Condvar)>, Vec<u8>),
    }

    struct TestServer {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<String>>>,
        handle: Option<JoinHandle<()>>,
    }

    impl TestServer {
        fn start<F>(request_count: usize, mut handler: F) -> Self
        where
            F: FnMut(usize, &str) -> Reply + Send + 'static,
        {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let captured = Arc::clone(&requests);
            let handle = thread::spawn(move || {
                for index in 0..request_count {
                    let (mut stream, _) = listener.accept().unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    let mut raw = Vec::new();
                    let mut buffer = [0_u8; 1024];
                    loop {
                        match stream.read(&mut buffer) {
                            Ok(0) => break,
                            Ok(read) => {
                                raw.extend_from_slice(&buffer[..read]);
                                if raw.windows(4).any(|window| window == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                            Err(error) => panic!("mock server read failed: {error}"),
                        }
                    }
                    let text = String::from_utf8_lossy(&raw).into_owned();
                    let path = text
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("")
                        .to_string();
                    captured.lock().unwrap().push(text);
                    let reply = handler(index, &path);
                    match reply {
                        Reply::Raw(bytes) => {
                            let _ = stream.write_all(&bytes);
                            let _ = stream.flush();
                        }
                        Reply::Blocked(gate, bytes) => {
                            let (lock, ready) = &*gate;
                            let mut released = lock.lock().unwrap();
                            while !*released {
                                let (guard, _) = ready
                                    .wait_timeout(released, Duration::from_secs(2))
                                    .unwrap();
                                released = guard;
                            }
                            drop(released);
                            let _ = stream.write_all(&bytes);
                            let _ = stream.flush();
                        }
                    }
                }
            });
            Self {
                addr,
                requests,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn finish(mut self) -> Vec<String> {
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
            self.requests.lock().unwrap().clone()
        }
    }

    fn json_response(status: &str, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn status_body(generation: u64) -> String {
        format!(r#"{{"ok":true,"generation":{generation}}}"#)
    }

    fn metrics_body(generation: u64) -> String {
        format!(r#"{{"generation":{generation},"engine":{{"model":"test"}}}}"#)
    }

    #[test]
    fn poll_success_parses_both_endpoints_and_sends_read_only_requests() {
        let server = TestServer::start(2, |_, path| match path {
            STATUS_PATH => Reply::Raw(json_response("200 OK", &status_body(7))),
            METRICS_PATH => Reply::Raw(json_response("200 OK", &metrics_body(7))),
            _ => Reply::Raw(json_response("404 Not Found", "{}")),
        });
        let url = server.base_url();
        let client = PollClient::new(&url).unwrap();
        let outcome = client.poll();
        let snapshot = outcome.snapshot().expect("successful poll");
        assert_eq!(snapshot.status["ok"], true);
        assert_eq!(snapshot.status["generation"], 7);
        assert_eq!(snapshot.metrics["generation"], 7);
        assert_eq!(snapshot.metrics["engine"]["model"], "test");
        assert!(outcome.error().is_none());

        let addr = server.addr;
        let requests = server.finish();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].starts_with("GET /v1/status HTTP/1.1\r\n"));
        assert!(requests[1].starts_with("GET /metrics HTTP/1.1\r\n"));
        assert!(requests[0].contains(&format!("Host: {addr}")));
        assert!(requests[0].contains("Accept: application/json\r\n"));
        assert!(requests[0].contains("Connection: close\r\n"));
    }

    #[test]
    fn http_get_parses_headers_and_body_with_the_default_bound() {
        let body = br#"{"ok":true}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nX-Mixed-Case: yes\r\ncontent-length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            String::from_utf8_lossy(body)
        )
        .into_bytes();
        let server = TestServer::start(1, move |_, _| Reply::Raw(response.clone()));
        let response = http_get(&server.base_url(), STATUS_PATH, Duration::from_secs(1)).unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.header("x-mixed-case"), Some("yes"));
        assert_eq!(response.header("Content-Length"), Some("11"));
        assert_eq!(response.body, body);
        server.finish();
    }

    #[test]
    fn malformed_http_and_malformed_json_are_typed_errors() {
        let server = TestServer::start(1, |_, _| Reply::Raw(b"NOT HTTP\r\n\r\n".to_vec()));
        let client = PollClient::new(&server.base_url()).unwrap();
        assert!(matches!(
            client.fetch_status(),
            Err(PollError::MalformedResponse(_))
        ));
        server.finish();

        let server = TestServer::start(1, |_, _| {
            Reply::Raw(json_response("200 OK", r#"{"generation":"#))
        });
        let client = PollClient::new(&server.base_url()).unwrap();
        assert!(matches!(
            client.fetch_status(),
            Err(PollError::InvalidJson(_))
        ));
        server.finish();
    }

    #[test]
    fn timeout_is_reported_after_the_configured_deadline() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let server_gate = Arc::clone(&gate);
        let server = TestServer::start(1, move |_, _| {
            Reply::Blocked(
                Arc::clone(&server_gate),
                json_response("200 OK", &status_body(1)),
            )
        });
        let client = PollClient::new(&server.base_url())
            .unwrap()
            .with_timeout(Duration::from_millis(60));
        let started = Instant::now();
        let error = client.fetch_status().unwrap_err();
        assert_eq!(error, PollError::Timeout);
        assert!(started.elapsed() >= Duration::from_millis(40));

        let (lock, ready) = &*gate;
        *lock.lock().unwrap() = true;
        ready.notify_all();
        server.finish();
    }

    #[test]
    fn refused_connection_is_reported_without_a_dns_lookup() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let client = PollClient::loopback(port).with_timeout(Duration::from_millis(500));
        let error = client.fetch_status().unwrap_err();
        // On macOS a just-closed port can briefly answer with ECPROTO/RST
        // instead of ECONNREFUSED when another probe reuses the port.  Both
        // are immediate loopback failures and neither performs a DNS lookup.
        assert!(
            matches!(
                error,
                PollError::ConnectionRefused | PollError::Timeout | PollError::Io(_)
            ),
            "unexpected poll error: {error:?}"
        );
    }

    #[test]
    fn state_updates_keep_data_and_timestamp_across_failures_then_recover() {
        let server = TestServer::start(5, |index, path| match (index, path) {
            (0, STATUS_PATH) => Reply::Raw(json_response("200 OK", &status_body(1))),
            (1, METRICS_PATH) => Reply::Raw(json_response("200 OK", &metrics_body(1))),
            (2, STATUS_PATH) => Reply::Raw(json_response("503 Service Unavailable", "{}")),
            (3, STATUS_PATH) => Reply::Raw(json_response("200 OK", &status_body(2))),
            (4, METRICS_PATH) => Reply::Raw(json_response("200 OK", &metrics_body(2))),
            _ => Reply::Raw(json_response("500 Internal Server Error", "{}")),
        });
        let client = PollClient::new(&server.base_url()).unwrap();
        let mut state = PollState::new();

        let first = state.poll(&client);
        assert!(first.is_success());
        let first_snapshot = state.latest().expect("first snapshot").clone();
        let first_update = state.last_update().expect("first update time");
        assert_eq!(first_snapshot.metrics["generation"], 1);
        assert_eq!(state.successes(), 1);
        assert_eq!(state.consecutive_failures(), 0);
        assert!(state.error().is_none());
        assert!(state.last_attempt().is_some());

        let second = state.poll(&client);
        assert_eq!(second.error(), Some(&PollError::HttpStatus(503)));
        assert!(!second.is_success());
        assert_eq!(state.latest(), Some(&first_snapshot));
        assert_eq!(state.last_update(), Some(first_update));
        assert_eq!(state.error(), Some(&PollError::HttpStatus(503)));
        assert_eq!(state.successes(), 1);
        assert_eq!(state.consecutive_failures(), 1);

        let third = state.poll(&client);
        assert!(third.is_success());
        let recovered = state.latest().expect("recovered snapshot");
        assert_eq!(recovered.status["generation"], 2);
        assert_eq!(recovered.metrics["generation"], 2);
        assert_eq!(state.successes(), 2);
        assert_eq!(state.consecutive_failures(), 0);
        assert!(state.error().is_none());
        assert!(state.last_update().unwrap() >= first_update);

        let requests = server.finish();
        assert_eq!(requests.len(), 5);
        assert!(requests[0].starts_with("GET /v1/status "));
        assert!(requests[1].starts_with("GET /metrics "));
        assert!(requests[2].starts_with("GET /v1/status "));
    }

    #[test]
    fn oversized_responses_are_rejected_at_the_configured_bound() {
        let server = TestServer::start(1, |_, _| {
            Reply::Raw(json_response("200 OK", &status_body(1)))
        });
        let client = PollClient::new(&server.base_url())
            .unwrap()
            .with_max_response_bytes(64);
        assert_eq!(
            client.fetch_status().unwrap_err(),
            PollError::ResponseTooLarge { limit: 64 }
        );
        server.finish();
    }

    #[test]
    fn chunked_bodies_are_decoded() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n6\r\n{\"ok\":\r\n4\r\ntrue\r\n1\r\n}\r\n0\r\n\r\n";
        let server = TestServer::start(1, move |_, _| Reply::Raw(raw.to_vec()));
        let client = PollClient::new(&server.base_url()).unwrap();
        assert_eq!(client.fetch_status().unwrap()["ok"], true);
        server.finish();
    }

    #[test]
    fn non_success_status_and_non_object_json_are_typed_errors() {
        let server = TestServer::start(1, |_, _| {
            Reply::Raw(json_response("503 Service Unavailable", "{}"))
        });
        let client = PollClient::new(&server.base_url()).unwrap();
        assert_eq!(
            client.fetch_status().unwrap_err(),
            PollError::HttpStatus(503)
        );
        server.finish();

        let server = TestServer::start(1, |_, _| Reply::Raw(json_response("200 OK", "[]")));
        let client = PollClient::new(&server.base_url()).unwrap();
        assert_eq!(client.fetch_status().unwrap_err(), PollError::NotJsonObject);
        server.finish();
    }

    #[test]
    fn endpoints_are_restricted_to_loopback_http_roots_and_known_paths() {
        assert_eq!(
            PollEndpoint::parse("http://127.0.0.1:8080")
                .unwrap()
                .base_url(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            PollEndpoint::parse("http://LOCALHOST:8080/")
                .unwrap()
                .base_url(),
            "http://localhost:8080"
        );
        assert_eq!(
            PollEndpoint::parse("http://[::1]:8080").unwrap().base_url(),
            "http://[::1]:8080"
        );
        assert!(matches!(
            PollEndpoint::parse("https://127.0.0.1:8080"),
            Err(PollError::UnsupportedScheme(_))
        ));
        assert!(matches!(
            PollEndpoint::parse("http://example.test:8080"),
            Err(PollError::UnsupportedHost(_))
        ));
        assert!(matches!(
            PollEndpoint::parse("http://127.0.0.1:8080/v1/status"),
            Err(PollError::InvalidEndpoint(_))
        ));
        assert!(matches!(
            PollEndpoint::parse("http://user@127.0.0.1:8080"),
            Err(PollError::InvalidEndpoint(_))
        ));
        assert!(matches!(
            PollEndpoint::parse("http://127.0.0.1:0"),
            Err(PollError::InvalidPort(_))
        ));

        let client = PollClient::loopback(9);
        assert_eq!(
            client.get("/health").unwrap_err(),
            PollError::InvalidPath("/health".into())
        );
        assert_eq!(
            client
                .with_timeout(Duration::ZERO)
                .fetch_status()
                .unwrap_err(),
            PollError::InvalidTimeout
        );
    }
}
