//! Minimal loopback HTTP client used by the host's chat stream bridge.
//!
//! `bitinf host --chat-upstream http://127.0.0.1:8080` forwards
//! `/api/chat/stream` to a running `bitinf serve` (which may own a real local
//! GGUF engine) and relays its SSE body. Only `http://127.0.0.1:<port>` is
//! accepted, matching the host's loopback-only transport policy.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamResponse {
    pub status: u16,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

fn parse_base(base_url: &str) -> Result<(String, u16), String> {
    let rest = base_url
        .trim_end_matches('/')
        .strip_prefix("http://")
        .ok_or_else(|| "chat upstream must be http://127.0.0.1:<port>".to_owned())?;
    let (host, port) = rest
        .split_once(':')
        .ok_or_else(|| "chat upstream must be http://127.0.0.1:<port>".to_owned())?;
    if host != "127.0.0.1" && host != "localhost" {
        return Err("chat upstream must be http://127.0.0.1:<port>".into());
    }
    if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("chat upstream port is invalid".into());
    }
    let port: u16 = port
        .parse()
        .ok()
        .filter(|port| *port != 0)
        .ok_or_else(|| "chat upstream port is invalid".to_owned())?;
    Ok(("127.0.0.1".into(), port))
}

fn find_header_end(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

fn decode_chunked(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(line_end) = body.windows(2).position(|window| window == b"\r\n") {
        let size_text = String::from_utf8_lossy(&body[..line_end]);
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_text, 16) else {
            break;
        };
        body = &body[line_end + 2..];
        if size == 0 {
            break;
        }
        if body.len() < size + 2 {
            out.extend_from_slice(&body[..body.len().min(size)]);
            break;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
    out
}

/// POST a JSON value to `base_url + path` and return the complete response.
pub fn post_json(
    base_url: &str,
    path: &str,
    payload: &Value,
    timeout: Duration,
) -> Result<UpstreamResponse, String> {
    let (host, port) = parse_base(base_url)?;
    let body = serde_json::to_vec(payload).map_err(|error| error.to_string())?;
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&address, timeout)
        .map_err(|error| format!("connecting to {address}: {error}"))?;
    let _ = stream.set_nodelay(true);
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|error| format!("configuring read timeout: {error}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|error| format!("configuring write timeout: {error}"))?;
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: text/event-stream, application/json\r\nContent-Length: {}\r\nConnection: close\r\nUser-Agent: bitinf-host/{}\r\n\r\n",
        body.len(),
        env!("CARGO_PKG_VERSION")
    );
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(&body))
        .and_then(|_| stream.flush())
        .map_err(|error| format!("writing upstream request: {error}"))?;
    let mut buffer = Vec::new();
    let mut scratch = [0u8; 8192];
    loop {
        let read = stream
            .read(&mut scratch)
            .map_err(|error| format!("reading upstream response: {error}"))?;
        if read == 0 {
            break;
        }
        if buffer.len() + read > MAX_RESPONSE_BYTES {
            return Err("upstream response is too large".into());
        }
        buffer.extend_from_slice(&scratch[..read]);
    }
    let header_end = find_header_end(&buffer)
        .ok_or_else(|| "upstream response has no complete headers".to_owned())?;
    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|text| text.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid upstream status line: {status_line}"))?;
    let mut content_type = None;
    let mut chunked = false;
    let mut content_length = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-type" => content_type = Some(value.trim().to_owned()),
            "transfer-encoding" if value.to_ascii_lowercase().contains("chunked") => chunked = true,
            "content-length" => content_length = value.trim().parse::<usize>().ok(),
            _ => {}
        }
    }
    let raw_body = &buffer[header_end + 4..];
    let mut body = if chunked {
        decode_chunked(raw_body)
    } else if let Some(length) = content_length {
        raw_body[..raw_body.len().min(length)].to_vec()
    } else {
        raw_body.to_vec()
    };
    if body.len() > MAX_RESPONSE_BYTES {
        body.truncate(MAX_RESPONSE_BYTES);
    }
    Ok(UpstreamResponse {
        status,
        content_type,
        body,
    })
}

/// Result of an incremental SSE chat completion.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamOutcome {
    pub status: u16,
    pub content: String,
    pub reasoning: String,
    pub cancelled: bool,
    pub tokens_out: Option<u64>,
    pub finish_reason: Option<String>,
}

fn crlf_pos(bytes: &[u8]) -> Option<usize> {
    bytes.windows(2).position(|window| window == b"\r\n")
}

fn drain_chunked(
    pending: &mut Vec<u8>,
    decoded: &mut Vec<u8>,
    remaining: &mut Option<usize>,
    expect_crlf: &mut bool,
) -> Result<bool, String> {
    loop {
        if remaining.is_none() {
            if *expect_crlf {
                if pending.len() < 2 {
                    break;
                }
                if &pending[..2] != b"\r\n" {
                    return Err("invalid chunk terminator".into());
                }
                pending.drain(..2);
                *expect_crlf = false;
            }
            let Some(position) = crlf_pos(pending) else {
                break;
            };
            let line = String::from_utf8_lossy(&pending[..position]);
            let size_text = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_text, 16)
                .map_err(|_| "invalid chunk size".to_owned())?;
            pending.drain(..position + 2);
            if size == 0 {
                return Ok(true);
            }
            *remaining = Some(size);
        }
        if let Some(rest) = *remaining {
            if rest == 0 {
                *remaining = None;
                *expect_crlf = true;
                continue;
            }
            if pending.is_empty() {
                break;
            }
            let take = rest.min(pending.len());
            decoded.extend_from_slice(&pending[..take]);
            pending.drain(..take);
            let left = rest - take;
            if left == 0 {
                *remaining = None;
                *expect_crlf = true;
            } else {
                *remaining = Some(left);
            }
        }
    }
    Ok(false)
}

fn apply_sse_line(
    line: &[u8],
    content: &mut String,
    reasoning: &mut String,
    tokens_out: &mut Option<u64>,
    finish_reason: &mut Option<String>,
    on_event: &mut dyn FnMut(&str, &str, Option<u64>),
) -> bool {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let Some(data) = line.strip_prefix(b"data:") else {
        return false;
    };
    let data = data.strip_prefix(b" ").unwrap_or(data);
    if data == b"[DONE]" {
        return true;
    }
    let Ok(value) = serde_json::from_slice::<Value>(data) else {
        return false;
    };
    let choice = value.pointer("/choices/0");
    let delta = choice.and_then(|choice| choice.get("delta"));
    let delta_content = delta
        .and_then(|delta| delta.get("content"))
        .and_then(Value::as_str);
    let delta_reasoning = delta
        .and_then(|delta| {
            delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
        })
        .and_then(Value::as_str);
    let message_content = choice
        .and_then(|choice| choice.pointer("/message/content"))
        .and_then(Value::as_str)
        .filter(|_| delta_content.is_none());
    let mut emitted = false;
    if let Some(text) = delta_content.filter(|text| !text.is_empty()) {
        content.push_str(text);
        on_event(text, "", None);
        emitted = true;
    } else if let Some(text) = message_content.filter(|text| !text.is_empty()) {
        content.push_str(text);
        on_event(text, "", None);
        emitted = true;
    }
    if let Some(text) = delta_reasoning.filter(|text| !text.is_empty()) {
        reasoning.push_str(text);
        if !emitted {
            on_event("", text, None);
        }
    }
    if let Some(usage) = value
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
    {
        *tokens_out = Some(usage);
        on_event("", "", Some(usage));
    }
    if let Some(reason) = choice
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Value::as_str)
    {
        *finish_reason = Some(reason.to_owned());
    }
    false
}

/// POST JSON to `/v1/chat/completions` with streaming enabled and consume the
/// upstream SSE incrementally. `on_event(content_delta, reasoning_delta,
/// tokens_out)` runs for each delta. The read timeout is short so `cancel` is
/// observed promptly; dropping the connection cancels the upstream request.
pub fn stream_sse(
    base_url: &str,
    path: &str,
    payload: &Value,
    cancel: &AtomicBool,
    timeout: Duration,
    mut on_event: impl FnMut(&str, &str, Option<u64>),
) -> Result<StreamOutcome, String> {
    let (host, port) = parse_base(base_url)?;
    let body = serde_json::to_vec(payload).map_err(|error| error.to_string())?;
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let deadline = Instant::now() + timeout;
    let mut stream = TcpStream::connect_timeout(&address, timeout.min(Duration::from_secs(5)))
        .map_err(|error| format!("connecting to {address}: {error}"))?;
    let _ = stream.set_nodelay(true);
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .map_err(|error| format!("configuring read timeout: {error}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|error| format!("configuring write timeout: {error}"))?;
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\nUser-Agent: bitinf-host/{}\r\n\r\n",
        body.len(),
        env!("CARGO_PKG_VERSION")
    );
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(&body))
        .and_then(|_| stream.flush())
        .map_err(|error| format!("writing upstream request: {error}"))?;
    let mut buffer = Vec::new();
    let mut scratch = [0u8; 8192];
    let header_end = loop {
        if cancel.load(Ordering::SeqCst) {
            return Ok(StreamOutcome {
                cancelled: true,
                ..StreamOutcome::default()
            });
        }
        if Instant::now() >= deadline {
            return Err("upstream timed out".into());
        }
        if let Some(end) = find_header_end(&buffer) {
            break end;
        }
        if buffer.len() > 1024 * 1024 {
            return Err("upstream headers are too large".into());
        }
        match stream.read(&mut scratch) {
            Ok(0) => return Err("upstream closed before headers".into()),
            Ok(read) => buffer.extend_from_slice(&scratch[..read]),
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.kind() == std::io::ErrorKind::TimedOut => {}
            Err(error) => return Err(format!("reading upstream response: {error}")),
        }
    };
    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|text| text.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid upstream status line: {status_line}"))?;
    let mut chunked = false;
    let mut content_length = None;
    let mut is_sse = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "transfer-encoding" if value.to_ascii_lowercase().contains("chunked") => chunked = true,
            "content-length" => content_length = value.trim().parse::<usize>().ok(),
            "content-type" if value.to_ascii_lowercase().contains("text/event-stream") => {
                is_sse = true
            }
            _ => {}
        }
    }
    let mut pending = buffer[header_end + 4..].to_vec();
    let mut raw_body = Vec::new();
    let mut decoded = Vec::new();
    let mut line_buf: Vec<u8> = Vec::new();
    let mut chunk_remaining = None;
    let mut expect_crlf = false;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tokens_out = None;
    let mut finish_reason = None;
    let mut cancelled = false;
    let mut done = false;
    let mut eof = false;
    while !done {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if Instant::now() >= deadline {
            return Err("upstream timed out".into());
        }
        // Decode whatever is already buffered first.
        if chunked {
            let saw_end = drain_chunked(
                &mut pending,
                &mut decoded,
                &mut chunk_remaining,
                &mut expect_crlf,
            )?;
            if saw_end {
                done = true;
            }
        } else if !pending.is_empty() {
            decoded.append(&mut pending);
            if let Some(length) = content_length {
                if decoded.len() >= length {
                    decoded.truncate(length);
                    done = true;
                }
            }
        }
        if decoded.len() + raw_body.len() > MAX_RESPONSE_BYTES {
            return Err("upstream response is too large".into());
        }
        raw_body.extend_from_slice(&decoded);
        line_buf.append(&mut decoded);
        while let Some(position) = line_buf.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = line_buf.drain(..=position).collect();
            let line = line.strip_suffix(b"\n").unwrap_or(&line);
            if apply_sse_line(
                line,
                &mut content,
                &mut reasoning,
                &mut tokens_out,
                &mut finish_reason,
                &mut on_event,
            ) {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
        if eof {
            break;
        }
        match stream.read(&mut scratch) {
            Ok(0) => {
                eof = true;
            }
            Ok(read) => {
                if pending.len() + read > MAX_RESPONSE_BYTES {
                    return Err("upstream response is too large".into());
                }
                pending.extend_from_slice(&scratch[..read]);
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.kind() == std::io::ErrorKind::TimedOut => {}
            Err(error) => return Err(format!("reading upstream response: {error}")),
        }
    }
    if !line_buf.is_empty() {
        let line = line_buf.clone();
        let _ = apply_sse_line(
            &line,
            &mut content,
            &mut reasoning,
            &mut tokens_out,
            &mut finish_reason,
            &mut on_event,
        );
    }
    if content.is_empty() {
        let _ = is_sse;
        if let Ok(value) = serde_json::from_slice::<Value>(&raw_body) {
            if let Some(text) = value
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                content.push_str(text);
                on_event(text, "", tokens_out);
            }
            if tokens_out.is_none() {
                tokens_out = value
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64);
            }
            if finish_reason.is_none() {
                finish_reason = value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
        }
    }
    Ok(StreamOutcome {
        status,
        content,
        reasoning,
        cancelled,
        tokens_out,
        finish_reason,
    })
}

/// Fetch an `http://` (direct socket) or `https://` (via the system `curl`)
/// URL and return the complete response. Used by the host's update feed and
/// engine-package download paths.
pub fn get_url(url: &str, timeout: Duration) -> Result<UpstreamResponse, String> {
    if url.starts_with("https://") {
        let seconds = timeout.as_secs().max(1).to_string();
        let output = std::process::Command::new("curl")
            .args(["-fsSL", "--max-time", &seconds, url])
            .output()
            .map_err(|error| format!("could not run curl for https URL: {error}"))?;
        if !output.status.success() {
            return Err(format!(
                "fetching {url} failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        if output.stdout.len() > MAX_RESPONSE_BYTES {
            return Err("upstream response is too large".into());
        }
        return Ok(UpstreamResponse {
            status: 200,
            content_type: None,
            body: output.stdout,
        });
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "URL must start with http:// or https://".to_owned())?;
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, "/".to_owned()),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) => (
            host,
            port.parse::<u16>()
                .map_err(|_| "URL port is invalid".to_owned())?,
        ),
        None => (authority, 80u16),
    };
    let addresses: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|error| format!("resolving {host}: {error}"))?
        .collect();
    let mut stream = None;
    for address in addresses {
        if let Ok(candidate) = TcpStream::connect_timeout(&address, timeout) {
            stream = Some(candidate);
            break;
        }
    }
    let mut stream = stream.ok_or_else(|| format!("could not connect to {authority}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|error| format!("configuring read timeout: {error}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|error| format!("configuring write timeout: {error}"))?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nAccept: application/json, application/octet-stream\r\nConnection: close\r\nUser-Agent: bitinf-host/{}\r\n\r\n",
        env!("CARGO_PKG_VERSION")
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("writing GET request: {error}"))?;
    let mut buffer = Vec::new();
    let mut scratch = [0u8; 8192];
    loop {
        let read = stream
            .read(&mut scratch)
            .map_err(|error| format!("reading response: {error}"))?;
        if read == 0 {
            break;
        }
        if buffer.len() + read > MAX_RESPONSE_BYTES {
            return Err("upstream response is too large".into());
        }
        buffer.extend_from_slice(&scratch[..read]);
    }
    let header_end =
        find_header_end(&buffer).ok_or_else(|| "response has no complete headers".to_owned())?;
    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|text| text.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid status line: {status_line}"))?;
    let mut content_type = None;
    let mut chunked = false;
    let mut content_length = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-type" => content_type = Some(value.trim().to_owned()),
            "transfer-encoding" if value.to_ascii_lowercase().contains("chunked") => chunked = true,
            "content-length" => content_length = value.trim().parse::<usize>().ok(),
            _ => {}
        }
    }
    let raw_body = &buffer[header_end + 4..];
    let mut body = if chunked {
        decode_chunked(raw_body)
    } else if let Some(length) = content_length {
        raw_body[..raw_body.len().min(length)].to_vec()
    } else {
        raw_body.to_vec()
    };
    if body.len() > MAX_RESPONSE_BYTES {
        body.truncate(MAX_RESPONSE_BYTES);
    }
    Ok(UpstreamResponse {
        status,
        content_type,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn rejects_non_loopback_bases() {
        assert!(parse_base("http://example.com:8080").is_err());
        assert!(parse_base("https://127.0.0.1:8080").is_err());
        assert!(parse_base("http://127.0.0.1:0").is_err());
        assert_eq!(
            parse_base("http://localhost:8080/").unwrap(),
            ("127.0.0.1".into(), 8080)
        );
    }

    #[test]
    fn posts_json_and_decodes_chunked_sse() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut scratch = [0u8; 1024];
            loop {
                let read = stream.read(&mut scratch).unwrap();
                assert!(read > 0);
                request.extend_from_slice(&scratch[..read]);
                if let Some(end) = find_header_end(&request) {
                    let headers = String::from_utf8_lossy(&request[..end]).to_string();
                    let length = headers
                        .lines()
                        .find_map(|line| line.strip_prefix("Content-Length: "))
                        .and_then(|value| value.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            tx.send(String::from_utf8_lossy(&request).to_string())
                .unwrap();
            let body = "data: {\"a\":1}\n\ndata: [DONE]\n\n";
            let (first, second) = body.split_at(10);
            let mut response = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
            for part in [first, second] {
                response.extend_from_slice(format!("{:x}\r\n{part}\r\n", part.len()).as_bytes());
            }
            response.extend_from_slice(b"0\r\n\r\n");
            stream.write_all(&response).unwrap();
        });
        let response = post_json(
            &format!("http://{address}"),
            "/v1/chat/completions",
            &serde_json::json!({"model": "m", "stream": true}),
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(response.status, 200);
        assert!(response
            .content_type
            .as_deref()
            .unwrap()
            .starts_with("text/event-stream"));
        assert_eq!(
            String::from_utf8(response.body).unwrap(),
            "data: {\"a\":1}\n\ndata: [DONE]\n\n"
        );
        let request = rx.recv().unwrap();
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
        assert!(request.contains("\"stream\":true"));
        handle.join().unwrap();
    }

    #[test]
    fn surfaces_non_200_status_and_json_body() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            // Drain the complete request before replying so closing the socket
            // after the response cannot reset the connection while request
            // bytes are still unread (which races the client's read under load).
            let mut request = Vec::new();
            let mut chunk = [0u8; 512];
            loop {
                let read = stream.read(&mut chunk).unwrap_or(0);
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
                let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                    continue;
                };
                let header_end = end + 4;
                let headers = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length:")?
                            .trim()
                            .parse::<usize>()
                            .ok()
                    })
                    .unwrap_or(0);
                if request.len() >= header_end + content_length {
                    break;
                }
            }
            let body = r#"{"error":{"message":"model not loaded"}}"#;
            let response = format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            let _ = stream.flush();
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        let response = post_json(
            &format!("http://{address}"),
            "/v1/chat/completions",
            &serde_json::json!({}),
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(response.status, 503);
        assert!(String::from_utf8(response.body)
            .unwrap()
            .contains("model not loaded"));
        handle.join().unwrap();
    }
}
