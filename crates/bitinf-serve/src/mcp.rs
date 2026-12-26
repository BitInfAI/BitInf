//! Minimal MCP clients: stdio (newline-delimited JSON-RPC 2.0) and plain-HTTP
//! Streamable HTTP POST (JSON or SSE response). initialize, paginated
//! tools/list, tools/call, timeout/restart and multi-stdio-server registry.
//! HTTPS uses a reqwest blocking worker; cancellation and image caching remain separate follow-ups.

use std::collections::HashMap;
use std::io::Read;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use serde_json::{json, Value};

pub const PROTOCOL: &str = "2025-06-18";

#[derive(Debug)]
pub enum McpError {
    Spawn(String),
    Io(String),
    Protocol(String),
    Timeout(String),
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn(message)
            | Self::Io(message)
            | Self::Protocol(message)
            | Self::Timeout(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for McpError {}

/// One stdio MCP server process with a synchronous request/response loop.
pub struct McpStdioClient {
    child: Child,
    stdin: ChildStdin,
    responses: Receiver<String>,
    next_id: u64,
    timeout: Duration,
    program: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    pub protocol: String,
    pub server_info: Value,
}

impl std::fmt::Debug for McpStdioClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpStdioClient")
            .field("pid", &self.child.id())
            .field("protocol", &self.protocol)
            .finish()
    }
}

impl McpStdioClient {
    pub fn spawn(
        program: &str,
        args: &[String],
        env: &[(String, String)],
    ) -> Result<Self, McpError> {
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        for (key, value) in env {
            command.env(key, value);
        }
        let mut child = command
            .spawn()
            .map_err(|error| McpError::Spawn(format!("could not start {program}: {error}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpError::Spawn("MCP child has no stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Spawn("MCP child has no stdout".to_string()))?;
        let (sender, responses) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if sender.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            responses,
            next_id: 1,
            timeout: Duration::from_secs(30),
            program: program.to_string(),
            args: args.to_vec(),
            env: env.to_vec(),
            protocol: PROTOCOL.to_string(),
            server_info: Value::Null,
        })
    }

    /// Kill and respawn the child with the same command line. Session state is
    /// re-established by a following `initialize`.
    pub fn restart(&mut self) -> Result<(), McpError> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        for (key, value) in &self.env {
            command.env(key, value);
        }
        let mut child = command.spawn().map_err(|error| {
            McpError::Spawn(format!("could not restart {}: {error}", self.program))
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpError::Spawn("MCP child has no stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Spawn("MCP child has no stdout".to_string()))?;
        let (sender, responses) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if sender.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        self.child = child;
        self.stdin = stdin;
        self.responses = responses;
        self.protocol = PROTOCOL.to_string();
        self.server_info = Value::Null;
        Ok(())
    }

    /// Override the request timeout (default 30s).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn write_json(&mut self, value: &Value) -> Result<(), McpError> {
        let line = serde_json::to_string(value)
            .map_err(|error| McpError::Protocol(format!("serialize JSON-RPC: {error}")))?;
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|error| McpError::Io(format!("write MCP request: {error}")))
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        self.write_json(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))?;
        loop {
            let line = match self.responses.recv_timeout(self.timeout) {
                Ok(line) => line,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = self.notify(
                        "notifications/cancelled",
                        json!({"requestId": id, "reason": "timeout"}),
                    );
                    return Err(McpError::Timeout(format!(
                        "MCP {method} timed out after {:?}",
                        self.timeout
                    )));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(McpError::Io(format!(
                        "MCP server closed stdout while waiting for {method}"
                    )));
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let message: Value = serde_json::from_str(trimmed)
                .map_err(|error| McpError::Protocol(format!("invalid JSON-RPC line: {error}")))?;
            if message.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = message.get("error") {
                return Err(McpError::Protocol(format!("MCP {method} error: {error}")));
            }
            return Ok(message.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), McpError> {
        self.write_json(&json!({"jsonrpc":"2.0","method":method,"params":params}))
    }

    /// JSON-RPC `ping` health check.
    pub fn ping(&mut self) -> Result<Value, McpError> {
        self.request("ping", json!({}))
    }

    /// Best-effort cancellation notification for an in-flight request id.
    pub fn cancel_request(&mut self, request_id: u64, reason: &str) -> Result<(), McpError> {
        self.notify(
            "notifications/cancelled",
            json!({"requestId": request_id, "reason": reason}),
        )
    }

    pub fn initialize(&mut self) -> Result<Value, McpError> {
        let result = self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "bitinf", "version": "1"}
            }),
        )?;
        self.protocol = result
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(PROTOCOL)
            .to_string();
        self.server_info = result.get("serverInfo").cloned().unwrap_or(Value::Null);
        self.notify("notifications/initialized", json!({}))?;
        Ok(result)
    }

    /// List all tools, following `nextCursor` up to 100 pages.
    pub fn list_tools(&mut self) -> Result<Vec<Value>, McpError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..100 {
            let params = match &cursor {
                Some(cursor) => json!({"cursor": cursor}),
                None => json!({}),
            };
            let page = self.request("tools/list", params)?;
            if let Some(items) = page.get("tools").and_then(Value::as_array) {
                tools.extend(
                    items
                        .iter()
                        .filter(|tool| tool.get("name").and_then(Value::as_str).is_some())
                        .cloned(),
                );
            }
            cursor = page
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(tools)
    }

    /// Call one remote tool and return the raw `tools/call` result object.
    pub fn call_tool(
        &mut self,
        name: &str,
        arguments: &serde_json::Map<String, Value>,
    ) -> Result<Value, McpError> {
        let params = json!({"name": name, "arguments": Value::Object(arguments.clone())});
        match self.request("tools/call", params.clone()) {
            Ok(result) => Ok(result),
            Err(McpError::Timeout(_)) | Err(McpError::Io(_)) => {
                self.restart()?;
                self.initialize()?;
                self.request("tools/call", params)
            }
            Err(error) => Err(error),
        }
    }

    /// Stop the child process. Dropping the client also kills it.
    pub fn close(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for McpStdioClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Parse `name=program arg1 arg2` into a server name and command line.
/// Split a command line into arguments. Single/double quotes group spaces and
/// backslash escapes the next character; no shell expansion is performed.
fn split_command_line(command: &str) -> Result<Vec<String>, McpError> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut started = false;
    for ch in command.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            started = true;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            started = true;
            continue;
        }
        if let Some(active) = quote {
            if ch == active {
                quote = None;
            } else {
                current.push(ch);
            }
            started = true;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            started = true;
        } else if ch.is_whitespace() {
            if started {
                args.push(std::mem::take(&mut current));
                started = false;
            }
        } else {
            current.push(ch);
            started = true;
        }
    }
    if quote.is_some() {
        return Err(McpError::Protocol(
            "unterminated quote in MCP stdio command".to_string(),
        ));
    }
    if escaped {
        return Err(McpError::Protocol(
            "trailing backslash in MCP stdio command".to_string(),
        ));
    }
    if started {
        args.push(current);
    }
    Ok(args)
}

pub fn parse_stdio_spec(spec: &str) -> Result<(String, String, Vec<String>), McpError> {
    let spec = spec.trim();
    let (name, command) = spec.split_once('=').ok_or_else(|| {
        McpError::Protocol("BITINF_MCP_STDIO must be NAME=PROGRAM [ARGS...]".to_string())
    })?;
    let name = name.trim();
    if name.is_empty() {
        return Err(McpError::Protocol("MCP server name is empty".to_string()));
    }
    let mut parts = split_command_line(command)?;
    if parts.is_empty() {
        return Err(McpError::Protocol("MCP stdio program is empty".to_string()));
    }
    let program = parts.remove(0);
    Ok((name.to_string(), program, parts))
}

/// Split one or more `NAME=PROGRAM [ARGS...]` specs separated by newlines
/// (or `;;`) from an environment/config value.
pub fn parse_env_specs(value: &str) -> Vec<String> {
    value
        .split(['\n', '\r'])
        .flat_map(|line| line.split(";;"))
        .map(str::trim)
        .filter(|spec| !spec.is_empty())
        .map(str::to_string)
        .collect()
}

/// Build one registry from all specs, dispatching each `<server>__<tool>` call
/// to its own stdio client.
pub fn registry_from_specs(specs: &[String]) -> Result<crate::tools::ToolRegistry, McpError> {
    let mut registry = crate::tools::ToolRegistry::new();
    let mut clients: HashMap<String, std::sync::Arc<std::sync::Mutex<McpStdioClient>>> =
        HashMap::new();
    for spec in specs {
        let (name, program, args) = parse_stdio_spec(spec)?;
        if clients.contains_key(&name) {
            return Err(McpError::Protocol(format!(
                "duplicate MCP server name {name:?}"
            )));
        }
        let mut client = McpStdioClient::spawn(&program, &args, &[])?;
        if let Some(millis) = std::env::var("BITINF_MCP_TIMEOUT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|millis| *millis > 0)
        {
            client = client.with_timeout(Duration::from_millis(millis));
        }
        client.initialize()?;
        let tools = client.list_tools()?;
        let server_info = json!({"protocol": client.protocol, "serverInfo": client.server_info});
        let client = std::sync::Arc::new(std::sync::Mutex::new(client));
        for tool in tools {
            let remote_name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let definition = crate::tools::ToolDefinition::from_mcp(remote_name, &tool)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
            registry
                .register_server_tool(&name, definition)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
        }
        registry.set_server_transport(&name, "stdio");
        registry.set_server_info(&name, server_info);
        clients.insert(name, client);
    }
    let clients = std::sync::Arc::new(clients);
    registry.set_handler(Box::new(move |server, tool, arguments| {
        let client = clients
            .get(server)
            .ok_or_else(|| format!("unknown MCP server {server:?}"))?;
        let mut guard = client
            .lock()
            .map_err(|_| "MCP client lock poisoned".to_string())?;
        guard
            .call_tool(tool, arguments)
            .map_err(|error| error.to_string())
    }));
    Ok(registry)
}

/// Build and initialize stdio MCP registries from `BITINF_MCP_STDIO`.
/// Returns `None` when the variable is absent; initialization failures are
/// reported and leave the server running without MCP tools.
pub fn registry_from_env() -> Option<std::sync::Arc<crate::tools::ToolRegistry>> {
    let spec = std::env::var("BITINF_MCP_STDIO").ok()?;
    let specs = parse_env_specs(&spec);
    if specs.is_empty() {
        return None;
    }
    match registry_from_specs(&specs) {
        Ok(registry) => Some(std::sync::Arc::new(registry)),
        Err(error) => {
            eprintln!("bitinf: MCP stdio server unavailable: {error}");
            None
        }
    }
}

/// Create, initialize and list tools for one `NAME=PROGRAM [ARGS...]` spec.
pub fn registry_from_spec(spec: &str) -> Result<crate::tools::ToolRegistry, McpError> {
    registry_from_specs(&[spec.to_string()])
}

fn decode_chunked(body: &str) -> Result<String, McpError> {
    let mut out = String::new();
    let mut rest = body;
    loop {
        let (size_line, after) = rest
            .split_once("\r\n")
            .ok_or_else(|| McpError::Protocol("malformed chunked response".to_string()))?;
        let size = usize::from_str_radix(size_line.trim().split(';').next().unwrap_or(""), 16)
            .map_err(|_| McpError::Protocol(format!("invalid chunk size {size_line:?}")))?;
        rest = after;
        if size == 0 {
            break;
        }
        if rest.len() < size + 2 {
            return Err(McpError::Protocol("truncated chunked response".to_string()));
        }
        out.push_str(&rest[..size]);
        rest = &rest[size + 2..];
    }
    Ok(out)
}

/// Cache up to four raster `image` content blocks returned by an MCP tool as
/// `<sha256>.<ext>` files. Only PNG/JPEG/WebP with a valid magic prefix are
/// written; each returned entry has `url` (`tool-media/<name>`), `mimeType`,
/// and `name` (`tool-image.<ext>`).
pub fn cache_images(result: &Value, directory: &std::path::Path) -> Result<Vec<Value>, String> {
    use base64::Engine as _;
    use sha2::{Digest, Sha256};

    let mut images = Vec::new();
    let Some(blocks) = result.get("content").and_then(Value::as_array) else {
        return Ok(images);
    };
    for block in blocks {
        if images.len() >= 4 {
            break;
        }
        let Some(object) = block.as_object() else {
            continue;
        };
        if object.get("type").and_then(Value::as_str) != Some("image") {
            continue;
        }
        let Some(mime) = object.get("mimeType").and_then(Value::as_str) else {
            continue;
        };
        let (ext, magic) = match mime {
            "image/png" => ("png", &b"\x89PNG\r\n\x1a\n"[..]),
            "image/jpeg" => ("jpg", &b"\xff\xd8\xff"[..]),
            "image/webp" => ("webp", &b"RIFF"[..]),
            _ => continue,
        };
        let Some(encoded) = object.get("data").and_then(Value::as_str) else {
            continue;
        };
        if encoded.len() > 24_000_000 {
            continue;
        }
        let Ok(data) = base64::engine::general_purpose::STANDARD.decode(encoded) else {
            continue;
        };
        if !data.starts_with(magic) || (ext == "webp" && data.get(8..12) != Some(&b"WEBP"[..])) {
            continue;
        }
        std::fs::create_dir_all(directory).map_err(|error| format!("create media dir: {error}"))?;
        let digest = Sha256::digest(&data);
        let hash: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        let name = format!("{hash}.{ext}");
        let target = directory.join(&name);
        if !target.exists() {
            let temporary = directory.join(format!("{name}.{}.tmp", std::process::id()));
            std::fs::write(&temporary, &data)
                .map_err(|error| format!("write media temp: {error}"))?;
            let _ = std::fs::rename(&temporary, &target);
            let _ = std::fs::remove_file(&temporary);
        }
        images.push(json!({
            "url": format!("tool-media/{name}"),
            "mimeType": mime,
            "name": format!("tool-image.{ext}"),
        }));
    }
    Ok(images)
}

/// Minimal Streamable HTTP MCP client (plain http:// endpoints). JSON-RPC POSTs
/// are sent with a session id after initialize; responses may be JSON or SSE.
#[derive(Debug, Clone)]
pub struct McpHttpClient {
    endpoint: String,
    session_id: Option<String>,
    next_id: u64,
    timeout: Duration,
    pub protocol: String,
    pub server_info: Value,
}

impl McpHttpClient {
    pub fn new(endpoint: &str) -> Result<Self, McpError> {
        if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
            return Err(McpError::Protocol(
                "MCP HTTP endpoint must start with http:// or https://".to_string(),
            ));
        }
        Ok(Self {
            endpoint: endpoint.to_string(),
            session_id: None,
            next_id: 1,
            timeout: Duration::from_secs(30),
            protocol: PROTOCOL.to_string(),
            server_info: Value::Null,
        })
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn parse_endpoint(&self) -> Result<(String, String), McpError> {
        let rest = self
            .endpoint
            .strip_prefix("http://")
            .ok_or_else(|| McpError::Protocol("invalid http endpoint".to_string()))?;
        let (authority, path) = match rest.split_once('/') {
            Some((authority, path)) => (authority, format!("/{path}")),
            None => (rest, "/".to_string()),
        };
        if authority.is_empty() {
            return Err(McpError::Protocol("empty MCP HTTP host".to_string()));
        }
        Ok((authority.to_string(), path))
    }

    fn post_https(
        &mut self,
        body: &Value,
        expect_response: bool,
    ) -> Result<Option<Value>, McpError> {
        let endpoint = self.endpoint.clone();
        let session = self.session_id.clone();
        let protocol = self.protocol.clone();
        let timeout = self.timeout;
        let body_text = serde_json::to_string(body)
            .map_err(|error| McpError::Protocol(format!("serialize MCP HTTP body: {error}")))?;
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| -> Result<(u16, Option<String>, String, String), McpError> {
                let client = reqwest::blocking::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|error| McpError::Io(format!("MCP HTTPS client: {error}")))?;
                let mut request = client
                    .post(&endpoint)
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream")
                    .header("Mcp-Protocol-Version", protocol);
                if let Some(session) = session {
                    request = request.header("Mcp-Session-Id", session);
                }
                let response = request
                    .body(body_text)
                    .send()
                    .map_err(|error| McpError::Io(format!("MCP HTTPS request: {error}")))?;
                let status = response.status().as_u16();
                let session = response
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_string);
                let content_type = response
                    .headers()
                    .get("content-type")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let text = response
                    .text()
                    .map_err(|error| McpError::Io(format!("MCP HTTPS response body: {error}")))?;
                Ok((status, session, content_type, text))
            })();
            let _ = sender.send(result);
        });
        let (status, session, content_type, body_text) = receiver
            .recv_timeout(timeout + Duration::from_secs(5))
            .map_err(|_| {
                McpError::Timeout(format!("MCP HTTPS request timed out after {timeout:?}"))
            })??;
        if let Some(session) = session {
            self.session_id = Some(session);
        }
        if status == 202 || (status == 204 && !expect_response) {
            return Ok(None);
        }
        if !(200..300).contains(&status) {
            return Err(McpError::Protocol(format!(
                "MCP HTTPS status {status}: {}",
                body_text.trim()
            )));
        }
        if content_type.contains("text/event-stream") {
            for line in body_text.lines() {
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                if let Ok(value) = serde_json::from_str::<Value>(data) {
                    if value.get("id").is_some() {
                        return Ok(Some(value));
                    }
                }
            }
            return Err(McpError::Protocol(
                "MCP HTTPS SSE response had no JSON-RPC message".to_string(),
            ));
        }
        let value: Value = serde_json::from_str(body_text.trim()).map_err(|error| {
            McpError::Protocol(format!("invalid MCP HTTPS JSON response: {error}"))
        })?;
        if value.get("id").is_some()
            || value.get("result").is_some()
            || value.get("error").is_some()
        {
            Ok(Some(value))
        } else if !expect_response {
            Ok(None)
        } else {
            Err(McpError::Protocol(
                "MCP HTTPS response missing id/result/error".to_string(),
            ))
        }
    }

    fn post(&mut self, body: &Value, expect_response: bool) -> Result<Option<Value>, McpError> {
        if self.endpoint.starts_with("https://") {
            return self.post_https(body, expect_response);
        }
        let (authority, path) = self.parse_endpoint()?;
        let host = authority.split(':').next().unwrap_or(&authority);
        let port = authority
            .rsplit_once(':')
            .and_then(|(_, port)| port.parse::<u16>().ok())
            .unwrap_or(80);
        let address = (host, port)
            .to_socket_addrs()
            .map_err(|error| McpError::Io(format!("resolve MCP HTTP host {authority}: {error}")))?
            .next()
            .ok_or_else(|| McpError::Io(format!("MCP HTTP host {authority} has no address")))?;
        let mut stream = TcpStream::connect_timeout(&address, self.timeout)
            .map_err(|error| McpError::Io(format!("connect MCP HTTP {authority}: {error}")))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));
        let body_text = serde_json::to_string(body)
            .map_err(|error| McpError::Protocol(format!("serialize MCP HTTP body: {error}")))?;
        let mut request = format!(
            "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nMcp-Protocol-Version: {}\r\nConnection: close\r\nContent-Length: {}\r\n",
            self.protocol,
            body_text.len()
        );
        if let Some(session) = &self.session_id {
            request.push_str(&format!("Mcp-Session-Id: {session}\r\n"));
        }
        request.push_str("\r\n");
        stream
            .write_all(request.as_bytes())
            .and_then(|_| stream.write_all(body_text.as_bytes()))
            .and_then(|_| stream.flush())
            .map_err(|error| McpError::Io(format!("write MCP HTTP request: {error}")))?;
        let mut raw = Vec::new();
        let mut chunk = [0u8; 8192];
        let expected_id = body.get("id").and_then(Value::as_u64);
        loop {
            let read = stream
                .read(&mut chunk)
                .map_err(|error| McpError::Io(format!("read MCP HTTP response: {error}")))?;
            if read == 0 {
                break;
            }
            raw.extend_from_slice(&chunk[..read]);
            let Some(head_end) = raw.windows(4).position(|window| window == b"\r\n\r\n") else {
                continue;
            };
            let head = String::from_utf8_lossy(&raw[..head_end]).to_ascii_lowercase();
            if head.contains("text/event-stream") {
                if let Some(id) = expected_id {
                    let body_text = String::from_utf8_lossy(&raw[head_end + 4..]);
                    let ready = body_text.lines().any(|line| {
                        line.trim()
                            .strip_prefix("data:")
                            .and_then(|data| serde_json::from_str::<Value>(data.trim()).ok())
                            .and_then(|value| value.get("id").and_then(Value::as_u64))
                            == Some(id)
                    });
                    if ready {
                        break;
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body_text) = text
            .split_once("\r\n\r\n")
            .ok_or_else(|| McpError::Protocol("malformed MCP HTTP response".to_string()))?;
        let mut lines = head.lines();
        let status = lines
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        let mut content_type = String::new();
        let mut chunked = false;
        for line in lines {
            if let Some((key, value)) = line.split_once(':') {
                let key = key.trim().to_ascii_lowercase();
                if key == "mcp-session-id" {
                    self.session_id = Some(value.trim().to_string());
                } else if key == "content-type" {
                    content_type = value.trim().to_ascii_lowercase();
                } else if key == "transfer-encoding"
                    && value.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                }
            }
        }
        let decoded;
        let body_text = if chunked {
            decoded = decode_chunked(body_text)?;
            decoded.as_str()
        } else {
            body_text
        };
        if status == 202 || (status == 204 && !expect_response) {
            return Ok(None);
        }
        if !(200..300).contains(&status) {
            return Err(McpError::Protocol(format!(
                "MCP HTTP status {status}: {}",
                body_text.trim()
            )));
        }
        if content_type.contains("text/event-stream") {
            for line in body_text.lines() {
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                if let Ok(value) = serde_json::from_str::<Value>(data) {
                    if value.get("id").is_some() {
                        return Ok(Some(value));
                    }
                }
            }
            return Err(McpError::Protocol(
                "MCP SSE response had no JSON-RPC message".to_string(),
            ));
        }
        let value: Value = serde_json::from_str(body_text.trim()).map_err(|error| {
            McpError::Protocol(format!("invalid MCP HTTP JSON response: {error}"))
        })?;
        if value.get("id").is_some()
            || value.get("result").is_some()
            || value.get("error").is_some()
        {
            Ok(Some(value))
        } else if !expect_response {
            Ok(None)
        } else {
            Err(McpError::Protocol(
                "MCP HTTP response missing id/result/error".to_string(),
            ))
        }
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), McpError> {
        self.post(
            &json!({"jsonrpc":"2.0","method":method,"params":params}),
            false,
        )?;
        Ok(())
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, McpError> {
        self.request_with_retry(method, params, true)
    }

    fn request_with_retry(
        &mut self,
        method: &str,
        params: Value,
        retry: bool,
    ) -> Result<Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        let response = self.post(
            &json!({"jsonrpc":"2.0","id":id,"method":method,"params":params.clone()}),
            true,
        );
        let response = match response {
            Ok(Some(response)) => response,
            Ok(None) => {
                return Err(McpError::Protocol(format!(
                    "MCP {method} returned no response"
                )))
            }
            Err(error)
                if retry
                    && self.session_id.is_some()
                    && (error.to_string().contains("404")
                        || error.to_string().to_ascii_lowercase().contains("session")) =>
            {
                self.session_id = None;
                self.initialize()?;
                return self.request_with_retry(method, params, false);
            }
            Err(error) => {
                if matches!(error, McpError::Timeout(_) | McpError::Io(_)) {
                    let _ = self.notify(
                        "notifications/cancelled",
                        json!({"requestId": id, "reason": "timeout"}),
                    );
                }
                return Err(error);
            }
        };
        if let Some(error) = response.get("error") {
            let message = format!("MCP {method} error: {error}");
            if retry
                && self.session_id.is_some()
                && (message.contains("404") || message.to_ascii_lowercase().contains("session"))
            {
                self.session_id = None;
                self.initialize()?;
                return self.request_with_retry(method, params, false);
            }
            return Err(McpError::Protocol(message));
        }
        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    }

    /// JSON-RPC `ping` health check.
    pub fn ping(&mut self) -> Result<Value, McpError> {
        self.request("ping", json!({}))
    }

    /// Best-effort cancellation notification for an in-flight request id.
    pub fn cancel_request(&mut self, request_id: u64, reason: &str) -> Result<(), McpError> {
        self.notify(
            "notifications/cancelled",
            json!({"requestId": request_id, "reason": reason}),
        )
    }

    pub fn initialize(&mut self) -> Result<Value, McpError> {
        let result = self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "bitinf", "version": "1"}
            }),
        )?;
        self.protocol = result
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(PROTOCOL)
            .to_string();
        self.server_info = result.get("serverInfo").cloned().unwrap_or(Value::Null);
        self.notify("notifications/initialized", json!({}))?;
        Ok(result)
    }

    pub fn list_tools(&mut self) -> Result<Vec<Value>, McpError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..100 {
            let params = cursor
                .as_ref()
                .map(|c| json!({"cursor": c}))
                .unwrap_or_else(|| json!({}));
            let page = self.request("tools/list", params)?;
            if let Some(items) = page.get("tools").and_then(Value::as_array) {
                tools.extend(items.iter().cloned());
            }
            cursor = page
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(tools)
    }

    pub fn call_tool(
        &mut self,
        name: &str,
        arguments: &serde_json::Map<String, Value>,
    ) -> Result<Value, McpError> {
        let params = json!({"name": name, "arguments": Value::Object(arguments.clone())});
        match self.request("tools/call", params.clone()) {
            Ok(result) => Ok(result),
            Err(McpError::Timeout(_)) | Err(McpError::Io(_)) => self.request("tools/call", params),
            Err(error) => Err(error),
        }
    }
}

/// Build a registry for one Streamable HTTP MCP endpoint.
pub fn registry_from_http(
    server: &str,
    endpoint: &str,
) -> Result<crate::tools::ToolRegistry, McpError> {
    registry_from_http_specs(&[format!("{server}={endpoint}")])
}

/// Build one registry from multiple `name=http://...` specs, dispatching by
/// server name.
pub fn registry_from_http_specs(specs: &[String]) -> Result<crate::tools::ToolRegistry, McpError> {
    let mut registry = crate::tools::ToolRegistry::new();
    let mut clients: HashMap<String, std::sync::Arc<std::sync::Mutex<McpHttpClient>>> =
        HashMap::new();
    for spec in specs {
        let (name, endpoint) = spec.split_once('=').ok_or_else(|| {
            McpError::Protocol("BITINF_MCP_HTTP entries must be NAME=URL".to_string())
        })?;
        let name = name.trim();
        let endpoint = endpoint.trim();
        if name.is_empty() || endpoint.is_empty() {
            return Err(McpError::Protocol("empty MCP HTTP name or URL".to_string()));
        }
        if clients.contains_key(name) {
            return Err(McpError::Protocol(format!(
                "duplicate MCP HTTP server {name:?}"
            )));
        }
        let mut client = McpHttpClient::new(endpoint)?;
        if let Some(millis) = std::env::var("BITINF_MCP_TIMEOUT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .filter(|millis| *millis > 0)
        {
            client = client.with_timeout(Duration::from_millis(millis));
        }
        client.initialize()?;
        let tools = client.list_tools()?;
        for tool in tools {
            let remote_name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let definition = crate::tools::ToolDefinition::from_mcp(remote_name, &tool)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
            registry
                .register_server_tool(name, definition)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
        }
        registry.set_server_transport(name, "http");
        registry.set_server_info(
            name,
            json!({"protocol": client.protocol, "serverInfo": client.server_info}),
        );
        clients.insert(
            name.to_string(),
            std::sync::Arc::new(std::sync::Mutex::new(client)),
        );
    }
    let clients = std::sync::Arc::new(clients);
    registry.set_handler(Box::new(move |server, tool, arguments| {
        let client = clients
            .get(server)
            .ok_or_else(|| format!("unknown MCP HTTP server {server:?}"))?;
        let mut guard = client
            .lock()
            .map_err(|_| "MCP HTTP client lock poisoned".to_string())?;
        guard
            .call_tool(tool, arguments)
            .map_err(|error| error.to_string())
    }));
    Ok(registry)
}

/// Build an HTTP MCP registry from `BITINF_MCP_HTTP` (`NAME=URL` entries,
/// newline or `;;` separated).
pub fn registry_from_http_env() -> Option<std::sync::Arc<crate::tools::ToolRegistry>> {
    let value = std::env::var("BITINF_MCP_HTTP").ok()?;
    let specs = parse_env_specs(&value);
    if specs.is_empty() {
        return None;
    }
    match registry_from_http_specs(&specs) {
        Ok(registry) => Some(std::sync::Arc::new(registry)),
        Err(error) => {
            eprintln!("bitinf: MCP HTTP server unavailable: {error}");
            None
        }
    }
}

enum CombinedClient {
    Stdio(std::sync::Arc<std::sync::Mutex<McpStdioClient>>),
    Http(std::sync::Arc<std::sync::Mutex<McpHttpClient>>),
}

/// Build one registry combining `BITINF_MCP_STDIO` and `BITINF_MCP_HTTP`.
/// This is the path used by `bitinf serve` so both transports can be active
/// together; entries with the same server name are rejected.
pub fn registry_from_env_all() -> Option<std::sync::Arc<crate::tools::ToolRegistry>> {
    let stdio_specs = std::env::var("BITINF_MCP_STDIO")
        .map(|value| parse_env_specs(&value))
        .unwrap_or_default();
    let http_specs = std::env::var("BITINF_MCP_HTTP")
        .map(|value| parse_env_specs(&value))
        .unwrap_or_default();
    if stdio_specs.is_empty() && http_specs.is_empty() {
        return None;
    }
    match registry_from_combined_specs(&stdio_specs, &http_specs) {
        Ok(registry) => Some(std::sync::Arc::new(registry)),
        Err(error) => {
            eprintln!("bitinf: MCP registry unavailable: {error}");
            None
        }
    }
}

fn registry_from_combined_specs(
    stdio_specs: &[String],
    http_specs: &[String],
) -> Result<crate::tools::ToolRegistry, McpError> {
    let mut registry = crate::tools::ToolRegistry::new();
    let mut clients: HashMap<String, CombinedClient> = HashMap::new();
    let register = |registry: &mut crate::tools::ToolRegistry,
                    server: &str,
                    tools: Vec<Value>|
     -> Result<(), McpError> {
        for tool in tools {
            let remote_name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let definition = crate::tools::ToolDefinition::from_mcp(remote_name, &tool)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
            registry
                .register_server_tool(server, definition)
                .map_err(|error| McpError::Protocol(error.to_string()))?;
        }
        Ok(())
    };
    for spec in stdio_specs {
        let (name, program, args) = parse_stdio_spec(spec)?;
        if clients.contains_key(&name) {
            registry.set_server_transport(&name, "stdio");
            registry.set_server_error(&name, format!("duplicate MCP server {name:?}"));
            continue;
        }
        let setup = (|| -> Result<(McpStdioClient, Vec<Value>), McpError> {
            let mut client = McpStdioClient::spawn(&program, &args, &[])?;
            if let Some(millis) = std::env::var("BITINF_MCP_TIMEOUT_MS")
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .filter(|millis| *millis > 0)
            {
                client = client.with_timeout(Duration::from_millis(millis));
            }
            client.initialize()?;
            let tools = client.list_tools()?;
            Ok((client, tools))
        })();
        match setup {
            Ok((client, tools)) => {
                register(&mut registry, &name, tools)?;
                registry.set_server_transport(&name, "stdio");
                registry.set_server_info(
                    &name,
                    json!({"protocol": client.protocol, "serverInfo": client.server_info}),
                );
                clients.insert(
                    name,
                    CombinedClient::Stdio(std::sync::Arc::new(std::sync::Mutex::new(client))),
                );
            }
            Err(error) => {
                registry.set_server_transport(&name, "stdio");
                registry.set_server_error(&name, error.to_string());
            }
        }
    }
    for spec in http_specs {
        let (name, endpoint) = spec.split_once('=').ok_or_else(|| {
            McpError::Protocol("BITINF_MCP_HTTP entries must be NAME=URL".to_string())
        })?;
        let name = name.trim().to_string();
        let endpoint = endpoint.trim();
        if name.is_empty() || endpoint.is_empty() {
            return Err(McpError::Protocol(format!(
                "invalid MCP HTTP server {name:?}"
            )));
        }
        if clients.contains_key(&name) {
            registry.set_server_transport(&name, "http");
            registry.set_server_error(&name, format!("duplicate MCP server {name:?}"));
            continue;
        }
        let setup = (|| -> Result<(McpHttpClient, Vec<Value>), McpError> {
            let mut client = McpHttpClient::new(endpoint)?;
            if let Some(millis) = std::env::var("BITINF_MCP_TIMEOUT_MS")
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .filter(|millis| *millis > 0)
            {
                client = client.with_timeout(Duration::from_millis(millis));
            }
            client.initialize()?;
            let tools = client.list_tools()?;
            Ok((client, tools))
        })();
        match setup {
            Ok((client, tools)) => {
                register(&mut registry, &name, tools)?;
                registry.set_server_transport(&name, "http");
                registry.set_server_info(
                    &name,
                    json!({"protocol": client.protocol, "serverInfo": client.server_info}),
                );
                clients.insert(
                    name,
                    CombinedClient::Http(std::sync::Arc::new(std::sync::Mutex::new(client))),
                );
            }
            Err(error) => {
                registry.set_server_transport(&name, "http");
                registry.set_server_error(&name, error.to_string());
            }
        }
    }
    let clients = std::sync::Arc::new(clients);
    registry.set_handler(Box::new(move |server, tool, arguments| {
        let client = clients
            .get(server)
            .ok_or_else(|| format!("unknown MCP server {server:?}"))?;
        let result = match client {
            CombinedClient::Stdio(client) => {
                let mut guard = client
                    .lock()
                    .map_err(|_| "MCP stdio lock poisoned".to_string())?;
                guard
                    .call_tool(tool, arguments)
                    .map_err(|error| error.to_string())?
            }
            CombinedClient::Http(client) => {
                let mut guard = client
                    .lock()
                    .map_err(|_| "MCP HTTP lock poisoned".to_string())?;
                guard
                    .call_tool(tool, arguments)
                    .map_err(|error| error.to_string())?
            }
        };
        Ok(result)
    }));
    Ok(registry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python_program() -> Option<&'static str> {
        for candidate in ["python3", "python"] {
            if std::process::Command::new(candidate)
                .arg("--version")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok()
            {
                return Some(candidate);
            }
        }
        None
    }

    #[test]
    fn restarts_a_dead_child() {
        let script = r#"
import json, sys
def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        out({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"fake"}}})
    elif msg.get("method") == "tools/list":
        out({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[{"name":"echo","inputSchema":{"type":"object"}}]}})
"#;
        let mut client =
            McpStdioClient::spawn("python3", &["-c".to_string(), script.to_string()], &[])
                .expect("spawn fake server");
        client.initialize().expect("first initialize");
        let _ = client.child.kill();
        let _ = client.child.wait();
        client.restart().expect("restart after child death");
        client.initialize().expect("initialize after restart");
        assert_eq!(client.list_tools().expect("list after restart").len(), 1);
    }

    #[test]
    fn mixed_stdio_http_registry_builds_both_servers() {
        use std::io::Write as _;
        use std::net::TcpListener;
        let Some(python) = python_program() else {
            return;
        };
        let script_path =
            std::env::temp_dir().join(format!("bitinf-mcp-mixed-{}.py", std::process::id()));
        std::fs::write(
            &script_path,
            r#"
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"stdio-fake"}}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[{"name":"one","inputSchema":{"type":"object"}}]}}), flush=True)
"#,
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buffer = [0u8; 4096];
                let (head_end, length) = loop {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                        let length = head
                            .lines()
                            .find_map(|l| l.strip_prefix("Content-Length: "))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, length);
                    }
                };
                while raw.len() < head_end + length {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[head_end..head_end + length]).unwrap();
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "notifications/initialized" {
                    stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    continue;
                }
                let result = match method {
                    "initialize" => {
                        json!({"protocolVersion":"2025-06-18","serverInfo":{"name":"http-fake"}})
                    }
                    "tools/list" => {
                        json!({"tools":[{"name":"two","inputSchema":{"type":"object"}}]})
                    }
                    _ => json!({}),
                };
                let body_text = json!({"jsonrpc":"2.0","id":body.get("id").cloned().unwrap_or(Value::Null),"result":result}).to_string();
                let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body_text.len(), body_text);
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let specs = vec![format!("local={} \"{}\"", python, script_path.display())];
        let http_specs = vec![format!("remote=http://{address}/mcp")];
        let registry = registry_from_combined_specs(&specs, &http_specs).expect("mixed registry");
        assert!(registry.route("local__one").is_some());
        assert!(registry.route("remote__two").is_some());
        assert_eq!(registry.server_transport("local"), Some("stdio"));
        assert_eq!(registry.server_transport("remote"), Some("http"));
        server.join().unwrap();
        let _ = std::fs::remove_file(&script_path);
    }

    #[test]
    fn combined_registry_keeps_failed_server_error() {
        let registry = registry_from_combined_specs(
            &["broken=/definitely/not-a-real-mcp-program".to_string()],
            &[],
        )
        .expect("combined registry survives a failed server");
        assert!(registry.tools().is_empty());
        assert!(registry.server_errors().contains_key("broken"));
        assert_eq!(registry.server_transport("broken"), Some("stdio"));
    }

    #[test]
    fn request_times_out_when_server_is_silent() {
        let Some(python) = python_program() else {
            return;
        };
        let mut client = McpStdioClient::spawn(
            python,
            &["-c".to_string(), "import time; time.sleep(5)".to_string()],
            &[],
        )
        .expect("spawn silent server")
        .with_timeout(Duration::from_millis(50));
        let error = client
            .initialize()
            .expect_err("silent server must time out");
        assert!(matches!(error, McpError::Timeout(_)), "{error:?}");
    }

    #[test]
    fn parses_quoted_command_arguments() {
        let (name, program, args) =
            parse_stdio_spec("fake=python3 \"/tmp/server with space.py\" --label 'two words'")
                .unwrap();
        assert_eq!(name, "fake");
        assert_eq!(program, "python3");
        assert_eq!(
            args,
            vec!["/tmp/server with space.py", "--label", "two words"]
        );
        assert!(parse_stdio_spec("fake=python3 \"unterminated").is_err());
    }

    #[test]
    fn parses_multiple_server_specs() {
        let specs = parse_env_specs("a=cmd1 arg\nb=cmd2;;c=cmd3 --x\n\n");
        assert_eq!(specs, vec!["a=cmd1 arg", "b=cmd2", "c=cmd3 --x"]);
        assert!(parse_env_specs("  ").is_empty());
    }

    #[test]
    fn accepts_https_endpoint() {
        let client = McpHttpClient::new("https://example.invalid/mcp").unwrap();
        assert!(client.endpoint.starts_with("https://"));
        assert!(McpHttpClient::new("ftp://example.invalid/mcp").is_err());
    }

    #[test]
    fn http_call_tool_retries_once_after_timeout() {
        use std::io::Write as _;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut call_attempts = 0usize;
            for _ in 0..5 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buffer = [0u8; 4096];
                let (head_end, length) = loop {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                        let length = head
                            .lines()
                            .find_map(|l| l.strip_prefix("Content-Length: "))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, length);
                    }
                };
                while raw.len() < head_end + length {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[head_end..head_end + length]).unwrap();
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "notifications/initialized" || method == "notifications/cancelled" {
                    stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    continue;
                }
                if method == "tools/call" {
                    call_attempts += 1;
                    if call_attempts == 1 {
                        std::thread::sleep(std::time::Duration::from_millis(180));
                        continue;
                    }
                }
                let result = match method {
                    "initialize" => {
                        json!({"protocolVersion":"2025-06-18","serverInfo":{"name":"fake"}})
                    }
                    "tools/call" => json!({"content":[{"type":"text","text":"ok"}]}),
                    _ => json!({}),
                };
                let body_text = json!({"jsonrpc":"2.0","id":body.get("id").cloned().unwrap_or(Value::Null),"result":result}).to_string();
                let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body_text.len(), body_text);
                stream.write_all(response.as_bytes()).unwrap();
                if call_attempts >= 2 {
                    break;
                }
            }
        });
        let mut client = McpHttpClient::new(&format!("http://{address}/mcp"))
            .unwrap()
            .with_timeout(std::time::Duration::from_millis(100));
        client.initialize().unwrap();
        let mut args = serde_json::Map::new();
        args.insert("x".to_string(), json!("hi"));
        let result = client
            .call_tool("echo", &args)
            .expect("retry after timeout");
        assert_eq!(
            result.pointer("/content/0/text").and_then(Value::as_str),
            Some("ok")
        );
        server.join().unwrap();
    }

    #[test]
    fn http_client_reinitializes_on_session_error() {
        use std::io::Write as _;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake HTTP");
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut call_attempts = 0usize;
            let mut init_attempts = 0usize;
            for _ in 0..7 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut raw = Vec::new();
                let mut buffer = [0u8; 4096];
                let (head_end, content_length) = loop {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                        let len = head
                            .lines()
                            .find_map(|l| l.strip_prefix("Content-Length: "))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, len);
                    }
                };
                while raw.len() < head_end + content_length {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[head_end..head_end + content_length]).unwrap();
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "notifications/initialized" {
                    let response =
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    stream.write_all(response.as_bytes()).unwrap();
                    continue;
                }
                let (status, response_body, session) = match method {
                    "initialize" => {
                        init_attempts += 1;
                        (200, json!({"jsonrpc":"2.0","id":body["id"],"result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"fake"}}}).to_string(), format!("s{init_attempts}"))
                    }
                    "tools/list" => (200, json!({"jsonrpc":"2.0","id":body["id"],"result":{"tools":[{"name":"echo","inputSchema":{"type":"object"}}]}}).to_string(), String::new()),
                    "tools/call" => {
                        call_attempts += 1;
                        if call_attempts == 1 {
                            (404, "{\"error\":\"session expired\"}".to_string(), String::new())
                        } else {
                            (200, json!({"jsonrpc":"2.0","id":body["id"],"result":{"content":[{"type":"text","text":"ok"}]}}).to_string(), String::new())
                        }
                    }
                    _ => (200, json!({"jsonrpc":"2.0","id":body["id"],"result":{}}).to_string(), String::new()),
                };
                let mut response = format!("HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n", response_body.len());
                if !session.is_empty() {
                    response.push_str(&format!("Mcp-Session-Id: {session}\r\n"));
                }
                response.push_str("\r\n");
                response.push_str(&response_body);
                stream.write_all(response.as_bytes()).unwrap();
                if call_attempts >= 2 {
                    break;
                }
            }
        });
        let mut client = McpHttpClient::new(&format!("http://{address}/mcp")).unwrap();
        client.initialize().unwrap();
        let mut args = serde_json::Map::new();
        args.insert("x".to_string(), json!("hi"));
        let result = client
            .call_tool("echo", &args)
            .expect("call after session reinit");
        assert_eq!(
            result.pointer("/content/0/text").and_then(Value::as_str),
            Some("ok")
        );
        server.join().unwrap();
    }

    #[test]
    fn sse_response_returns_while_connection_stays_open() {
        use std::io::Write as _;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buffer = [0u8; 4096];
            let mut head_end = 0usize;
            let mut length = 0usize;
            loop {
                let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                raw.extend_from_slice(&buffer[..read]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    head_end = pos + 4;
                    let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                    length = head
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    break;
                }
            }
            while raw.len() < head_end + length {
                let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                raw.extend_from_slice(&buffer[..read]);
            }
            let body: Value = serde_json::from_slice(&raw[head_end..head_end + length]).unwrap();
            let id = body.get("id").cloned().unwrap_or(Value::Null);
            let event = format!(
                "data: {{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[]}}}}\n\n"
            );
            let response = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\n\r\n{event}");
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
            std::thread::sleep(std::time::Duration::from_secs(2));
        });
        let mut client = McpHttpClient::new(&format!("http://{address}/mcp")).unwrap();
        client.protocol = "2025-06-18".to_string();
        let started = std::time::Instant::now();
        let result = client.request("tools/list", json!({})).unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(result["tools"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn decodes_chunked_http_bodies() {
        assert_eq!(
            decode_chunked("4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n").unwrap(),
            "Wikipedia"
        );
        assert!(decode_chunked("zz\r\n").is_err());
    }

    #[test]
    fn http_client_initializes_lists_and_calls() {
        use std::io::Write as _;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake MCP HTTP");
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut raw = Vec::new();
                let mut buffer = [0u8; 4096];
                let (head_end, content_length) = loop {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                    if let Some(pos) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_string();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("Content-Length: "))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, length);
                    }
                };
                while raw.len() < head_end + content_length {
                    let read = std::io::Read::read(&mut stream, &mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..read]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[head_end..head_end + content_length]).unwrap();
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "notifications/initialized" {
                    let response =
                        b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    stream.write_all(response).unwrap();
                    continue;
                }
                let result = match method {
                    "initialize" => {
                        json!({"protocolVersion":"2025-06-18","serverInfo":{"name":"http-fake"}})
                    }
                    "tools/list" => {
                        json!({"tools":[{"name":"echo","inputSchema":{"type":"object"}}]})
                    }
                    "tools/call" => json!({"content":[{"type":"text","text":"hi"}]}),
                    _ => json!({}),
                };
                let response_body = json!({"jsonrpc":"2.0","id":body.get("id").cloned().unwrap_or(Value::Null),"result":result}).to_string();
                let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", response_body.len(), response_body);
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let mut client = McpHttpClient::new(&format!("http://{address}/mcp")).unwrap();
        let init = client.initialize().expect("http initialize");
        assert_eq!(
            init.get("protocolVersion").and_then(Value::as_str),
            Some("2025-06-18")
        );
        assert_eq!(client.list_tools().expect("http list").len(), 1);
        let mut args = serde_json::Map::new();
        args.insert("x".to_string(), json!("hi"));
        assert!(client.call_tool("echo", &args).is_ok());
        server.join().unwrap();
    }

    #[test]
    fn parses_stdio_configuration_spec() {
        let (name, program, args) = parse_stdio_spec("fake=python3 -u server.py --flag").unwrap();
        assert_eq!(name, "fake");
        assert_eq!(program, "python3");
        assert_eq!(args, vec!["-u", "server.py", "--flag"]);
        assert!(parse_stdio_spec("missing-equals").is_err());
        assert!(parse_stdio_spec("=command").is_err());
    }

    #[test]
    fn stdio_initialize_list_and_call() {
        let script = r#"
import json, sys
def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg.get("method")
    if method == "initialize":
        out({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"fake"}}})
    elif method == "tools/list":
        out({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[{"name":"echo","description":"e","inputSchema":{"type":"object"}}]}})
    elif method == "tools/call":
        out({"jsonrpc":"2.0","id":msg["id"],"result":{"content":[{"type":"text","text":msg["params"]["arguments"].get("x","")}],"isError":False}})
"#;
        let mut client =
            McpStdioClient::spawn("python3", &["-c".to_string(), script.to_string()], &[])
                .expect("spawn fake MCP server");
        let init = client.initialize().expect("initialize");
        assert_eq!(
            init.get("protocolVersion").and_then(Value::as_str),
            Some("2025-06-18")
        );
        let tools = client.list_tools().expect("list tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].get("name").and_then(Value::as_str), Some("echo"));
        let mut args = serde_json::Map::new();
        args.insert("x".to_string(), json!("hi"));
        let result = client.call_tool("echo", &args).expect("call tool");
        assert_eq!(
            result.pointer("/content/0/text").and_then(Value::as_str),
            Some("hi")
        );
        let client = std::sync::Arc::new(std::sync::Mutex::new(client));
        let registry = registry_from_stdio("fake", client).expect("build MCP registry");
        assert_eq!(registry.definitions().len(), 1);
        assert!(registry.route("fake__echo").is_some());
    }

    #[test]
    fn caches_png_images_by_sha256_and_skips_invalid() {
        use base64::Engine as _;
        let directory =
            std::env::temp_dir().join(format!("bitinf-mcp-media-{}", std::process::id()));
        let png = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n', 1, 2, 3];
        let encoded = base64::engine::general_purpose::STANDARD.encode(png);
        let result = serde_json::json!({"content": [
            {"type":"image","mimeType":"image/png","data":encoded},
            {"type":"image","mimeType":"image/png","data":"not-base64"}
        ]});
        let images = cache_images(&result, &directory).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0]["mimeType"], "image/png");
        assert_eq!(images[0]["name"], "tool-image.png");
        assert!(images[0]["url"]
            .as_str()
            .unwrap()
            .starts_with("tool-media/"));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn caches_jpeg_webp_and_caps_at_four() {
        use base64::Engine as _;
        let directory =
            std::env::temp_dir().join(format!("bitinf-mcp-media2-{}", std::process::id()));
        let jpeg = [0xff, 0xd8, 0xff, 0x00];
        let webp = b"RIFF\x00\x00\x00\x00WEBPxx";
        let mut content = Vec::new();
        for _ in 0..3 {
            content.push(serde_json::json!({"type":"image","mimeType":"image/jpeg","data": base64::engine::general_purpose::STANDARD.encode(jpeg)}));
        }
        for _ in 0..2 {
            content.push(serde_json::json!({"type":"image","mimeType":"image/webp","data": base64::engine::general_purpose::STANDARD.encode(webp)}));
        }
        let result = serde_json::json!({"content": content});
        let images = cache_images(&result, &directory).unwrap();
        assert_eq!(images.len(), 4);
        assert!(images.iter().any(|image| image["mimeType"] == "image/jpeg"));
        assert!(images.iter().any(|image| image["mimeType"] == "image/webp"));
        let _ = std::fs::remove_dir_all(&directory);
    }
}

/// Build a [`ToolRegistry`] from one initialized stdio MCP client. Tools are
/// registered as `<server>__<tool>` and calls are serialized through the
/// client's mutex.
pub fn registry_from_stdio(
    server: &str,
    client: std::sync::Arc<std::sync::Mutex<McpStdioClient>>,
) -> Result<crate::tools::ToolRegistry, McpError> {
    let (tools, protocol, server_info) = {
        let mut guard = client
            .lock()
            .map_err(|_| McpError::Io("MCP client lock poisoned".to_string()))?;
        let _ = guard.initialize()?;
        let tools = guard.list_tools()?;
        (tools, guard.protocol.clone(), guard.server_info.clone())
    };
    let mut registry = crate::tools::ToolRegistry::new();
    for tool in tools {
        let remote_name = tool
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let definition = crate::tools::ToolDefinition::from_mcp(remote_name, &tool)
            .map_err(|error| McpError::Protocol(error.to_string()))?;
        registry
            .register_server_tool(server, definition)
            .map_err(|error| McpError::Protocol(error.to_string()))?;
    }
    registry.set_server_transport(server, "stdio");
    registry.set_server_info(
        server,
        json!({"protocol": protocol, "serverInfo": server_info}),
    );
    let server_owned = server.to_string();
    registry.set_handler(Box::new(move |server_name, tool, arguments| {
        if server_name != server_owned {
            return Err(format!("unknown MCP server {server_name:?}"));
        }
        let mut guard = client
            .lock()
            .map_err(|_| "MCP client lock poisoned".to_string())?;
        guard
            .call_tool(tool, arguments)
            .map_err(|error| error.to_string())
    }));
    Ok(registry)
}
