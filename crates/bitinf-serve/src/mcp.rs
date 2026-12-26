//! Minimal MCP stdio client: newline-delimited JSON-RPC 2.0, initialize,
//! tools/list pagination and tools/call. HTTP transport, retry, cancellation
//! and image caching remain separate follow-ups.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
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
                // Notifications and unrelated responses are ignored.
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

    /// Perform the initialize handshake and the initialized notification.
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
}

/// Build a [`ToolRegistry`] from one initialized stdio MCP client. Tools are
/// registered as `<server>__<tool>` and calls are serialized through the
/// client's mutex.
pub fn registry_from_stdio(
    server: &str,
    client: std::sync::Arc<std::sync::Mutex<McpStdioClient>>,
) -> Result<crate::tools::ToolRegistry, McpError> {
    let _ = client
        .lock()
        .map_err(|_| McpError::Io("MCP client lock poisoned".to_string()))?
        .initialize()?;
    let tools = client
        .lock()
        .map_err(|_| McpError::Io("MCP client lock poisoned".to_string()))?
        .list_tools()?;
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
