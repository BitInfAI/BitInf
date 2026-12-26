//! HTTPS check regression: a local TLS fixture with a test CA proves the
//! Connect `h` path actually posts over HTTPS and validates the response.
//! Requires python3 + openssl + curl; skips cleanly when any is unavailable.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_tui::connect::{run_harness_checks, ConnectInfo};

const HTTPS_SERVER: &str = r#"import http.server, json, ssl, sys
cert, key = sys.argv[1], sys.argv[2]
class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", "replace")
        if "get_weather" in body:
            response = {"choices": [{"message": {"content": None, "tool_calls": [
                {"function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}}]}
        else:
            response = {"choices": [{"message": {"content": "pong"}}]}
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def log_message(self, *args):
        pass
server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain(cert, key)
server.socket = context.wrap_socket(server.socket, server_side=True)
print(server.server_address[1], flush=True)
server.handle_request()
server.handle_request()
server.server_close()
"#;

fn available(command: &str, args: &[&str]) -> bool {
    Command::new(command)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn temp_dir() -> std::path::PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let path =
        std::env::temp_dir().join(format!("bitinf-tui-https-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&path).expect("temp dir");
    path
}

#[cfg(unix)]
#[test]
fn https_harness_check_posts_prompt_and_tool_over_tls() {
    if !available("python3", &["--version"])
        || !available("openssl", &["version"])
        || !available("curl", &["--version"])
    {
        eprintln!("skipping HTTPS check test: python3/openssl/curl unavailable");
        return;
    }
    let directory = temp_dir();
    let cert = directory.join("cert.pem");
    let key = directory.join("key.pem");
    let generated = Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            key.to_str().unwrap(),
            "-out",
            cert.to_str().unwrap(),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run openssl");
    assert!(generated.success(), "generate test certificate");

    let script = directory.join("server.py");
    std::fs::write(&script, HTTPS_SERVER).expect("write TLS fixture");
    let mut child = Command::new("python3")
        .arg(&script)
        .arg(&cert)
        .arg(&key)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start TLS fixture");
    let stdout = child.stdout.take().expect("fixture stdout");
    let mut reader = BufReader::new(stdout);
    let mut port_line = String::new();
    reader.read_line(&mut port_line).expect("read fixture port");
    let port: u16 = port_line.trim().parse().expect("fixture port");
    std::env::set_var("CURL_CA_BUNDLE", &cert);

    let info = ConnectInfo {
        url: format!("https://127.0.0.1:{port}"),
        urls: Vec::new(),
        lan_url: None,
        key: Some("sk-https-check".to_string()),
        model: Some("tls-model".to_string()),
        context: Some(32768),
    };
    let results = run_harness_checks("opencode", &info);
    std::env::remove_var("CURL_CA_BUNDLE");
    let output = child.wait_with_output().expect("wait for TLS fixture");
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        output.status.success(),
        "TLS fixture failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(results.len(), 2);
    assert!(results[0].ok, "{:?}", results[0]);
    assert!(results[1].ok, "{:?}", results[1]);
    assert!(results[1].detail.contains("Paris"));
}
