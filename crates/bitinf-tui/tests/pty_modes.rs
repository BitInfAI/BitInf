#![cfg(unix)]

//! Real-PTY smoke regressions for the three run modes.
//!
//! These tests use the platform `python3` pty module when available and skip
//! otherwise. The TUI binary still draws through ratatui; the assertions only
//! require a real PTY startup, key delivery, a visible product frame and a clean
//! exit through the terminal event loop.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bitinf_tui::shell::BRAND;

const PYTHON_PTY: &str = r#"import fcntl, os, pty, select, signal, struct, sys, termios, time
binary, keys, expect, *args = sys.argv[1:]
pid, fd = pty.fork()
if pid == 0:
    os.execv(binary, [binary] + args)
rows = int(os.environ.get("PTY_ROWS", "30"))
cols = int(os.environ.get("PTY_COLS", "100"))
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
out = b""
start = time.monotonic()
sent = False
status = None
while time.monotonic() - start < 10:
    ready, _, _ = select.select([fd], [], [], 0.05)
    if ready:
        try:
            data = os.read(fd, 65536)
        except OSError:
            data = b""
        if data:
            out += data
    if not sent and time.monotonic() - start > 0.9:
        try:
            os.write(fd, keys.encode("utf-8"))
        except OSError:
            pass
        sent = True
    got, state = os.waitpid(pid, os.WNOHANG)
    if got == pid:
        status = state
        break
if status is None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _, status = os.waitpid(pid, 0)
    print("TIMEOUT", flush=True)
    sys.exit(2)
for _ in range(20):
    ready, _, _ = select.select([fd], [], [], 0.05)
    if not ready:
        break
    try:
        data = os.read(fd, 65536)
    except OSError:
        break
    if not data:
        break
    out += data
try:
    os.close(fd)
except OSError:
    pass
text = out.decode("utf-8", "replace")
if not text.strip():
    print("NO_OUTPUT", flush=True)
    sys.exit(3)
if expect and expect not in text:
    print("MISSING_EXPECT " + repr(expect), flush=True)
    sys.exit(4)
if os.WIFEXITED(status):
    code = os.WEXITSTATUS(status)
    print("EXIT %d" % code, flush=True)
    sys.exit(code)
if os.WIFSIGNALED(status):
    print("SIGNAL %d" % os.WTERMSIG(status), flush=True)
    sys.exit(5)
sys.exit(1)
"#;

fn temp_dir(label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "bitinf-tui-pty-{label}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).expect("temp dir");
    path
}

fn python_available() -> bool {
    Command::new("python3")
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

fn run_pty(label: &str, args: &[String], keys: &str, expect: &str) {
    run_pty_sized(label, args, keys, expect, 30, 100);
}

fn run_pty_sized(label: &str, args: &[String], keys: &str, expect: &str, rows: u16, cols: u16) {
    if !python_available() {
        eprintln!("skipping PTY test: python3 is not available");
        return;
    }
    let directory = temp_dir(label);
    let script = directory.join("drive_pty.py");
    std::fs::write(&script, PYTHON_PTY).expect("write pty driver");
    let output = Command::new("python3")
        .arg(&script)
        .arg(env!("CARGO_BIN_EXE_bitinf-tui"))
        .arg(keys)
        .arg(expect)
        .args(args)
        .env("PTY_ROWS", rows.to_string())
        .env("PTY_COLS", cols.to_string())
        .output()
        .expect("run pty driver");
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        output.status.success(),
        "PTY {label} failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn pty_demo_mode_starts_draws_and_quits() {
    run_pty("demo", &["--demo".to_string()], "3??tc1 7q", BRAND);
}

#[test]
fn pty_wide_demo_renders_the_wide_dashboard() {
    run_pty_sized(
        "wide",
        &["--demo".to_string()],
        "4q",
        "STAGES / HOST SPAN",
        44,
        140,
    );
}

#[test]
fn pty_metrics_mode_navigates_filters_and_quits() {
    let directory = temp_dir("metrics");
    let metrics = directory.join("metrics.json");
    std::fs::write(
        &metrics,
        r#"{
  "time": 1700000000.0,
  "engine": {"model": "pty-metrics-model", "max_context": 4096},
  "live": {"state": "idle"},
  "requests": [{"id": "pty-done", "time": 1699999999.0, "finish": "stop",
                "prompt_tokens": 3, "output_tokens": 2, "duration_s": 0.2}]
}"#,
    )
    .expect("write metrics fixture");
    let args = vec![
        "--metrics".to_string(),
        metrics.display().to_string(),
        "--theme".to_string(),
        "dark".to_string(),
        "--color".to_string(),
        "never".to_string(),
    ];
    run_pty("metrics", &args, "3/pty-done\r??tc17q", BRAND);
    let _ = std::fs::remove_dir_all(&directory);
}

fn serve_live_fixture() -> (u16, Arc<AtomicBool>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind live fixture");
    let port = listener.local_addr().expect("fixture address").port();
    listener.set_nonblocking(true).expect("nonblocking fixture");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        while !stop_thread.load(Ordering::SeqCst) {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(_) => break,
            };
            let mut request = Vec::new();
            let mut buffer = [0u8; 1024];
            loop {
                let read = match stream.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(read) => read,
                    Err(_) => break,
                };
                request.extend_from_slice(&buffer[..read]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            let line = String::from_utf8_lossy(&request);
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_secs_f64())
                .unwrap_or(0.0);
            let body = if line.starts_with("GET /v1/status ") {
                r#"{"service":"bitinf","model":"pty-live-model","engine":"stub"}"#.to_string()
            } else if line.starts_with("GET /metrics ") {
                format!(
                    r#"{{"time":{},"engine":{{"model":"pty-live-model","max_context":4096}},"live":{{"state":"idle"}},"requests":[{{"id":"pty-live-done","time":{},"finish":"stop","prompt_tokens":2,"output_tokens":1,"duration_s":0.1}}]}}"#,
                    now,
                    now - 1.0
                )
            } else {
                String::new()
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, stop, handle)
}

#[test]
fn pty_url_mode_polls_a_loopback_fixture_and_quits() {
    let (port, stop, handle) = serve_live_fixture();
    let args = vec!["--url".to_string(), format!("http://127.0.0.1:{port}")];
    run_pty("url", &args, "r3??t7q", BRAND);
    stop.store(true, Ordering::SeqCst);
    handle.join().expect("live fixture thread");
}
