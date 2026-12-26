//! `bitinf launch`: show, plan and validate a saved profile or run config,
//! and start/stop the configured engine as a supervised foreground process.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/launch/cmd.py` (launch plans and
//! saved presets), `legacy_cli/cli.py::_launch_plan` and `serve/server.py`'s
//! `legacyEngine`. `show`/`plan`/`validate` resolve the profile/run config
//! offline. `start` resolves the run config through
//! `bitinf_engine::launch::engine_launch_from_json`, spawns
//! `[exe, --serve, *args]` under `bitinf_engine::supervisor::Supervisor`, waits
//! for READY, writes a small state record, and stops the child gracefully with
//! STOP+QUIT (after `--wait`, on Ctrl-C, or when the child exits). `stop`
//! signals the recorded child from a state file (SIGTERM/taskkill; a graceful
//! STOP+QUIT needs the owning `start` process). No HTTP server or browser is
//! started.

use std::fs;
use std::net::ToSocketAddrs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::feed_fetch::sha256_hex;
use bitinf_engine::launch::engine_launch_from_json;
use bitinf_engine::supervisor::{ExitInfo, Supervisor, SupervisorTimeouts};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, resolve_profile_or_config, CmdError, CmdResult, OutputFormat};
use crate::downloads_cmd::state_base;

#[derive(Debug, Args)]
#[command(about = "Show, plan, validate or start/stop a configured engine")]
#[command(
    after_help = "show/plan/validate are offline. start runs the configured engine under the ported supervisor (READY handshake, STOP+QUIT). start --detach launches a background `bitinf serve` HTTP server for the config, waits for the port to accept connections, records its pid/url, and stop kills that server and removes the state. The foreground start does not start an HTTP server or browser."
)]
pub struct LaunchArgs {
    #[command(subcommand)]
    command: LaunchCommand,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum LaunchCommand {
    /// Show the resolved launch settings
    Show {
        /// Saved profile name or explicit run-config JSON path
        target: String,
    },
    /// Show what a start would use (plan only; nothing runs)
    Plan {
        /// Saved profile name or explicit run-config JSON path
        target: String,
    },
    /// Validate the profile and its run config
    Validate {
        /// Saved profile name or explicit run-config JSON path
        target: String,
    },
    /// Start the configured engine under the supervisor and wait for READY
    Start {
        /// Saved profile name or explicit run-config JSON path
        target: String,
        /// Stop the engine after this many seconds (default: run until Ctrl-C or the child exits)
        #[arg(long, value_name = "SECONDS")]
        wait: Option<f64>,
        /// READY handshake timeout in seconds
        #[arg(long, value_name = "SECONDS", default_value_t = 30.0)]
        start_timeout: f64,
        /// Start in a detached background process (returns after READY; use `launch stop` to stop)
        #[arg(long)]
        detach: bool,
        /// Host for the detached HTTP server (default 127.0.0.1)
        #[arg(long, default_value = "127.0.0.1", value_name = "ADDR")]
        host: String,
        /// Port for the detached HTTP server (default: the run config's port, else 8080)
        #[arg(long, value_name = "N")]
        port: Option<u16>,
    },
    /// Stop an engine recorded by a running `launch start` (SIGTERM/taskkill via its state file)
    Stop {
        /// Saved profile name or run-config JSON path used at start
        target: String,
    },
}

pub(crate) fn launch_state_dir(platform: &Platform) -> PathBuf {
    state_base(platform).join("launch")
}

pub(crate) fn launch_state_path(platform: &Platform, target: &str) -> PathBuf {
    let digest = sha256_hex(target.as_bytes());
    let short: String = digest.chars().take(16).collect();
    launch_state_dir(platform).join(format!("{short}.json"))
}

fn write_launch_state(
    platform: &Platform,
    target: &str,
    pid: Option<u32>,
    program: &str,
    config: &Path,
    context: u32,
) -> CmdResult<PathBuf> {
    let path = launch_state_path(platform, target);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            CmdError::data(format!(
                "could not create launch state folder {}: {error}",
                parent.display()
            ))
        })?;
    }
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let digest = sha256_hex(format!("{target}:{pid:?}:{context}").as_bytes());
    let owner_id: String = digest.chars().take(16).collect();
    let instance_id = format!("inst-{}", pid.unwrap_or(0));
    let value = json!({
        "schema_version": 1,
        "kind": "launch_state",
        "target": target,
        "pid": pid,
        "program": program,
        "config": config.to_string_lossy(),
        "ready_context": context,
        "owner_id": owner_id,
        "instance_id": instance_id,
        "started_at": started,
    });
    let text = serde_json::to_string_pretty(&value)
        .map_err(|error| CmdError::new(2, format!("could not encode launch state: {error}")))?;
    fs::write(&path, format!("{text}\n")).map_err(|error| {
        CmdError::data(format!(
            "could not write launch state {}: {error}",
            path.display()
        ))
    })?;
    Ok(path)
}

fn exit_json(exit: &ExitInfo) -> Value {
    json!({
        "exit_code": exit.exit_code,
        "signal": exit.signal,
        "description": exit.description,
        "success": exit.success(),
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_start(
    platform: &Platform,
    target: &str,
    wait_seconds: Option<f64>,
    start_timeout: f64,
    detach: bool,
    host: &str,
    port: Option<u16>,
    output: OutputFormat,
) -> CmdResult<String> {
    if detach {
        if wait_seconds.is_some() {
            return Err(CmdError::input(
                "--detach starts a background server; it cannot be combined with --wait",
            ));
        }
        if !start_timeout.is_finite() || start_timeout <= 0.0 {
            return Err(CmdError::input(
                "--start-timeout must be a positive number of seconds",
            ));
        }
        let value = start_detached_engine(platform, target, start_timeout, host, port)?;
        return match output {
            OutputFormat::Human => Ok(format!(
                "started {} in the background at {} (pid {}, state {})",
                value["program"].as_str().unwrap_or(target),
                value["url"].as_str().unwrap_or(""),
                value["pid"]
                    .as_u64()
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "?".into()),
                value["state_file"].as_str().unwrap_or("")
            )),
            OutputFormat::Json => serde_json::to_string(&value)
                .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
        };
    }
    if let Some(wait) = wait_seconds {
        if !wait.is_finite() || wait < 0.0 {
            return Err(CmdError::input(
                "--wait must be a non-negative number of seconds",
            ));
        }
    }
    if !start_timeout.is_finite() || start_timeout <= 0.0 {
        return Err(CmdError::input(
            "--start-timeout must be a positive number of seconds",
        ));
    }
    let resolved = resolve_profile_or_config(platform, target)?;
    let config_path = resolved.source_config.clone();
    let text = fs::read_to_string(&config_path).map_err(|error| {
        CmdError::data(format!(
            "could not read run config {}: {error}",
            config_path.display()
        ))
    })?;
    let config_dir = config_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let launch = engine_launch_from_json(&text, config_dir)
        .map_err(|error| CmdError::input(format!("invalid engine run config: {error}")))?;
    let timeouts = SupervisorTimeouts {
        start: Duration::from_secs_f64(start_timeout),
        ..Default::default()
    };
    let state_path = launch_state_path(platform, target);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| CmdError::new(2, format!("could not start async runtime: {error}")))?;
    let started = runtime.block_on(async {
        let supervisor = Supervisor::start_launch(launch, timeouts)
            .await
            .map_err(|error| CmdError::data(format!("engine {target} did not start: {error}")))?;
        let ready = supervisor.ready().clone();
        let pid = supervisor.pid();
        let program = supervisor.program().to_string();
        write_launch_state(platform, target, pid, &program, &config_path, ready.context)?;
        let exit = if let Some(wait) = wait_seconds {
            if wait > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(wait)).await;
            }
            supervisor.stop().await.map_err(|error| {
                CmdError::data(format!("could not stop engine {target}: {error}"))
            })?
        } else {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    supervisor.stop().await.map_err(|error| {
                        CmdError::data(format!("could not stop engine {target}: {error}"))
                    })?
                }
                exit = supervisor.wait_for_exit(Duration::from_secs(365 * 24 * 3600)) => {
                    match exit {
                        Some(exit) => exit,
                        None => supervisor.stop().await.map_err(|error| {
                            CmdError::data(format!("could not stop engine {target}: {error}"))
                        })?,
                    }
                }
            }
        };
        Ok::<_, CmdError>((ready, pid, program, exit))
    });
    let _ = fs::remove_file(&state_path);
    let (ready, pid, program, exit) = started?;
    let value = json!({
        "schema_version": 1,
        "ok": true,
        "kind": "launch_start",
        "target": target,
        "pid": pid,
        "program": program,
        "ready": {
            "context": ready.context,
            "can_stop": ready.can_stop,
            "can_hold": ready.can_hold,
            "can_hold_batch": ready.can_hold_batch,
        },
        "state": "stopped",
        "exit": exit_json(&exit),
        "config": config_path.to_string_lossy(),
        "state_file": state_path.to_string_lossy(),
        "note": "foreground supervised run; the state file was removed after stop",
    });
    match output {
        OutputFormat::Human => Ok(format!(
            "started {program} (pid {}, READY context {})\nstopped: {}",
            pid.map(|id| id.to_string()).unwrap_or_else(|| "?".into()),
            ready.context,
            exit.description
        )),
        OutputFormat::Json => serde_json::to_string(&value)
            .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
    }
}

pub(crate) fn pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .map(|output| String::from_utf8_lossy(&output.stdout).contains(&pid.to_string()))
            .unwrap_or(false)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn signal_terminate(pid: u32) -> Result<(), String> {
    #[cfg(unix)]
    {
        let status = Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status()
            .map_err(|error| format!("could not run kill: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("kill -TERM {pid} returned {status}"))
        }
    }
    #[cfg(windows)]
    {
        let status = Command::new("taskkill")
            .args(["/PID", &pid.to_string()])
            .status()
            .map_err(|error| format!("could not run taskkill: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("taskkill /PID {pid} returned {status}"))
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        Err("signalling a process is not supported on this platform".to_string())
    }
}

/// Start a detached `bitinf serve` HTTP server for the profile/run config,
/// wait for its TCP port to accept connections, then write the launch state
/// (pid of the server) and return. Used by `launch start --detach` and by
/// `ops run runtime.restart`.
pub(crate) fn start_detached_engine(
    platform: &Platform,
    target: &str,
    start_timeout: f64,
    host: &str,
    port: Option<u16>,
) -> CmdResult<Value> {
    let state_path = launch_state_path(platform, target);
    if state_path.exists() {
        if let Ok((state, _)) = crate::a5_common::read_json_file(&state_path, "launch state") {
            if let Some(pid) = state
                .get("pid")
                .and_then(Value::as_u64)
                .and_then(|p| u32::try_from(p).ok())
            {
                if pid_alive(pid) {
                    return Err(CmdError::data(format!(
                        "a launch for {target} is already running (pid {pid}); stop it first"
                    )));
                }
            }
        }
        let _ = fs::remove_file(&state_path);
    }
    let resolved = resolve_profile_or_config(platform, target)?;
    let config_path = resolved.source_config.clone();
    let run_value = resolved.run.to_value();
    let configured_port = run_value
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok());
    let port = port.or(configured_port).unwrap_or(8080);
    if port == 0 {
        return Err(CmdError::input("--port must be in 1..65535"));
    }
    let tokenizer_raw = run_value
        .get("tokenizer")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| CmdError::input("run config has no tokenizer path for serving"))?;
    let tokenizer_path = Path::new(tokenizer_raw);
    let tokenizer_dir = if tokenizer_path.is_absolute() {
        tokenizer_path.to_path_buf()
    } else {
        config_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(tokenizer_path)
    };
    if !tokenizer_dir.is_dir() {
        return Err(CmdError::data(format!(
            "tokenizer directory {} does not exist (serve needs it)",
            tokenizer_dir.display()
        )));
    }
    let exe = std::env::current_exe().map_err(|error| {
        CmdError::data(format!("could not locate the bitinf executable: {error}"))
    })?;
    let logs = launch_state_dir(platform).join("logs");
    fs::create_dir_all(&logs)
        .map_err(|error| CmdError::data(format!("could not create {}: {error}", logs.display())))?;
    let digest = sha256_hex(target.as_bytes());
    let log_name: String = digest.chars().take(16).collect();
    let log_path = logs.join(format!("{log_name}.log"));
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|error| {
            CmdError::data(format!("could not open {}: {error}", log_path.display()))
        })?;
    let log_err = log
        .try_clone()
        .map_err(|error| CmdError::data(format!("could not clone launch log handle: {error}")))?;
    let mut child = Command::new(exe)
        .arg("serve")
        .arg("--config")
        .arg(&config_path)
        .arg("--tokenizer-dir")
        .arg(&tokenizer_dir)
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err)
        .spawn()
        .map_err(|error| CmdError::data(format!("could not spawn detached serve: {error}")))?;
    let pid = child.id();
    let deadline = std::time::Instant::now() + Duration::from_secs_f64(start_timeout + 2.0);
    let host_probe = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    loop {
        if std::net::TcpStream::connect_timeout(
            &(host_probe, port)
                .to_socket_addrs()
                .ok()
                .and_then(|mut addresses| addresses.next())
                .unwrap_or_else(|| std::net::SocketAddr::from(([127, 0, 0, 1], port))),
            Duration::from_millis(200),
        )
        .is_ok()
        {
            let url_host = if host == "0.0.0.0" || host == "::" {
                "127.0.0.1"
            } else {
                host
            };
            let started = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_secs())
                .unwrap_or(0);
            let digest = sha256_hex(format!("{target}:{pid}").as_bytes());
            let owner_id: String = digest.chars().take(16).collect();
            let value = json!({
                "schema_version": 1,
                "kind": "launch_state",
                "target": target,
                "pid": pid,
                "program": "bitinf serve",
                "config": config_path.to_string_lossy(),
                "tokenizer": tokenizer_dir.to_string_lossy(),
                "host": host,
                "port": port,
                "url": format!("http://{url_host}:{port}"),
                "owner_id": owner_id,
                "instance_id": format!("inst-{pid}"),
                "started_at": started,
            });
            let mut text = serde_json::to_string_pretty(&value).map_err(|error| {
                CmdError::new(2, format!("could not encode launch state: {error}"))
            })?;
            text.push('\n');
            fs::write(&state_path, text).map_err(|error| {
                CmdError::data(format!("could not write {}: {error}", state_path.display()))
            })?;
            return Ok(json!({
                "schema_version": 1,
                "ok": true,
                "kind": "launch_start",
                "target": target,
                "detached": true,
                "serve": true,
                "pid": pid,
                "program": "bitinf serve",
                "host": host,
                "port": port,
                "url": format!("http://{url_host}:{port}"),
                "ready": {"context": Value::Null, "http": true},
                "state": "running",
                "state_file": state_path.to_string_lossy(),
                "log": log_path.to_string_lossy(),
                "note": "background `bitinf serve` HTTP server; use `bitinf launch stop <target>` to stop",
            }));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let tail = fs::read_to_string(&log_path).unwrap_or_default();
                let tail: String = tail
                    .chars()
                    .rev()
                    .take(600)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                return Err(CmdError::data(format!(
                    "detached serve exited before binding {host}:{port} ({status}): {tail}"
                )));
            }
            Ok(None) => {}
            Err(error) => {
                return Err(CmdError::data(format!(
                    "could not check detached serve: {error}"
                )))
            }
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(CmdError::data(format!(
                "detached serve for {target} did not bind {host}:{port} within {start_timeout}s (log: {})",
                log_path.display()
            )));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Stop the engine process recorded for `target` and remove its state file.
pub(crate) fn stop_recorded_launch(platform: &Platform, target: &str) -> CmdResult<Value> {
    stop_recorded_launch_with_wait(platform, target, None)
}

pub(crate) fn stop_recorded_launch_with_wait(
    platform: &Platform,
    target: &str,
    wait_override: Option<f64>,
) -> CmdResult<Value> {
    let state_path = launch_state_path(platform, target);
    let (state, _) =
        crate::a5_common::read_json_file(&state_path, "launch state").map_err(|error| {
            CmdError::data(format!(
                "no recorded launch for {target} (state file {} is missing or unreadable: {})",
                state_path.display(),
                error.message
            ))
        })?;
    if state.get("target").and_then(Value::as_str) != Some(target) {
        return Err(CmdError::data(format!(
            "launch state {} does not belong to target {target}",
            state_path.display()
        )));
    }
    let pid = state
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| CmdError::data("launch state has no valid pid"))?;
    if !pid_alive(pid) {
        let _ = fs::remove_file(&state_path);
        return Err(CmdError::data(format!(
            "recorded engine process {pid} for {target} is not running; removed stale state"
        )));
    }
    signal_terminate(pid).map_err(CmdError::data)?;
    let wait_seconds = wait_override
        .filter(|value| value.is_finite() && *value > 0.0)
        .or_else(|| state.get("shutdown_timeout").and_then(Value::as_f64))
        .unwrap_or(5.0)
        .clamp(0.1, 300.0);
    let deadline = std::time::Instant::now() + Duration::from_secs_f64(wait_seconds);
    while pid_alive(pid) {
        if std::time::Instant::now() >= deadline {
            return Err(CmdError::data(format!(
                "engine process {pid} for {target} did not exit within {wait_seconds:.1}s after SIGTERM"
            )));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = fs::remove_file(&state_path);
    Ok(json!({
        "stopped": true,
        "pid": pid,
        "target": target,
        "state_file": state_path.to_string_lossy(),
    }))
}

fn launch_stop(platform: &Platform, target: &str, output: OutputFormat) -> CmdResult<String> {
    let stopped = stop_recorded_launch(platform, target)?;
    let pid = stopped["pid"].as_u64().unwrap_or(0);
    let value = json!({
        "schema_version": 1,
        "ok": true,
        "kind": "launch_stop",
        "target": target,
        "pid": pid,
        "stopped": true,
        "state_file": stopped["state_file"],
        "note": "sent SIGTERM/taskkill to the recorded engine process; STOP+QUIT needs the owning start process",
    });
    match output {
        OutputFormat::Human => Ok(format!("stopped engine {target} (pid {pid})")),
        OutputFormat::Json => serde_json::to_string(&value)
            .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
    }
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .filter(|value| !value.starts_with("--"))
        .map(String::as_str)
}

fn port_of(run: &Value, args: &[String]) -> CmdResult<Option<u16>> {
    if let Some(port) = run.get("port") {
        if !port.is_null() {
            let value = port
                .as_i64()
                .ok_or_else(|| CmdError::input("run config port must be an integer"))?;
            if !(0..=65535).contains(&value) {
                return Err(CmdError::input("run config port must be in 0..65535"));
            }
            return Ok(Some(value as u16));
        }
    }
    match flag_value(args, "--port") {
        Some(raw) => raw
            .parse::<u16>()
            .map(Some)
            .map_err(|_| CmdError::input(format!("invalid --port value {raw:?}"))),
        None => Ok(None),
    }
}

fn summary(platform: &Platform, target: &str) -> CmdResult<(Value, String)> {
    let resolved = resolve_profile_or_config(platform, target)?;
    let run = resolved.run.to_value();
    let object = run.as_object().cloned().unwrap_or_default();
    let args: Vec<String> = object
        .get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let port = port_of(&run, &args)?;
    let payload = json!({
        "schema_version": 1,
        "ok": true,
        "kind": "launch_plan",
        "target": target,
        "profile": resolved.profile_id,
        "profile_revision": resolved.profile_revision,
        "profile_path": resolved.profile_path.as_ref().map(|p| p.to_string_lossy()),
        "run_config": resolved.source_config.to_string_lossy(),
        "model_name": run.get("model_name").cloned().unwrap_or(Value::Null),
        "backend": run.get("backend").cloned().unwrap_or(Value::Null),
        "exe": run.get("exe").cloned().unwrap_or(Value::Null),
        "tokenizer": run.get("tokenizer").cloned().unwrap_or(Value::Null),
        "args": args,
        "port": port,
        "split_engine": run.get("split_engine").cloned().unwrap_or(Value::Null),
        "drafting": run.get("drafting").cloned().unwrap_or(Value::Null),
        "context": flag_value(&args, "--max-context").and_then(|v| v.parse::<i64>().ok()),
        "kv": flag_value(&args, "--kv"),
        "gpu": run.get("gpu").cloned().unwrap_or(Value::Null),
        "replicas": run.get("replicas").cloned().unwrap_or(Value::Null),
        "executed": false,
        "note": "plan only: no process, server or browser is started",
    });
    let mut lines = vec![
        format!("target      {target}"),
        format!(
            "model       {}",
            run.get("model_name")
                .and_then(Value::as_str)
                .unwrap_or("(none)")
        ),
        format!(
            "backend     {}",
            run.get("backend")
                .and_then(Value::as_str)
                .unwrap_or("(none)")
        ),
        format!("run config  {}", resolved.source_config.display()),
        format!(
            "profile     {}",
            resolved
                .profile_id
                .as_deref()
                .unwrap_or("(explicit run config)")
        ),
        format!(
            "port        {}",
            port.map(|p| p.to_string())
                .unwrap_or_else(|| "(default 8080)".into())
        ),
        format!(
            "args        {}",
            if args.is_empty() {
                "(none)".into()
            } else {
                args.join(" ")
            }
        ),
    ];
    if let Some(context) = payload["context"].as_i64() {
        lines.push(format!("context     {context}"));
    }
    if let Some(kv) = payload["kv"].as_str() {
        lines.push(format!("kv          {kv}"));
    }
    lines.push("action      plan only; nothing started".to_string());
    Ok((payload, lines.join("\n")))
}

fn execute(
    platform: &Platform,
    args: LaunchArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        if let LaunchCommand::Start {
            target,
            wait,
            start_timeout,
            detach,
            host,
            port,
        } = &args.command
        {
            return launch_start(
                platform,
                target,
                *wait,
                *start_timeout,
                *detach,
                host,
                *port,
                output,
            );
        }
        if let LaunchCommand::Stop { target } = &args.command {
            return launch_stop(platform, target, output);
        }
        let cloned = match &args.command {
            LaunchCommand::Show { target }
            | LaunchCommand::Plan { target }
            | LaunchCommand::Validate { target } => target.clone(),
            LaunchCommand::Start { .. } | LaunchCommand::Stop { .. } => {
                unreachable!("handled above")
            }
        };
        let (mut payload, mut human) = summary(platform, &cloned)?;
        match args.command {
            LaunchCommand::Show { .. } => {}
            LaunchCommand::Plan { .. } => {
                payload["kind"] = json!("launch_plan");
                human = format!("{human}\nplan        not started (offline plan)");
            }
            LaunchCommand::Validate { .. } => {
                payload["kind"] = json!("launch_validation");
                payload["valid"] = json!(true);
                human = format!(
                    "{}: valid launch config (model {}, backend {}, port {})",
                    cloned,
                    payload["model_name"].as_str().unwrap_or("(none)"),
                    payload["backend"].as_str().unwrap_or("(none)"),
                    payload["port"]
                        .as_u64()
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "(default 8080)".into())
                );
            }
            LaunchCommand::Start { .. } | LaunchCommand::Stop { .. } => {
                unreachable!("handled above")
            }
        }
        if args_level_has_args(&args.command) && !Path::new(&cloned).exists() {
            return Err(CmdError::data(format!(
                "run config or profile {cloned} does not exist"
            )));
        }
        match output {
            OutputFormat::Human => Ok(human),
            OutputFormat::Json => serde_json::to_string(&payload)
                .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

fn args_level_has_args(_command: &LaunchCommand) -> bool {
    false
}

pub fn run(args: LaunchArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(execute(&platform, args, &mut out, &mut err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::fs;

    fn platform(home: &Path) -> Platform {
        Platform::new(false, home, EnvMap::new())
    }

    fn run_on(platform: &Platform, args: LaunchArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn write_config(root: &Path) -> std::path::PathBuf {
        fs::create_dir_all(root).unwrap();
        let path = root.join("run.json");
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "exe": "/opt/engine", "tokenizer": "/opt/tok", "model_name": "Demo",
                "backend": "cpu", "port": 9090,
                "args": ["--max-context", "65536", "--kv", "q4_0"]
            }))
            .unwrap(),
        )
        .unwrap();
        path
    }

    #[test]
    fn show_resolves_run_config_fields() {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-launch-show-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let path = write_config(&root);
        let (code, out, _) = run_on(
            &platform(Path::new("/home/fixture")),
            LaunchArgs {
                command: LaunchCommand::Show {
                    target: path.to_string_lossy().into_owned(),
                },
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["model_name"], "Demo");
        assert_eq!(value["backend"], "cpu");
        assert_eq!(value["port"], 9090);
        assert_eq!(value["context"], 65536);
        assert_eq!(value["kv"], "q4_0");
        assert_eq!(value["executed"], false);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn invalid_port_is_rejected() {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-launch-port-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let path = write_config(&root);
        let text = fs::read_to_string(&path).unwrap().replace("9090", "70000");
        fs::write(&path, text).unwrap();
        let (code, out, _) = run_on(
            &platform(Path::new("/home/fixture")),
            LaunchArgs {
                command: LaunchCommand::Validate {
                    target: path.to_string_lossy().into_owned(),
                },
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        let _ = fs::remove_dir_all(root);
    }

    const FAKE_ENGINE: &str = r#"#!/usr/bin/env python3
import sys

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

emit("INFO model=fake depth=2")
emit("READY 4096 stop hold")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    command = line.split()[0]
    if command == "GEN":
        emit("T 0")
        emit("DONE 1 1 0.1 0.2 stop")
    elif command == "QUIT":
        break
"#;

    #[cfg(unix)]
    #[test]
    fn start_runs_fake_engine_and_stops_cleanly() {
        use std::os::unix::fs::PermissionsExt;
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-launch-start-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let engine = root.join("fake_engine.py");
        fs::write(&engine, FAKE_ENGINE).unwrap();
        let mut permissions = fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&engine, permissions).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": engine.to_string_lossy(),
                "tokenizer": root.join("tok").to_string_lossy(),
                "args": [],
                "backend": "cpu"
            }))
            .unwrap(),
        )
        .unwrap();
        let home = root.join("home");
        let platform = Platform::new(false, &home, EnvMap::new());
        let target = config.to_string_lossy().into_owned();
        let (code, out, _) = run_on(
            &platform,
            LaunchArgs {
                command: LaunchCommand::Start {
                    target: target.clone(),
                    wait: Some(0.05),
                    start_timeout: 5.0,
                    detach: false,
                    host: "127.0.0.1".into(),
                    port: None,
                },
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "launch_start");
        assert_eq!(value["ready"]["context"], 4096);
        assert_eq!(value["ready"]["can_stop"], true);
        assert_eq!(value["state"], "stopped");
        assert_eq!(value["exit"]["success"], true);
        assert!(value["pid"].as_u64().is_some());
        assert!(!launch_state_path(&platform, &target).exists());
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn stop_without_state_is_a_data_error() {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-launch-stop-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let platform = Platform::new(false, root.join("home"), EnvMap::new());
        let (code, out, _) = run_on(
            &platform,
            LaunchArgs {
                command: LaunchCommand::Stop {
                    target: "/tmp/none/run.json".into(),
                },
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no recorded launch"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn missing_config_is_data_error() {
        let (code, out, _) = run_on(
            &platform(Path::new("/home/fixture")),
            LaunchArgs {
                command: LaunchCommand::Plan {
                    target: "/nonexistent/run.json".into(),
                },
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
    }
}
