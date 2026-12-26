//! Engine boundary helpers: argv/profile construction and one-shot child processes.
//!
//! Ported from the engine start path in baseline `4f07a6b18`:
//!
//! * `terminal/serve/server.py` (engine initialization) launches
//!   `[exe, "--serve", *args]` with UTF-8 replaced output capture and the
//!   config's `cwd` and environment.
//! * `child_env` there selects the visible cards with the backend's variable
//!   (`CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES` for CUDA,
//!   `HIP_VISIBLE_DEVICES` for HIP, `ZE_AFFINITY_MASK` +
//!   `ONEAPI_DEVICE_SELECTOR` for SYCL) and then lets the config's own `env`
//!   override them.
//! * `terminal/serve/server_parts/engines.py` turns exit codes and signals
//!   into words (`engine_exit_words`) and bounds the last line shown from a
//!   failed start (`hook_reason` / engine log tail).
//!
//! This slice only builds the profile and runs an external command to
//! completion (stdout/stderr captured, bounded by an optional timeout).  The
//! reference's graceful stop sequence (`STOP`/`QUIT` on stdin, terminate,
//! kill) belongs to the long-running engine handle, not to this one-shot
//! wrapper; on timeout the child is killed and reaped, the final phase of
//! that sequence.  No engine executable or GPU is needed here.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::{Duration, Instant};

use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// Seconds the reference gives the engine to answer `STOP` + `QUIT`.
pub const ENGINE_QUIT_WAIT: Duration = Duration::from_secs(20);
/// Seconds the reference gives the engine after `terminate()`.
pub const ENGINE_TERM_WAIT: Duration = Duration::from_secs(5);
/// Seconds the reference gives the engine after `kill()`.
pub const ENGINE_KILL_WAIT: Duration = Duration::from_secs(20);

/// The context size the reference assumes when the engine argv names none
/// (engine `max_context` default in `terminal/serve/server.py`).
pub const DEFAULT_CONTEXT: u32 = 4096;

/// Largest GPU ordinal the reference's visibility parsing accepts.
pub const MAX_GPU_ID: u32 = 65_535;

/// Engine backend, lower-case as in the run config's `"backend"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    Cuda,
    Hip,
    Sycl,
    Metal,
    Cpu,
}

impl Backend {
    /// Every backend this boundary knows.
    pub const ALL: [Backend; 5] = [
        Backend::Cuda,
        Backend::Hip,
        Backend::Sycl,
        Backend::Metal,
        Backend::Cpu,
    ];

    /// The run config's spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Hip => "hip",
            Backend::Sycl => "sycl",
            Backend::Metal => "metal",
            Backend::Cpu => "cpu",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Backend {
    type Err = BoundaryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Ok(Backend::Cuda),
            "hip" | "rocm" | "amd" => Ok(Backend::Hip),
            "sycl" | "intel" => Ok(Backend::Sycl),
            "metal" => Ok(Backend::Metal),
            "cpu" => Ok(Backend::Cpu),
            _ => Err(BoundaryError::InvalidConfig(format!(
                "unknown engine backend {trimmed:?}; expected cuda, hip, sycl, metal or cpu"
            ))),
        }
    }
}

/// Typed run config for one engine start.
///
/// The fields mirror what the reference reads from its run config for the
/// launch: `exe`, the model path, the context size, the backend, the chosen
/// card numbers, plus optional extra engine arguments, environment overlay,
/// working directory and process timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineRunConfig {
    /// Engine executable.
    pub exe: PathBuf,
    /// Model file or model directory passed to the engine.
    pub model_path: PathBuf,
    /// Context size in tokens; must be greater than zero.
    pub context: u32,
    /// Engine backend.
    pub backend: Backend,
    /// GPU ids as `nvidia-smi` / the backend's users number them; may be empty.
    pub gpu_ids: Vec<u32>,
    /// Extra arguments appended after the generated ones.
    pub extra_args: Vec<String>,
    /// Environment overlay applied after the backend's visibility variables.
    pub env: BTreeMap<String, String>,
    /// Working directory of the child.
    pub cwd: Option<PathBuf>,
    /// How long a run may take; `None` waits without a limit.
    pub timeout: Option<Duration>,
}

impl EngineRunConfig {
    /// A config with no GPU ids, extra args, env, cwd or timeout.
    pub fn new(
        exe: impl Into<PathBuf>,
        model_path: impl Into<PathBuf>,
        context: u32,
        backend: Backend,
    ) -> Self {
        Self {
            exe: exe.into(),
            model_path: model_path.into(),
            context,
            backend,
            gpu_ids: Vec::new(),
            extra_args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            timeout: None,
        }
    }

    /// Set the GPU ids.
    pub fn with_gpu_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.gpu_ids = ids.into_iter().collect();
        self
    }

    /// Add extra engine arguments (for example `--mtp` or `--native`).
    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_args = args.into_iter().map(Into::into).collect();
        self
    }

    /// Add one environment entry; later entries for the same name win.
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Set the working directory.
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Set the timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// The engine argv including the program as `argv[0]`:
    /// `exe --serve --model PATH --max-context N [extra args...]`.
    pub fn argv(&self) -> Result<Vec<String>, BoundaryError> {
        let model = self.validated_model_path()?;
        let mut argv = Vec::with_capacity(6 + self.extra_args.len());
        argv.push(self.exe.to_string_lossy().into_owned());
        argv.push("--serve".to_owned());
        argv.push("--model".to_owned());
        argv.push(model);
        argv.push("--max-context".to_owned());
        argv.push(self.context.to_string());
        argv.extend(self.extra_args.iter().cloned());
        Ok(argv)
    }

    /// Resolve the run config into an [`EngineProfile`].
    pub fn build_profile(&self) -> Result<EngineProfile, BoundaryError> {
        let model = self.validated_model_path()?;
        let mut args = vec![
            "--serve".to_owned(),
            "--model".to_owned(),
            model,
            "--max-context".to_owned(),
            self.context.to_string(),
        ];
        args.extend(self.extra_args.iter().cloned());

        let mut env = backend_visibility_env(self.backend, &self.gpu_ids);
        // The config's own env wins over the derived visibility variables,
        // as `child_env` applies `cfg["env"]` last.
        for (key, value) in &self.env {
            env.insert(key.clone(), value.clone());
        }

        Ok(EngineProfile {
            program: self.exe.clone(),
            args,
            env,
            cwd: self.cwd.clone(),
            timeout: self.timeout,
        })
    }

    /// Build the profile and run it to completion.
    pub async fn run(&self) -> Result<CapturedOutput, BoundaryError> {
        self.build_profile()?.run().await
    }

    fn validated_model_path(&self) -> Result<String, BoundaryError> {
        if self.exe.as_os_str().is_empty() {
            return Err(BoundaryError::InvalidConfig(
                "engine executable path is empty".to_owned(),
            ));
        }
        if self.model_path.as_os_str().is_empty() {
            return Err(BoundaryError::InvalidConfig(
                "model path is empty".to_owned(),
            ));
        }
        let model = self.model_path.to_str().ok_or_else(|| {
            BoundaryError::InvalidConfig(format!(
                "model path is not valid UTF-8: {}",
                self.model_path.display()
            ))
        })?;
        if self.context == 0 {
            return Err(BoundaryError::InvalidConfig(
                "context must be a positive number of tokens, got 0".to_owned(),
            ));
        }
        if self.timeout == Some(Duration::ZERO) {
            return Err(BoundaryError::InvalidConfig(
                "timeout must be greater than zero; use None for no limit".to_owned(),
            ));
        }
        let mut seen = BTreeSet::new();
        for &id in &self.gpu_ids {
            if id > MAX_GPU_ID {
                return Err(BoundaryError::InvalidConfig(format!(
                    "GPU id {id} is outside the supported range 0-{MAX_GPU_ID}"
                )));
            }
            if !seen.insert(id) {
                return Err(BoundaryError::InvalidConfig(format!(
                    "GPU id {id} is listed more than once; each card must be named once"
                )));
            }
        }
        Ok(model.to_owned())
    }
}

/// A resolved engine launch: program, arguments after `argv[0]`, environment
/// overlay, working directory and timeout.
///
/// `env` holds only the entries this boundary adds or the config overrides;
/// the child inherits the parent environment and these entries are layered
/// on top (the same order as `Command::envs` in the reference launch path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineProfile {
    /// Program to execute.
    pub program: PathBuf,
    /// Arguments after `argv[0]`.
    pub args: Vec<String>,
    /// Environment overlay.
    pub env: BTreeMap<String, String>,
    /// Working directory of the child.
    pub cwd: Option<PathBuf>,
    /// How long a run may take; `None` waits without a limit.
    pub timeout: Option<Duration>,
}

impl EngineProfile {
    /// The full argv, including the program as `argv[0]`, for display.
    pub fn argv(&self) -> Vec<String> {
        let mut argv = Vec::with_capacity(1 + self.args.len());
        argv.push(self.program.to_string_lossy().into_owned());
        argv.extend(self.args.iter().cloned());
        argv
    }

    /// A tokio command configured for one-shot capture: piped stdout and
    /// stderr, null stdin, the profile's env/cwd and `kill_on_drop(true)`.
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .envs(&self.env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &self.cwd {
            command.current_dir(cwd);
        }
        command
    }

    /// Run the profile and capture its output.
    pub async fn run(&self) -> Result<CapturedOutput, BoundaryError> {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        execute(
            self.program.as_os_str(),
            &args,
            &self.env,
            self.cwd.as_deref(),
            self.timeout,
        )
        .await
    }
}

/// Options for [`run_command`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// Environment overlay applied on top of the parent environment.
    pub env: BTreeMap<String, String>,
    /// Working directory of the child.
    pub cwd: Option<PathBuf>,
    /// How long the run may take; `None` waits without a limit.
    pub timeout: Option<Duration>,
}

/// What a finished command wrote and how it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedOutput {
    /// Exit code when the process ended by itself.
    pub exit_code: Option<i32>,
    /// Signal number when the OS ended the process (Unix); `None` otherwise.
    pub signal: Option<i32>,
    /// Standard output, UTF-8 with invalid bytes replaced.
    pub stdout: String,
    /// Standard error, UTF-8 with invalid bytes replaced.
    pub stderr: String,
    /// True when the timeout ended the process.
    pub timed_out: bool,
    /// Time from spawn to exit (or to the timeout).
    pub elapsed: Duration,
}

impl CapturedOutput {
    /// True when the process exited with code 0.
    pub fn success(&self) -> bool {
        self.exit_code == Some(0) && self.signal.is_none() && !self.timed_out
    }
}

/// Human-readable failures of profile construction and command spawning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryError {
    /// The typed run config cannot be turned into a launch profile.
    InvalidConfig(String),
    /// The program could not be started (missing file, missing cwd, no
    /// permission, ...).
    Spawn { program: String, message: String },
    /// The child started but waiting for it or reading its pipes failed.
    Wait { program: String, message: String },
    /// The command did not finish within the configured time and was killed.
    Timeout {
        program: String,
        timeout: Duration,
        output: Box<CapturedOutput>,
    },
    /// The command ended with a non-zero status or a signal.
    Exit {
        program: String,
        output: Box<CapturedOutput>,
    },
}

impl fmt::Display for BoundaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryError::InvalidConfig(message) => f.write_str(message),
            BoundaryError::Spawn { program, message } => {
                write!(f, "could not start `{program}`: {message}")
            }
            BoundaryError::Wait { program, message } => {
                write!(f, "failed while waiting for `{program}`: {message}")
            }
            BoundaryError::Timeout {
                program,
                timeout,
                output,
            } => {
                write!(
                    f,
                    "`{program}` did not finish within {timeout:?} and was killed"
                )?;
                write_output_tail(f, output)
            }
            BoundaryError::Exit { program, output } => {
                write!(
                    f,
                    "`{program}` failed: {}",
                    describe_exit(output.exit_code, output.signal)
                )?;
                write_output_tail(f, output)
            }
        }
    }
}

impl std::error::Error for BoundaryError {}

/// Words for an exit status, following `engine_exit_words` in
/// `terminal/serve/server_parts/engines.py`: a signal's name, a Windows
/// NTSTATUS crash description, or `exit code N`.
pub fn describe_exit(exit_code: Option<i32>, signal: Option<i32>) -> String {
    if let Some(signal) = signal.filter(|&signal| signal > 0) {
        return match signal_name(signal) {
            Some(name) => format!("killed by signal {signal} ({name})"),
            None => format!("killed by signal {signal}"),
        };
    }
    let Some(code) = exit_code else {
        return "ended without an exit code".to_owned();
    };
    let unsigned = code as u32;
    if let Some(words) = nts_status_words(unsigned) {
        return format!("exit code 0x{unsigned:08X}: {words}");
    }
    if (0xC000_0000..0xD000_0000).contains(&unsigned) {
        return format!("exit code 0x{unsigned:08X} (a system error status)");
    }
    format!("exit code {code}")
}

/// Run an external command to completion, capturing stdout and stderr.
///
/// A non-zero exit (or death by signal) is `Err(BoundaryError::Exit)` and a
/// run over `options.timeout` is `Err(BoundaryError::Timeout)`; in both
/// cases the captured output stays available on the error.  On timeout the
/// child is killed and reaped before the error is returned.
pub async fn run_command<P, A>(
    program: P,
    args: &[A],
    options: &RunOptions,
) -> Result<CapturedOutput, BoundaryError>
where
    P: AsRef<OsStr>,
    A: AsRef<OsStr>,
{
    execute(
        program.as_ref(),
        args,
        &options.env,
        options.cwd.as_deref(),
        options.timeout,
    )
    .await
}

async fn execute<A>(
    program: &OsStr,
    args: &[A],
    env: &BTreeMap<String, String>,
    cwd: Option<&Path>,
    timeout: Option<Duration>,
) -> Result<CapturedOutput, BoundaryError>
where
    A: AsRef<OsStr>,
{
    let program_label = program.to_string_lossy().into_owned();
    let mut command = Command::new(program);
    command
        .args(args)
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }

    let started = Instant::now();
    let mut child = command.spawn().map_err(|error| BoundaryError::Spawn {
        program: program_label.clone(),
        message: spawn_failure_message(&error),
    })?;
    let mut stdout = child.stdout.take().ok_or_else(|| BoundaryError::Wait {
        program: program_label.clone(),
        message: "stdout was not piped".to_owned(),
    })?;
    let mut stderr = child.stderr.take().ok_or_else(|| BoundaryError::Wait {
        program: program_label.clone(),
        message: "stderr was not piped".to_owned(),
    })?;
    let mut stdout_buf = Vec::new();
    let mut stderr_buf = Vec::new();

    let completed = {
        let collect = async {
            let (wait_result, stdout_result, stderr_result) = tokio::join!(
                child.wait(),
                stdout.read_to_end(&mut stdout_buf),
                stderr.read_to_end(&mut stderr_buf),
            );
            (wait_result, stdout_result, stderr_result)
        };
        match timeout {
            Some(limit) => tokio::time::timeout(limit, collect).await.ok(),
            None => Some(collect.await),
        }
    };
    let elapsed = started.elapsed();

    let Some((wait_result, stdout_result, stderr_result)) = completed else {
        // Final phase of the reference stop sequence: kill and reap.  The
        // grandchildren a wrapper shell may have started are not in this
        // child tree; `exec` in a test script avoids leaving one behind.
        let _ = child.kill().await;
        let _ = child.wait().await;
        let output = CapturedOutput {
            exit_code: None,
            signal: None,
            stdout: decode_output(stdout_buf),
            stderr: decode_output(stderr_buf),
            timed_out: true,
            elapsed,
        };
        return Err(BoundaryError::Timeout {
            program: program_label,
            timeout: timeout.unwrap_or_default(),
            output: Box::new(output),
        });
    };

    let status = wait_result.map_err(|error| BoundaryError::Wait {
        program: program_label.clone(),
        message: format!("waiting for the process failed: {error}"),
    })?;
    stdout_result.map_err(|error| BoundaryError::Wait {
        program: program_label.clone(),
        message: format!("reading stdout failed: {error}"),
    })?;
    stderr_result.map_err(|error| BoundaryError::Wait {
        program: program_label.clone(),
        message: format!("reading stderr failed: {error}"),
    })?;

    let output = CapturedOutput {
        exit_code: status.code(),
        signal: exit_signal(&status),
        stdout: decode_output(stdout_buf),
        stderr: decode_output(stderr_buf),
        timed_out: false,
        elapsed,
    };
    if output.success() {
        Ok(output)
    } else {
        Err(BoundaryError::Exit {
            program: program_label,
            output: Box::new(output),
        })
    }
}

fn backend_visibility_env(backend: Backend, gpu_ids: &[u32]) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    if gpu_ids.is_empty() {
        return env;
    }
    let ids = gpu_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    match backend {
        Backend::Cuda => {
            env.insert("CUDA_DEVICE_ORDER".to_owned(), "PCI_BUS_ID".to_owned());
            env.insert("CUDA_VISIBLE_DEVICES".to_owned(), ids);
        }
        Backend::Hip => {
            env.insert("HIP_VISIBLE_DEVICES".to_owned(), ids);
        }
        Backend::Sycl => {
            env.insert("ZE_AFFINITY_MASK".to_owned(), ids);
            env.insert(
                "ONEAPI_DEVICE_SELECTOR".to_owned(),
                "level_zero:gpu".to_owned(),
            );
        }
        // Metal and CPU engines take no card list; the reference sets no
        // visibility variable for them either (a CPU run sees none of the
        // GPU cards only when the run config says so).
        Backend::Metal | Backend::Cpu => {}
    }
    env
}

fn spawn_failure_message(error: &std::io::Error) -> String {
    match error.kind() {
        std::io::ErrorKind::NotFound => format!(
            "{error}; the program or its working directory was not found - check the executable path and cwd"
        ),
        std::io::ErrorKind::PermissionDenied => format!(
            "{error}; the program could not be executed - check its file permissions"
        ),
        _ => error.to_string(),
    }
}

fn decode_output(bytes: Vec<u8>) -> String {
    String::from_utf8_lossy(&bytes).into_owned()
}

fn write_output_tail(f: &mut fmt::Formatter<'_>, output: &CapturedOutput) -> fmt::Result {
    for (label, text) in [
        ("stderr", output.stderr.as_str()),
        ("stdout", output.stdout.as_str()),
    ] {
        if let Some(line) = text
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
        {
            write!(f, "; {label}: {}", clip(line, 400))?;
            return Ok(());
        }
    }
    Ok(())
}

fn clip(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    let mut cut: String = text.chars().take(limit.saturating_sub(3)).collect();
    cut.push_str("...");
    cut
}

fn nts_status_words(code: u32) -> Option<&'static str> {
    // The Windows NTSTATUS crash codes `engine_exit_words` describes.
    match code {
        0xC000_001D => Some("illegal instruction (the CPU lacks an instruction the program uses)"),
        0xC000_0005 => Some("access violation"),
        0xC000_0409 => Some("stack buffer overrun / fast-fail"),
        0xC000_0135 => Some("a DLL the program needs was not found"),
        0xC000_0139 => Some("entry point not found in a DLL"),
        0xC000_0142 => Some("a DLL failed to initialize"),
        0xC000_007B => Some("bad image (32-bit / 64-bit mix-up)"),
        0xC000_00FD => Some("stack overflow"),
        0xC000_0094 => Some("integer division by zero"),
        0xC000_0096 => Some("privileged instruction"),
        _ => None,
    }
}

#[cfg(unix)]
fn exit_signal(status: &ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

#[cfg(not(unix))]
fn exit_signal(_status: &ExitStatus) -> Option<i32> {
    None
}

#[cfg(target_os = "macos")]
fn signal_name(signal: i32) -> Option<&'static str> {
    Some(match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGEMT",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGBUS",
        11 => "SIGSEGV",
        12 => "SIGSYS",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        16 => "SIGURG",
        17 => "SIGSTOP",
        18 => "SIGTSTP",
        19 => "SIGCONT",
        20 => "SIGCHLD",
        21 => "SIGTTIN",
        22 => "SIGTTOU",
        23 => "SIGIO",
        24 => "SIGXCPU",
        25 => "SIGXFSZ",
        26 => "SIGVTALRM",
        27 => "SIGPROF",
        28 => "SIGWINCH",
        30 => "SIGUSR1",
        31 => "SIGUSR2",
        _ => return None,
    })
}

#[cfg(target_os = "linux")]
fn signal_name(signal: i32) -> Option<&'static str> {
    Some(match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        16 => "SIGSTKFLT",
        17 => "SIGCHLD",
        18 => "SIGCONT",
        19 => "SIGSTOP",
        20 => "SIGTSTP",
        21 => "SIGTTIN",
        22 => "SIGTTOU",
        23 => "SIGURG",
        24 => "SIGXCPU",
        25 => "SIGXFSZ",
        26 => "SIGVTALRM",
        27 => "SIGPROF",
        28 => "SIGWINCH",
        29 => "SIGIO",
        30 => "SIGPWR",
        31 => "SIGSYS",
        _ => return None,
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn signal_name(_signal: i32) -> Option<&'static str> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> EngineRunConfig {
        EngineRunConfig::new(
            "/opt/legacy/engine",
            "/models/qwen.gguf",
            32_768,
            Backend::Cuda,
        )
    }

    #[test]
    fn cuda_profile_has_serve_argv_context_and_visibility_env() {
        let config = sample_config()
            .with_gpu_ids([2, 0])
            .with_args(["--mtp", "--spec", "4"])
            .with_env("ENGINE_FOO", "bar");
        let profile = config.build_profile().expect("profile builds");

        assert_eq!(
            profile.argv(),
            vec![
                "/opt/legacy/engine",
                "--serve",
                "--model",
                "/models/qwen.gguf",
                "--max-context",
                "32768",
                "--mtp",
                "--spec",
                "4",
            ]
        );
        assert_eq!(profile.args[0], "--serve");
        assert_eq!(profile.args[1], "--model");
        assert_eq!(profile.args[2], "/models/qwen.gguf");
        assert_eq!(profile.args[3], "--max-context");
        assert_eq!(profile.args[4], "32768");
        assert_eq!(
            profile.env.get("CUDA_DEVICE_ORDER").map(String::as_str),
            Some("PCI_BUS_ID")
        );
        assert_eq!(
            profile.env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
            Some("2,0"),
            "the config's card order is kept, not sorted"
        );
        assert_eq!(
            profile.env.get("ENGINE_FOO").map(String::as_str),
            Some("bar")
        );
        assert_eq!(config.argv().expect("argv builds")[0], "/opt/legacy/engine");
    }

    #[test]
    fn backend_visibility_variables_match_the_engine_launch_path() {
        let hip = EngineRunConfig::new("engine", "model", 4096, Backend::Hip)
            .with_gpu_ids([1])
            .build_profile()
            .expect("hip profile");
        assert_eq!(
            hip.env.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("1")
        );
        assert!(!hip.env.contains_key("CUDA_VISIBLE_DEVICES"));

        let sycl = EngineRunConfig::new("engine", "model", 4096, Backend::Sycl)
            .with_gpu_ids([0, 3])
            .build_profile()
            .expect("sycl profile");
        assert_eq!(
            sycl.env.get("ZE_AFFINITY_MASK").map(String::as_str),
            Some("0,3")
        );
        assert_eq!(
            sycl.env.get("ONEAPI_DEVICE_SELECTOR").map(String::as_str),
            Some("level_zero:gpu")
        );

        for backend in [Backend::Metal, Backend::Cpu] {
            let profile = EngineRunConfig::new("engine", "model", 4096, backend)
                .with_gpu_ids([0, 1])
                .build_profile()
                .expect("metal/cpu profile");
            assert!(profile.env.is_empty(), "{backend} sets no card variable");
        }

        let no_cards = EngineRunConfig::new("engine", "model", 4096, Backend::Cuda)
            .build_profile()
            .expect("profile without cards");
        assert!(no_cards.env.is_empty());
    }

    #[test]
    fn config_env_overrides_derived_visibility_variables() {
        let cuda = EngineRunConfig::new("engine", "model", 4096, Backend::Cuda)
            .with_gpu_ids([0])
            .with_env("CUDA_VISIBLE_DEVICES", "7")
            .build_profile()
            .expect("profile");
        assert_eq!(
            cuda.env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
            Some("7")
        );

        let sycl = EngineRunConfig::new("engine", "model", 4096, Backend::Sycl)
            .with_gpu_ids([0])
            .with_env("ONEAPI_DEVICE_SELECTOR", "opencl:gpu")
            .build_profile()
            .expect("profile");
        assert_eq!(
            sycl.env.get("ONEAPI_DEVICE_SELECTOR").map(String::as_str),
            Some("opencl:gpu")
        );
    }

    #[test]
    fn invalid_configs_are_rejected_with_readable_messages() {
        let empty_exe = EngineRunConfig::new("", "model", 4096, Backend::Cpu)
            .build_profile()
            .expect_err("empty exe");
        assert!(empty_exe.to_string().contains("executable path is empty"));

        let empty_model = EngineRunConfig::new("engine", "", 4096, Backend::Cpu)
            .build_profile()
            .expect_err("empty model");
        assert!(empty_model.to_string().contains("model path is empty"));

        let zero_context = EngineRunConfig::new("engine", "model", 0, Backend::Cpu)
            .build_profile()
            .expect_err("zero context");
        assert!(zero_context
            .to_string()
            .contains("context must be a positive"));

        let duplicate = EngineRunConfig::new("engine", "model", 4096, Backend::Cuda)
            .with_gpu_ids([0, 1, 0])
            .build_profile()
            .expect_err("duplicate gpu");
        assert!(duplicate.to_string().contains("listed more than once"));

        let too_large = EngineRunConfig::new("engine", "model", 4096, Backend::Cuda)
            .with_gpu_ids([MAX_GPU_ID + 1])
            .build_profile()
            .expect_err("gpu out of range");
        assert!(too_large
            .to_string()
            .contains("outside the supported range"));

        let zero_timeout = EngineRunConfig::new("engine", "model", 4096, Backend::Cpu)
            .with_timeout(Duration::ZERO)
            .build_profile()
            .expect_err("zero timeout");
        assert!(zero_timeout.to_string().contains("timeout must be greater"));
        assert!(matches!(empty_model, BoundaryError::InvalidConfig(_)));
    }

    #[test]
    fn backend_parses_case_insensitively_and_reports_unknown_values() {
        use std::str::FromStr;

        assert_eq!(Backend::from_str("CUDA").unwrap(), Backend::Cuda);
        assert_eq!(Backend::from_str(" hip ").unwrap(), Backend::Hip);
        assert_eq!(Backend::from_str("sycl").unwrap(), Backend::Sycl);
        assert_eq!(Backend::from_str("Metal").unwrap(), Backend::Metal);
        assert_eq!(Backend::from_str("cpu").unwrap(), Backend::Cpu);
        let error = Backend::from_str("vulkan").unwrap_err();
        assert!(error.to_string().contains("unknown engine backend"));
        assert!(error.to_string().contains("vulkan"));
        assert_eq!(Backend::Cuda.to_string(), "cuda");
        assert_eq!(Backend::ALL.len(), 5);
    }

    #[test]
    fn describe_exit_matches_reference_wording() {
        assert_eq!(describe_exit(Some(0), None), "exit code 0");
        assert_eq!(describe_exit(Some(2), None), "exit code 2");
        assert_eq!(describe_exit(None, Some(9)), {
            if cfg!(any(target_os = "macos", target_os = "linux")) {
                "killed by signal 9 (SIGKILL)"
            } else {
                "killed by signal 9"
            }
        });
        assert!(describe_exit(Some(0xC000_0005u32 as i32), None).contains("access violation"));
        assert!(
            describe_exit(Some(0xC000_1234u32 as i32), None).contains("(a system error status)")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_command_captures_stdout_stderr_exit_code_env_and_cwd() {
        let options = RunOptions {
            env: BTreeMap::from([("GREETING".to_owned(), "hello".to_owned())]),
            cwd: Some(PathBuf::from("/")),
            timeout: Some(Duration::from_secs(5)),
        };
        let output = run_command(
            "sh",
            &[
                "-c",
                r#"printf 'out:%s:%s' "$GREETING" "$(pwd -P)"; printf 'err-line' >&2"#,
            ],
            &options,
        )
        .await
        .expect("command succeeds");
        assert_eq!(output.stdout, "out:hello:/");
        assert_eq!(output.stderr, "err-line");
        assert_eq!(output.exit_code, Some(0));
        assert_eq!(output.signal, None);
        assert!(!output.timed_out);
        assert!(output.success());
        assert!(output.elapsed < Duration::from_secs(5));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn non_zero_exit_is_an_error_with_captured_output_and_last_line() {
        let error = run_command(
            "sh",
            &[
                "-c",
                r#"printf 'some-out'; printf 'first\nlast stderr line\n' >&2; exit 7"#,
            ],
            &RunOptions::default(),
        )
        .await
        .expect_err("exit 7 is an error");
        let BoundaryError::Exit { program, output } = &error else {
            panic!("expected Exit, got {error:?}");
        };
        assert_eq!(program, "sh");
        assert_eq!(output.exit_code, Some(7));
        assert_eq!(output.signal, None);
        assert_eq!(output.stdout, "some-out");
        assert_eq!(output.stderr, "first\nlast stderr line\n");
        assert!(!output.timed_out);
        let shown = error.to_string();
        assert!(shown.contains("`sh` failed: exit code 7"), "{shown}");
        assert!(shown.contains("stderr: last stderr line"), "{shown}");
        assert!(!shown.contains("first"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn signal_death_is_reported_with_its_signal() {
        let error = run_command("sh", &["-c", "kill -9 $$"], &RunOptions::default())
            .await
            .expect_err("killed shell is an error");
        let BoundaryError::Exit { output, .. } = &error else {
            panic!("expected Exit, got {error:?}");
        };
        assert_eq!(output.exit_code, None);
        assert_eq!(output.signal, Some(9));
        assert!(!output.timed_out);
        let shown = error.to_string();
        assert!(shown.contains("killed by signal 9"), "{shown}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_kills_the_child_and_keeps_partial_output() {
        let options = RunOptions {
            env: BTreeMap::new(),
            cwd: None,
            timeout: Some(Duration::from_millis(300)),
        };
        let started = Instant::now();
        let error = run_command(
            "sh",
            &[
                "-c",
                "printf partial; printf partial-err >&2; exec sleep 30",
            ],
            &options,
        )
        .await
        .expect_err("sleep 30 is killed at 300 ms");
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
        let BoundaryError::Timeout {
            program,
            timeout,
            output,
        } = &error
        else {
            panic!("expected Timeout, got {error:?}");
        };
        assert_eq!(program, "sh");
        assert_eq!(*timeout, Duration::from_millis(300));
        assert!(output.timed_out);
        assert_eq!(output.exit_code, None);
        assert_eq!(output.stdout, "partial");
        assert_eq!(output.stderr, "partial-err");
        let shown = error.to_string();
        assert!(shown.contains("did not finish within 300ms"), "{shown}");
        assert!(shown.contains("was killed"), "{shown}");
        assert!(shown.contains("stderr: partial-err"), "{shown}");
    }

    #[tokio::test]
    async fn missing_program_is_reported_as_a_spawn_error() {
        let missing = format!("/nonexistent/engine-{}", std::process::id());
        let error = run_command(&missing, &[] as &[&str], &RunOptions::default())
            .await
            .expect_err("missing program");
        let BoundaryError::Spawn { program, .. } = &error else {
            panic!("expected Spawn, got {error:?}");
        };
        assert_eq!(program, &missing);
        let shown = error.to_string();
        assert!(shown.contains("could not start"), "{shown}");
        assert!(shown.contains(&missing), "{shown}");
        assert!(shown.contains("not found"), "{shown}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn missing_working_directory_is_reported_as_a_spawn_error() {
        let missing = format!("/nonexistent/engine-cwd-{}", std::process::id());
        let options = RunOptions {
            env: BTreeMap::new(),
            cwd: Some(PathBuf::from(&missing)),
            timeout: None,
        };
        let error = run_command("sh", &["-c", "exit 0"], &options)
            .await
            .expect_err("missing cwd");
        assert!(matches!(error, BoundaryError::Spawn { .. }));
        assert!(error.to_string().contains("working directory"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn engine_profile_runs_a_script_with_argv_and_visibility_env() {
        use std::os::unix::fs::PermissionsExt;

        let unique = format!(
            "bitinf-engine-boundary-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let script = dir.join("fake-engine.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf 'argv:%s\\n' \"$*\"\nprintf 'visible:%s\\n' \"${CUDA_VISIBLE_DEVICES-unset}\"\nprintf 'cwd:%s\\n' \"$(pwd -P)\"\n",
        )
        .expect("write fake engine");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake engine");

        let config = EngineRunConfig::new(&script, "/models/demo.gguf", 8192, Backend::Cuda)
            .with_gpu_ids([0])
            .with_args(["--mtp"])
            .with_cwd(&dir)
            .with_timeout(Duration::from_secs(5));
        let profile = config.build_profile().expect("profile");
        let output = profile.run().await.expect("fake engine succeeds");

        let expected_argv = "argv:--serve --model /models/demo.gguf --max-context 8192 --mtp\n";
        assert!(output.stdout.contains(expected_argv), "{}", output.stdout);
        assert!(output.stdout.contains("visible:0\n"), "{}", output.stdout);
        let real_dir = std::fs::canonicalize(&dir).expect("canonical temp dir");
        assert!(
            output
                .stdout
                .contains(&format!("cwd:{}\n", real_dir.display())),
            "{}",
            output.stdout
        );
        assert_eq!(output.exit_code, Some(0));

        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }
}
