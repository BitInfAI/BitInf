//! Long-running engine process supervision for the reference `--serve` protocol.
//!
//! Reference behavior (baseline `4f07a6b18`):
//!
//! * `terminal/serve/server.py`, engine initialization: the engine runs as
//!   `[exe, "--serve", *args]` with stdin/stdout pipes; `INFO key=value` lines
//!   precede `READY <context> [stop] [hold] [holdb]`. A process that ends
//!   before READY, or does not report READY within the start window, fails the
//!   start.
//! * The `generate` path: a request is one `GEN ...` line on stdin; the
//!   answer is `T <id>` lines ending in `DONE ...`.
//! * The `_send` path: stdin writes are one command per line, flushed; a
//!   broken pipe means the engine died.
//! * The `close` path: write `STOP` + `QUIT` and close stdin, wait
//!   `ENGINE_QUIT_WAIT`; on timeout terminate and wait `ENGINE_TERM_WAIT`; on
//!   timeout kill and wait `ENGINE_KILL_WAIT`; a process still alive is stuck.
//! * The `_pump` path: stdout is protocol lines, stderr is diagnostics.
//!
//! This slice only supervises the process: it spawns an [`EngineProfile`] (or
//! an [`EngineLaunch`]'s profile), parses both pipes with [`ProtocolParser`],
//! forwards typed events through a channel, and reports exit/crash status.
//! It does not load models or touch GPUs, so script fixtures are enough to
//! exercise it.
//!
//! The child's stdout, stderr and exit monitor run as background tasks. The
//! event receiver is unbounded so a chatty engine cannot deadlock the READY
//! handshake; callers are expected to drain it. Diagnostic log lines from
//! both pipes are also kept in a bounded ring. Dropping the supervisor asks
//! the monitor to kill the child and aborts its tasks; the child also has
//! `kill_on_drop(true)` from [`EngineProfile::command`].
//!
//! [`EnginePool`] owns several independent supervisors. It starts engines
//! with their own profiles (or adopts an existing supervisor), lists status
//! and captured logs per engine, stops or kills them individually or all at
//! once, and starts a graceful [`Supervisor::stop`] for every running engine
//! when the pool is dropped while a Tokio runtime is current.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};
use tokio::sync::{mpsc, oneshot, watch, Mutex};
use tokio::task::JoinHandle;

use crate::boundary::{
    describe_exit, EngineProfile, ENGINE_KILL_WAIT, ENGINE_QUIT_WAIT, ENGINE_TERM_WAIT,
};
use crate::launch::EngineLaunch;
use crate::protocol::{Event, ProtocolParser, Ready, Stream};

/// The default READY window, matching `ENGINE_READY_S` in the reference.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(900);

/// How many stderr lines are retained for error messages and [`Supervisor::stderr_tail`].
pub const STDERR_TAIL_LIMIT: usize = 64;

/// How many protocol-log lines both pipes retain for [`Supervisor::logs`].
pub const LOG_TAIL_LIMIT: usize = 128;

/// How often the monitor polls the child for exit.
const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// How long an error path waits for the stderr reader to drain after exit.
const STDERR_DRAIN_WAIT: Duration = Duration::from_secs(2);

/// How long EOF on stdout without READY waits for the exit status that
/// usually follows it before calling the stream closed while still running.
const READY_EOF_EXIT_WAIT: Duration = Duration::from_secs(5);

/// Timeouts used by one [`Supervisor`].
///
/// `start` bounds the wait for READY after spawn. `stop`, `terminate` and
/// `kill` are the three waits of the reference shutdown sequence: after `STOP`/`QUIT`,
/// after SIGTERM and after SIGKILL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorTimeouts {
    /// How long the engine may take to report READY.
    pub start: Duration,
    /// How long the engine gets to answer `STOP` + `QUIT`.
    pub stop: Duration,
    /// How long the engine gets after SIGTERM.
    pub terminate: Duration,
    /// How long the engine gets after SIGKILL.
    pub kill: Duration,
}

impl Default for SupervisorTimeouts {
    fn default() -> Self {
        Self {
            start: DEFAULT_START_TIMEOUT,
            stop: ENGINE_QUIT_WAIT,
            terminate: ENGINE_TERM_WAIT,
            kill: ENGINE_KILL_WAIT,
        }
    }
}

impl SupervisorTimeouts {
    /// Set all four waits explicitly.
    pub const fn new(start: Duration, stop: Duration, terminate: Duration, kill: Duration) -> Self {
        Self {
            start,
            stop,
            terminate,
            kill,
        }
    }
}

/// How the supervised child ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExitInfo {
    /// Exit code when the process ended by itself.
    pub exit_code: Option<i32>,
    /// Signal number when the OS ended the process (Unix).
    pub signal: Option<i32>,
    /// Wording from [`describe_exit`] (for example `exit code 7` or
    /// `killed by signal 9 (SIGKILL)`).
    pub description: String,
}

impl ExitInfo {
    /// Build exit facts from a reaped [`ExitStatus`].
    pub fn from_status(status: ExitStatus) -> Self {
        let exit_code = status.code();
        let signal = exit_signal(&status);
        Self {
            exit_code,
            signal,
            description: describe_exit(exit_code, signal),
        }
    }

    /// An exit whose status could not be read.
    fn unavailable(description: String) -> Self {
        Self {
            exit_code: None,
            signal: None,
            description,
        }
    }

    /// True for exit code 0 without a signal.
    pub fn success(&self) -> bool {
        self.exit_code == Some(0) && self.signal.is_none()
    }
}

/// One diagnostic line captured from either pipe of a supervised engine.
///
/// These are exactly the lines the protocol parser turned into
/// [`Event::Log`]: stderr diagnostics plus stdout lines that were not part of
/// the typed protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogLine {
    /// Which pipe the line came from.
    pub source: Stream,
    /// The line without its terminator.
    pub line: String,
}

/// Identifier assigned to an engine by an [`EnginePool`].
pub type EngineId = u64;

/// The result of ending one pooled engine.
pub type EngineResult = Result<ExitInfo, SupervisorError>;

/// Failures while starting, driving or ending a supervised engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorError {
    /// The pool has no engine with this id.
    UnknownEngine(u64),
    /// The program could not be spawned.
    Spawn { program: String, message: String },
    /// Waiting for the child, its monitor or its pipes failed.
    Wait { program: String, message: String },
    /// A stdin command could not be written or flushed.
    Write { program: String, message: String },
    /// A command was empty or contained a line break.
    InvalidCommand(String),
    /// The engine did not report READY within `timeouts.start`.
    StartTimeout {
        program: String,
        timeout: Duration,
        stderr_tail: Vec<String>,
    },
    /// The engine exited before reporting READY.
    ExitedBeforeReady {
        program: String,
        exit: ExitInfo,
        stderr_tail: Vec<String>,
    },
    /// Stdout closed while the engine was still running and had not said READY.
    ReadyStreamClosed {
        program: String,
        stderr_tail: Vec<String>,
    },
    /// The engine ended with a non-zero status or a signal.
    Exited {
        program: String,
        exit: ExitInfo,
        stderr_tail: Vec<String>,
    },
    /// The engine survived the kill wait as well.
    Stuck {
        program: String,
        phase: &'static str,
        timeout: Duration,
        stderr_tail: Vec<String>,
    },
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SupervisorError::UnknownEngine(id) => {
                write!(f, "no engine with id {id} is managed by this pool")
            }
            SupervisorError::Spawn { program, message } => {
                write!(f, "could not start `{program}`: {message}")
            }
            SupervisorError::Wait { program, message } => {
                write!(f, "failed while waiting for `{program}`: {message}")
            }
            SupervisorError::Write { program, message } => {
                write!(f, "could not write to `{program}`: {message}")
            }
            SupervisorError::InvalidCommand(message) => {
                write!(f, "invalid engine command: {message}")
            }
            SupervisorError::StartTimeout {
                program,
                timeout,
                stderr_tail,
            } => {
                write!(f, "`{program}` did not report READY within {timeout:?}")?;
                write_stderr_tail(f, stderr_tail)
            }
            SupervisorError::ExitedBeforeReady {
                program,
                exit,
                stderr_tail,
            } => {
                write!(
                    f,
                    "`{program}` exited before reporting READY: {}",
                    exit.description
                )?;
                write_stderr_tail(f, stderr_tail)
            }
            SupervisorError::ReadyStreamClosed {
                program,
                stderr_tail,
            } => {
                write!(f, "`{program}` closed stdout before reporting READY")?;
                write_stderr_tail(f, stderr_tail)
            }
            SupervisorError::Exited {
                program,
                exit,
                stderr_tail,
            } => {
                write!(f, "`{program}` failed: {}", exit.description)?;
                write_stderr_tail(f, stderr_tail)
            }
            SupervisorError::Stuck {
                program,
                phase,
                timeout,
                stderr_tail,
            } => {
                write!(
                    f,
                    "`{program}` is still running after {timeout:?} of waiting for the {phase} step"
                )?;
                write_stderr_tail(f, stderr_tail)
            }
        }
    }
}

impl std::error::Error for SupervisorError {}

/// Commands sent to the background process monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProcessCommand {
    /// Request termination with SIGTERM (or the platform's closest action).
    Terminate,
    /// Kill the child immediately.
    Kill,
}

/// What the READY handshake observed.
enum StartOutcome {
    Ready(Ready),
    Exited(ExitInfo),
    StdoutClosed,
    ExitLost,
    TimedOut,
}

struct TaskHandles {
    stdout: JoinHandle<()>,
    stderr: JoinHandle<()>,
    monitor: JoinHandle<()>,
}

impl TaskHandles {
    fn abort(&self) {
        self.stdout.abort();
        self.stderr.abort();
        self.monitor.abort();
    }
}

/// A started engine process whose READY handshake already completed.
///
/// Control methods take `&self`, so a supervisor can sit behind an `Arc` while
/// another task drains the event receiver returned by [`Supervisor::take_events`].
pub struct Supervisor {
    program: String,
    pid: Option<u32>,
    ready: Ready,
    timeouts: SupervisorTimeouts,
    stdin: Mutex<Option<ChildStdin>>,
    process_control: mpsc::UnboundedSender<ProcessCommand>,
    exit: watch::Receiver<Option<ExitInfo>>,
    events: StdMutex<Option<mpsc::UnboundedReceiver<Event>>>,
    stderr_log: Arc<StdMutex<VecDeque<String>>>,
    log_ring: Arc<StdMutex<VecDeque<LogLine>>>,
    stderr_done: watch::Receiver<bool>,
    lifecycle: Mutex<()>,
    stdout_task: JoinHandle<()>,
    stderr_task: JoinHandle<()>,
    monitor_task: JoinHandle<()>,
}

impl Supervisor {
    /// Spawn `profile` with piped stdin/stdout/stderr and wait for READY.
    ///
    /// `INFO` and `READY` events and everything that follows are available
    /// from [`Supervisor::take_events`]. On failure the child is killed, its
    /// pipes are closed and the background tasks are stopped before the error
    /// is returned.
    pub async fn start(
        profile: EngineProfile,
        timeouts: SupervisorTimeouts,
    ) -> Result<Self, SupervisorError> {
        let program = profile.program.to_string_lossy().into_owned();
        let mut command = profile.command();
        // EngineProfile::command is the one-shot shape (stdin null); a
        // supervised engine also needs its command pipe.
        command.stdin(Stdio::piped());
        let mut child = command.spawn().map_err(|error| SupervisorError::Spawn {
            program: program.clone(),
            message: spawn_failure_message(&error),
        })?;

        let pipes = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let (stdin, stdout, stderr) = match pipes {
            (Some(stdin), Some(stdout), Some(stderr)) => (stdin, stdout, stderr),
            _ => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(timeouts.kill, child.wait()).await;
                return Err(SupervisorError::Wait {
                    program,
                    message: "the engine's stdin/stdout/stderr were not all piped".to_owned(),
                });
            }
        };
        let pid = child.id();

        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = oneshot::channel();
        let (exit_tx, exit_rx) = watch::channel::<Option<ExitInfo>>(None);
        let (stderr_done_tx, stderr_done_rx) = watch::channel(false);
        let stderr_log = Arc::new(StdMutex::new(VecDeque::new()));
        let log_ring = Arc::new(StdMutex::new(VecDeque::new()));
        let (control_tx, control_rx) = mpsc::unbounded_channel();

        let stdout_task = tokio::spawn(read_stdout(
            stdout,
            events_tx.clone(),
            ready_tx,
            log_ring.clone(),
        ));
        let stderr_task = tokio::spawn(read_stderr(
            stderr,
            events_tx.clone(),
            stderr_log.clone(),
            stderr_done_tx,
            log_ring.clone(),
        ));
        drop(events_tx);
        let monitor_task = tokio::spawn(monitor_process(child, pid, control_rx, exit_tx));

        let mut tasks = TaskHandles {
            stdout: stdout_task,
            stderr: stderr_task,
            monitor: monitor_task,
        };
        let deadline = tokio::time::sleep(timeouts.start);
        tokio::pin!(deadline);
        let outcome = tokio::select! {
            outcome = wait_for_ready(ready_rx, exit_rx.clone()) => outcome,
            _ = &mut deadline => StartOutcome::TimedOut,
        };

        match outcome {
            StartOutcome::Ready(ready) => Ok(Self {
                program,
                pid,
                ready,
                timeouts,
                stdin: Mutex::new(Some(stdin)),
                process_control: control_tx,
                exit: exit_rx,
                events: StdMutex::new(Some(events_rx)),
                stderr_log,
                log_ring,
                stderr_done: stderr_done_rx,
                lifecycle: Mutex::new(()),
                stdout_task: tasks.stdout,
                stderr_task: tasks.stderr,
                monitor_task: tasks.monitor,
            }),
            other => {
                let stderr_tail = abandon_start(
                    &control_tx,
                    &exit_rx,
                    &stderr_done_rx,
                    &stderr_log,
                    &mut tasks,
                    &timeouts,
                )
                .await;
                drop(control_tx);
                Err(match other {
                    StartOutcome::TimedOut => SupervisorError::StartTimeout {
                        program,
                        timeout: timeouts.start,
                        stderr_tail,
                    },
                    StartOutcome::Exited(exit) => SupervisorError::ExitedBeforeReady {
                        program,
                        exit,
                        stderr_tail,
                    },
                    StartOutcome::StdoutClosed => SupervisorError::ReadyStreamClosed {
                        program,
                        stderr_tail,
                    },
                    StartOutcome::ExitLost => SupervisorError::Wait {
                        program,
                        message: "the process monitor ended without reporting an exit status"
                            .to_owned(),
                    },
                    StartOutcome::Ready(_) => unreachable!(),
                })
            }
        }
    }

    /// Spawn the profile held by `launch` and wait for READY.
    pub async fn from_launch(
        launch: &EngineLaunch,
        timeouts: SupervisorTimeouts,
    ) -> Result<Self, SupervisorError> {
        Self::start(launch.profile.clone(), timeouts).await
    }

    /// Spawn the profile held by `launch` and wait for READY.
    pub async fn start_launch(
        launch: EngineLaunch,
        timeouts: SupervisorTimeouts,
    ) -> Result<Self, SupervisorError> {
        Self::start(launch.profile, timeouts).await
    }

    /// The READY record that completed the handshake.
    pub fn ready(&self) -> &Ready {
        &self.ready
    }

    /// The executable path as a display string.
    pub fn program(&self) -> &str {
        &self.program
    }

    /// The child's process id, when the OS reported one at spawn.
    pub fn pid(&self) -> Option<u32> {
        self.pid
    }

    /// The configured timeouts.
    pub fn timeouts(&self) -> &SupervisorTimeouts {
        &self.timeouts
    }

    /// Take the event receiver. It can be taken once; later calls return
    /// `None`. The channel closes after stdout and stderr both reach EOF.
    pub fn take_events(&self) -> Option<mpsc::UnboundedReceiver<Event>> {
        self.events.lock().ok().and_then(|mut slot| slot.take())
    }

    /// The retained stderr diagnostics, oldest first (at most
    /// [`STDERR_TAIL_LIMIT`] lines).
    pub fn stderr_tail(&self) -> Vec<String> {
        snapshot_stderr(&self.stderr_log)
    }

    /// Retained diagnostics from both pipes, oldest first (at most
    /// [`LOG_TAIL_LIMIT`] lines). Stderr lines are the same ones exposed by
    /// [`Supervisor::stderr_tail`]; stdout entries are protocol lines that
    /// parsed as [`Event::Log`].
    pub fn logs(&self) -> Vec<LogLine> {
        snapshot_logs(&self.log_ring)
    }

    /// The child's exit facts once the monitor has observed them.
    pub fn exit_info(&self) -> Option<ExitInfo> {
        self.exit.borrow().clone()
    }

    /// A watch receiver that changes when the child exits.
    pub fn exit_watch(&self) -> watch::Receiver<Option<ExitInfo>> {
        self.exit.clone()
    }

    /// Send one command line (without adding a second newline) and flush it.
    ///
    /// `command` must be non-empty and contain no `\n` or `\r`.
    pub async fn send_command(&self, command: &str) -> Result<(), SupervisorError> {
        if command.is_empty() {
            return Err(SupervisorError::InvalidCommand(
                "command is empty".to_owned(),
            ));
        }
        if command.contains(['\n', '\r']) {
            return Err(SupervisorError::InvalidCommand(
                "command must be a single line".to_owned(),
            ));
        }
        if let Some(exit) = self.exit_info() {
            self.wait_for_stderr().await;
            return Err(self.exited_error(exit));
        }

        let mut guard = self.stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            return Err(SupervisorError::Write {
                program: self.program.clone(),
                message: "stdin is closed; the engine was stopped".to_owned(),
            });
        };
        let result = async {
            stdin.write_all(command.as_bytes()).await?;
            stdin.write_all(b"\n").await?;
            stdin.flush().await
        }
        .await;
        match result {
            Ok(()) => Ok(()),
            Err(error) => {
                drop(guard);
                self.wait_for_stderr().await;
                Err(self.write_error(&error))
            }
        }
    }

    /// Build and send `GEN <max_new> <id>,<id>,...`.
    pub async fn generate(&self, max_new: u32, token_ids: &[i64]) -> Result<(), SupervisorError> {
        let ids = token_ids
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        self.send_command(&format!("GEN {max_new} {ids}")).await
    }

    /// Send a bare `STOP` line (a request ends at its next engine step).
    pub async fn send_stop(&self) -> Result<(), SupervisorError> {
        self.send_command("STOP").await
    }

    /// Send a bare `QUIT` line (the engine exits on its own).
    pub async fn send_quit(&self) -> Result<(), SupervisorError> {
        self.send_command("QUIT").await
    }

    /// Wait for the child to exit. Returns `Ok` only for a clean exit; a
    /// non-zero code or signal becomes [`SupervisorError::Exited`] with the
    /// captured stderr tail.
    pub async fn wait(&self) -> Result<ExitInfo, SupervisorError> {
        let exit = self
            .wait_for_exit_value(None)
            .await
            .ok_or_else(|| SupervisorError::Wait {
                program: self.program.clone(),
                message: "the process monitor ended without reporting an exit status".to_owned(),
            })?;
        self.wait_for_stderr().await;
        if exit.success() {
            Ok(exit)
        } else {
            Err(self.exited_error(exit))
        }
    }

    /// Wait at most `timeout` for the child to exit, returning its facts when
    /// the monitor has observed them.
    pub async fn wait_for_exit(&self, timeout: Duration) -> Option<ExitInfo> {
        self.wait_for_exit_value(Some(timeout)).await
    }

    /// End the engine like the reference shutdown sequence:
    ///
    /// 1. write `STOP`, `QUIT` and close stdin, then wait `timeouts.stop`;
    /// 2. terminate, then wait `timeouts.terminate`;
    /// 3. kill, then wait `timeouts.kill`;
    /// 4. report [`SupervisorError::Stuck`] if it still runs.
    ///
    /// Any exit during the sequence is returned as `Ok(ExitInfo)`; inspect
    /// [`ExitInfo::success`] to tell a clean quit from a crash.
    pub async fn stop(&self) -> Result<ExitInfo, SupervisorError> {
        let _lifecycle = self.lifecycle.lock().await;
        let exit = self.stop_inner().await?;
        self.wait_for_stderr().await;
        Ok(exit)
    }

    async fn stop_inner(&self) -> Result<ExitInfo, SupervisorError> {
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }

        // STOP first, then QUIT, then EOF on stdin, as the reference's
        // close() does: the engine's stdin reader must see EOF.
        {
            let mut guard = self.stdin.lock().await;
            if let Some(mut stdin) = guard.take() {
                let _ = async {
                    stdin.write_all(b"STOP\nQUIT\n").await?;
                    stdin.flush().await
                }
                .await;
                // `stdin` is dropped here, closing the pipe.
            }
        }

        if let Some(exit) = self.wait_for_exit_value(Some(self.timeouts.stop)).await {
            return Ok(exit);
        }
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }

        self.request_process_command(ProcessCommand::Terminate)?;
        if let Some(exit) = self
            .wait_for_exit_value(Some(self.timeouts.terminate))
            .await
        {
            return Ok(exit);
        }
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }

        self.request_process_command(ProcessCommand::Kill)?;
        if let Some(exit) = self.wait_for_exit_value(Some(self.timeouts.kill)).await {
            return Ok(exit);
        }
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }
        self.wait_for_stderr().await;
        Err(SupervisorError::Stuck {
            program: self.program.clone(),
            phase: "kill",
            timeout: self.timeouts.kill,
            stderr_tail: self.stderr_tail(),
        })
    }

    /// Kill the child immediately and wait `timeouts.kill` for its exit.
    ///
    /// Returns the already observed exit when the engine has ended.
    pub async fn kill(&self) -> Result<ExitInfo, SupervisorError> {
        let _lifecycle = self.lifecycle.lock().await;
        let exit = self.kill_inner().await?;
        self.wait_for_stderr().await;
        Ok(exit)
    }

    async fn kill_inner(&self) -> Result<ExitInfo, SupervisorError> {
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }
        self.request_process_command(ProcessCommand::Kill)?;
        if let Some(exit) = self.wait_for_exit_value(Some(self.timeouts.kill)).await {
            return Ok(exit);
        }
        if let Some(exit) = self.exit_info() {
            return Ok(exit);
        }
        self.wait_for_stderr().await;
        Err(SupervisorError::Stuck {
            program: self.program.clone(),
            phase: "kill",
            timeout: self.timeouts.kill,
            stderr_tail: self.stderr_tail(),
        })
    }

    async fn wait_for_exit_value(&self, timeout: Option<Duration>) -> Option<ExitInfo> {
        wait_exit_watch(self.exit.clone(), timeout).await
    }

    async fn wait_for_stderr(&self) {
        wait_watch_true(self.stderr_done.clone(), STDERR_DRAIN_WAIT).await;
    }

    fn exited_error(&self, exit: ExitInfo) -> SupervisorError {
        SupervisorError::Exited {
            program: self.program.clone(),
            exit,
            stderr_tail: self.stderr_tail(),
        }
    }

    fn write_error(&self, error: &std::io::Error) -> SupervisorError {
        let mut message = error.to_string();
        if let Some(exit) = self.exit_info() {
            message.push_str(&format!("; the engine {}", exit.description));
        }
        SupervisorError::Write {
            program: self.program.clone(),
            message,
        }
    }

    fn request_process_command(&self, command: ProcessCommand) -> Result<(), SupervisorError> {
        if self.process_control.send(command).is_ok() {
            return Ok(());
        }
        if self.exit_info().is_some() {
            // The monitor already published the exit; the caller's next wait
            // sees it immediately.
            return Ok(());
        }
        Err(SupervisorError::Wait {
            program: self.program.clone(),
            message: "the process monitor is not running".to_owned(),
        })
    }
}

impl fmt::Debug for Supervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Supervisor")
            .field("program", &self.program)
            .field("pid", &self.pid)
            .field("ready", &self.ready)
            .finish_non_exhaustive()
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        // The monitor owns the Child; ask it to kill and also abort the tasks.
        // Aborting drops the Child, whose kill_on_drop(true) is the backstop.
        let _ = self.process_control.send(ProcessCommand::Kill);
        self.stdout_task.abort();
        self.stderr_task.abort();
        self.monitor_task.abort();
    }
}

/// Append one log line to a bounded diagnostic ring.
fn push_log(ring: &Arc<StdMutex<VecDeque<LogLine>>>, source: Stream, line: String) {
    if let Ok(mut ring) = ring.lock() {
        if ring.len() >= LOG_TAIL_LIMIT {
            ring.pop_front();
        }
        ring.push_back(LogLine { source, line });
    }
}

/// Append one stderr line to the bounded stderr ring.
fn push_stderr(log: &Arc<StdMutex<VecDeque<String>>>, line: String) {
    if let Ok(mut log) = log.lock() {
        if log.len() >= STDERR_TAIL_LIMIT {
            log.pop_front();
        }
        log.push_back(line);
    }
}

/// Forward stdout events, publishing READY on the handshake channel first.
fn forward_stdout_events(
    events: Vec<Event>,
    sender: &mpsc::UnboundedSender<Event>,
    ready: &mut Option<oneshot::Sender<Ready>>,
    log_ring: &Arc<StdMutex<VecDeque<LogLine>>>,
) {
    for event in events {
        if let Event::Ready(value) = &event {
            if let Some(handshake) = ready.take() {
                let _ = handshake.send(value.clone());
            }
        }
        if let Event::Log { source, line } = &event {
            push_log(log_ring, *source, line.clone());
        }
        // A dropped event receiver must not stop pipe draining: otherwise the
        // engine could block on a full stdout pipe during shutdown.
        let _ = sender.send(event);
    }
}

async fn read_stdout(
    mut stdout: ChildStdout,
    sender: mpsc::UnboundedSender<Event>,
    ready: oneshot::Sender<Ready>,
    log_ring: Arc<StdMutex<VecDeque<LogLine>>>,
) {
    let mut ready = Some(ready);
    let mut parser = ProtocolParser::new();
    let mut buffer = [0u8; 8192];
    loop {
        match stdout.read(&mut buffer).await {
            Ok(0) => break,
            Ok(count) => {
                let events = parser.feed(&buffer[..count]);
                forward_stdout_events(events, &sender, &mut ready, &log_ring);
            }
            Err(error) => {
                let line = format!("engine stdout read failed: {error}");
                push_log(&log_ring, Stream::Stdout, line.clone());
                let _ = sender.send(Event::Log {
                    source: Stream::Stdout,
                    line,
                });
                break;
            }
        }
    }
    let events = parser.finish();
    forward_stdout_events(events, &sender, &mut ready, &log_ring);
}

fn forward_stderr_events(
    events: Vec<Event>,
    sender: &mpsc::UnboundedSender<Event>,
    log: &Arc<StdMutex<VecDeque<String>>>,
    log_ring: &Arc<StdMutex<VecDeque<LogLine>>>,
) {
    for event in events {
        if let Event::Log { source, line } = &event {
            push_stderr(log, line.clone());
            push_log(log_ring, *source, line.clone());
        }
        let _ = sender.send(event);
    }
}

async fn read_stderr(
    mut stderr: ChildStderr,
    sender: mpsc::UnboundedSender<Event>,
    log: Arc<StdMutex<VecDeque<String>>>,
    done: watch::Sender<bool>,
    log_ring: Arc<StdMutex<VecDeque<LogLine>>>,
) {
    let mut parser = ProtocolParser::new();
    let mut buffer = [0u8; 8192];
    loop {
        match stderr.read(&mut buffer).await {
            Ok(0) => break,
            Ok(count) => {
                let events = parser.feed_stderr(&buffer[..count]);
                forward_stderr_events(events, &sender, &log, &log_ring);
            }
            Err(error) => {
                let line = format!("engine stderr read failed: {error}");
                push_stderr(&log, line.clone());
                push_log(&log_ring, Stream::Stderr, line.clone());
                let _ = sender.send(Event::Log {
                    source: Stream::Stderr,
                    line,
                });
                break;
            }
        }
    }
    let events = parser.finish_stderr();
    forward_stderr_events(events, &sender, &log, &log_ring);
    let _ = done.send(true);
}

async fn monitor_process(
    mut child: Child,
    pid: Option<u32>,
    mut commands: mpsc::UnboundedReceiver<ProcessCommand>,
    exit: watch::Sender<Option<ExitInfo>>,
) {
    let mut commands_open = true;
    loop {
        if commands_open {
            tokio::select! {
                _ = tokio::time::sleep(EXIT_POLL_INTERVAL) => {}
                command = commands.recv() => {
                    let command = match command {
                        Some(command) => command,
                        None => {
                            // The supervisor handle is gone; make sure the
                            // process does not outlive the monitor.
                            commands_open = false;
                            ProcessCommand::Kill
                        }
                    };
                    // Reap an already-exited child before signalling. The pid
                    // stays reserved until try_wait reaps it, so this both
                    // avoids signalling a zombie and prevents touching a
                    // later process that reused the number.
                    match child.try_wait() {
                        Ok(Some(status)) => {
                            let _ = exit.send(Some(ExitInfo::from_status(status)));
                            return;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let _ = exit.send(Some(ExitInfo::unavailable(format!(
                                "could not read the exit status: {error}"
                            ))));
                            return;
                        }
                    }
                    match command {
                        ProcessCommand::Terminate => request_terminate(&mut child, pid),
                        ProcessCommand::Kill => request_kill(&mut child, pid),
                    }
                }
            }
        } else {
            tokio::time::sleep(EXIT_POLL_INTERVAL).await;
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = exit.send(Some(ExitInfo::from_status(status)));
                return;
            }
            Ok(None) => {}
            Err(error) => {
                let _ = exit.send(Some(ExitInfo::unavailable(format!(
                    "could not read the exit status: {error}"
                ))));
                return;
            }
        }
    }
}

#[cfg(unix)]
fn request_terminate(child: &mut Child, pid: Option<u32>) {
    // tokio::process::Child exposes SIGKILL only; the terminate step of the
    // reference close() is SIGTERM. `kill(2)` is in libc, which std links on
    // every Unix target, so no extra dependency is needed.
    let _ = child;
    if let Some(pid) = pid {
        let _ = send_unix_signal(pid, SIGTERM);
    }
}

#[cfg(windows)]
fn request_terminate(child: &mut Child, pid: Option<u32>) {
    // Windows has no SIGTERM. `taskkill` without /F is the command-line
    // graceful-close equivalent; fall back to TerminateProcess when it cannot
    // be started.
    if let Some(pid) = pid {
        if spawn_taskkill(pid, false) {
            return;
        }
    }
    let _ = child.start_kill();
}

#[cfg(not(any(unix, windows)))]
fn request_terminate(child: &mut Child, _pid: Option<u32>) {
    let _ = child.start_kill();
}

#[cfg(unix)]
fn request_kill(child: &mut Child, _pid: Option<u32>) {
    let _ = child.start_kill();
}

#[cfg(windows)]
fn request_kill(child: &mut Child, pid: Option<u32>) {
    // /T also ends children started by a wrapper engine; /F is the forced
    // kill. Fall back to TerminateProcess if taskkill cannot be started.
    if let Some(pid) = pid {
        if spawn_taskkill(pid, true) {
            return;
        }
    }
    let _ = child.start_kill();
}

#[cfg(not(any(unix, windows)))]
fn request_kill(child: &mut Child, _pid: Option<u32>) {
    let _ = child.start_kill();
}

#[cfg(windows)]
fn spawn_taskkill(pid: u32, force: bool) -> bool {
    let pid = pid.to_string();
    let mut command = std::process::Command::new("taskkill");
    command.arg("/PID").arg(&pid).arg("/T");
    if force {
        command.arg("/F");
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command.spawn().is_ok()
}

#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
fn send_unix_signal(pid: u32, signal: i32) -> std::io::Result<()> {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    // SAFETY: `kill` has no memory-safety preconditions; the pid came from the
    // live Child this supervisor has not reaped yet.
    let result = unsafe { kill(pid as i32, signal) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Wait for READY, for stdout EOF, or for the monitor to publish an exit.
///
/// The monitor can observe an exit before the stdout reader has consumed the
/// READY line still sitting in the pipe, so an exit does not end the wait: the
/// oneshot resolves once READY arrives or the reader reaches EOF.
async fn wait_for_ready(
    mut ready: oneshot::Receiver<Ready>,
    mut exit: watch::Receiver<Option<ExitInfo>>,
) -> StartOutcome {
    loop {
        tokio::select! {
            result = &mut ready => {
                return match result {
                    Ok(ready) => StartOutcome::Ready(ready),
                    Err(_) => {
                        // Stdout closed without READY. The process may be
                        // exiting right now (its exit status follows the pipe
                        // EOF), so give the monitor a bounded moment to
                        // publish it like the reference's wait after EOF.
                        match wait_exit_watch(exit.clone(), Some(READY_EOF_EXIT_WAIT)).await {
                            Some(exit) => StartOutcome::Exited(exit),
                            None => StartOutcome::StdoutClosed,
                        }
                    }
                };
            }
            changed = exit.changed() => {
                if changed.is_err() {
                    // The monitor can publish the exit and drop its sender in
                    // the same poll; read the retained watch value before
                    // treating sender closure as a lost exit status.
                    if let Some(info) = exit.borrow().clone() {
                        return StartOutcome::Exited(info);
                    }
                    // The monitor is gone without necessarily having sent an
                    // exit; the READY channel still tells us how stdout ended.
                    return match (&mut ready).await {
                        Ok(ready) => StartOutcome::Ready(ready),
                        Err(_) => StartOutcome::ExitLost,
                    };
                }
            }
        }
    }
}

async fn wait_exit_watch(
    mut exit: watch::Receiver<Option<ExitInfo>>,
    timeout: Option<Duration>,
) -> Option<ExitInfo> {
    let wait = async {
        loop {
            if let Some(info) = exit.borrow_and_update().clone() {
                return Some(info);
            }
            if exit.changed().await.is_err() {
                return exit.borrow().clone();
            }
        }
    };
    match timeout {
        Some(limit) => tokio::time::timeout(limit, wait).await.ok().flatten(),
        None => wait.await,
    }
}

async fn wait_watch_true(mut done: watch::Receiver<bool>, timeout: Duration) {
    if *done.borrow_and_update() {
        return;
    }
    let wait = async {
        loop {
            if done.changed().await.is_err() {
                return;
            }
            if *done.borrow_and_update() {
                return;
            }
        }
    };
    let _ = tokio::time::timeout(timeout, wait).await;
}

/// Kill a child whose READY handshake failed, drain its stderr for the error
/// message, then stop the background tasks.
async fn abandon_start(
    control: &mpsc::UnboundedSender<ProcessCommand>,
    exit: &watch::Receiver<Option<ExitInfo>>,
    stderr_done: &watch::Receiver<bool>,
    stderr_log: &Arc<StdMutex<VecDeque<String>>>,
    tasks: &mut TaskHandles,
    timeouts: &SupervisorTimeouts,
) -> Vec<String> {
    let already_exited = exit.borrow().is_some();
    if !already_exited {
        let _ = control.send(ProcessCommand::Kill);
        let _ = wait_exit_watch(exit.clone(), Some(timeouts.kill)).await;
    }
    wait_watch_true(stderr_done.clone(), STDERR_DRAIN_WAIT).await;
    let tail = snapshot_stderr(stderr_log);
    tasks.abort();
    tail
}

fn snapshot_stderr(log: &Arc<StdMutex<VecDeque<String>>>) -> Vec<String> {
    log.lock()
        .map(|log| log.iter().cloned().collect())
        .unwrap_or_default()
}

fn snapshot_logs(ring: &Arc<StdMutex<VecDeque<LogLine>>>) -> Vec<LogLine> {
    ring.lock()
        .map(|ring| ring.iter().cloned().collect())
        .unwrap_or_default()
}

/// Lifecycle state of one engine in an [`EnginePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineState {
    /// READY was reported and no exit has been observed.
    Running,
    /// The pool requested a stop or kill and the engine has not exited yet.
    Stopping,
    /// The engine exited after the pool requested its stop or kill.
    Stopped,
    /// The engine exited on its own.
    Exited,
    /// The last stop/kill request exceeded its wait; the process may still run.
    Stuck,
}

impl EngineState {
    /// Lower-case state word for logs and displays.
    pub const fn as_str(self) -> &'static str {
        match self {
            EngineState::Running => "running",
            EngineState::Stopping => "stopping",
            EngineState::Stopped => "stopped",
            EngineState::Exited => "exited",
            EngineState::Stuck => "stuck",
        }
    }
}

impl fmt::Display for EngineState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A snapshot of one pooled engine for status listings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineStatus {
    /// Pool-assigned id.
    pub id: EngineId,
    /// Caller-supplied label.
    pub name: String,
    /// Engine executable path.
    pub program: String,
    /// Child process id at spawn, when the OS reported one.
    pub pid: Option<u32>,
    /// Lifecycle state at the time of the snapshot.
    pub state: EngineState,
    /// The READY record from the start handshake.
    pub ready: Ready,
    /// Exit facts once observed (including a crash).
    pub exit: Option<ExitInfo>,
    /// Retained stderr diagnostics.
    pub stderr_tail: Vec<String>,
    /// Retained log lines from both pipes.
    pub logs: Vec<LogLine>,
}

#[derive(Debug)]
struct PoolEntry {
    name: String,
    supervisor: Arc<Supervisor>,
    stop_requested: bool,
    stuck: bool,
}

impl PoolEntry {
    fn state(&self, exit_observed: bool) -> EngineState {
        if self.stuck {
            return EngineState::Stuck;
        }
        if exit_observed {
            return if self.stop_requested {
                EngineState::Stopped
            } else {
                EngineState::Exited
            };
        }
        if self.stop_requested {
            EngineState::Stopping
        } else {
            EngineState::Running
        }
    }

    /// Mark a stop request only while the engine has no recorded exit, so an
    /// engine that already crashed keeps reporting `Exited`.
    fn mark_stopping(&mut self) {
        if self.supervisor.exit_info().is_none() {
            self.stop_requested = true;
        }
    }

    fn record_result(&mut self, result: &EngineResult) {
        self.stuck = matches!(result, Err(SupervisorError::Stuck { .. }));
    }

    fn status(&self, id: EngineId) -> EngineStatus {
        let exit = self.supervisor.exit_info();
        EngineStatus {
            id,
            name: self.name.clone(),
            program: self.supervisor.program().to_owned(),
            pid: self.supervisor.pid(),
            state: self.state(exit.is_some()),
            ready: self.supervisor.ready().clone(),
            exit,
            stderr_tail: self.supervisor.stderr_tail(),
            logs: self.supervisor.logs(),
        }
    }
}

/// A set of independently started engines with one lifecycle owner.
///
/// Each entry keeps its own [`Supervisor`], READY record, exit status, event
/// receiver and logs. Control methods take `&mut self`, so the pool is a plain
/// owner; use [`EnginePool::supervisor`] to obtain a clonable handle for
/// concurrent command/event work. Engines that fail to start are cleaned up by
/// [`Supervisor::start`] and never enter the pool.
///
/// Dropping the pool starts one background task per still-running engine that
/// runs [`Supervisor::stop`] (graceful `STOP`/`QUIT`, then terminate, then
/// kill) when a Tokio runtime is current. Without a runtime, or if that task
/// is cancelled, dropping each [`Supervisor`] kills its child immediately via
/// its `kill_on_drop` child and task-abort path.
#[derive(Debug)]
pub struct EnginePool {
    entries: BTreeMap<EngineId, PoolEntry>,
    next_id: EngineId,
    default_timeouts: SupervisorTimeouts,
}

impl Default for EnginePool {
    fn default() -> Self {
        Self::new()
    }
}

impl EnginePool {
    /// An empty pool using the default [`SupervisorTimeouts`].
    pub fn new() -> Self {
        Self::with_timeouts(SupervisorTimeouts::default())
    }

    /// An empty pool whose [`EnginePool::start`] calls use `default_timeouts`.
    pub fn with_timeouts(default_timeouts: SupervisorTimeouts) -> Self {
        Self {
            entries: BTreeMap::new(),
            next_id: 1,
            default_timeouts,
        }
    }

    /// The timeouts used by calls that do not pass explicit ones.
    pub fn default_timeouts(&self) -> &SupervisorTimeouts {
        &self.default_timeouts
    }

    /// Number of managed engines, including exited ones not yet removed.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the pool manages no engines.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Engine ids in listing order.
    pub fn ids(&self) -> Vec<EngineId> {
        self.entries.keys().copied().collect()
    }

    /// The first engine with this label, if any.
    pub fn find(&self, name: &str) -> Option<EngineId> {
        self.entries
            .iter()
            .find_map(|(id, entry)| (entry.name == name).then_some(*id))
    }

    /// Take ownership of an already-started supervisor.
    pub fn adopt(&mut self, name: impl Into<String>, supervisor: Supervisor) -> EngineId {
        let id = self.next_id;
        self.next_id += 1;
        self.entries.insert(
            id,
            PoolEntry {
                name: name.into(),
                supervisor: Arc::new(supervisor),
                stop_requested: false,
                stuck: false,
            },
        );
        id
    }

    /// Start `profile` with the pool's default timeouts and wait for READY.
    pub async fn start(
        &mut self,
        name: impl Into<String>,
        profile: EngineProfile,
    ) -> Result<EngineId, SupervisorError> {
        let timeouts = self.default_timeouts.clone();
        self.start_with_timeouts(name, profile, timeouts).await
    }

    /// Start `profile` with explicit timeouts and wait for READY.
    pub async fn start_with_timeouts(
        &mut self,
        name: impl Into<String>,
        profile: EngineProfile,
        timeouts: SupervisorTimeouts,
    ) -> Result<EngineId, SupervisorError> {
        let supervisor = Supervisor::start(profile, timeouts).await?;
        Ok(self.adopt(name, supervisor))
    }

    /// Start the profile held by `launch` with the pool's default timeouts.
    pub async fn start_launch(
        &mut self,
        name: impl Into<String>,
        launch: &EngineLaunch,
    ) -> Result<EngineId, SupervisorError> {
        let timeouts = self.default_timeouts.clone();
        self.start_launch_with_timeouts(name, launch, timeouts)
            .await
    }

    /// Start the profile held by `launch` with explicit timeouts.
    pub async fn start_launch_with_timeouts(
        &mut self,
        name: impl Into<String>,
        launch: &EngineLaunch,
        timeouts: SupervisorTimeouts,
    ) -> Result<EngineId, SupervisorError> {
        self.start_with_timeouts(name, launch.profile.clone(), timeouts)
            .await
    }

    /// A clonable supervisor handle for commands, events and exit watches.
    pub fn supervisor(&self, id: EngineId) -> Option<Arc<Supervisor>> {
        self.entries
            .get(&id)
            .map(|entry| Arc::clone(&entry.supervisor))
    }

    /// Take this engine's event receiver (once) for token/event streaming.
    pub fn take_events(&self, id: EngineId) -> Option<mpsc::UnboundedReceiver<Event>> {
        self.entries
            .get(&id)
            .and_then(|entry| entry.supervisor.take_events())
    }

    /// The retained log lines (stdout protocol logs and stderr) of one engine.
    pub fn logs(&self, id: EngineId) -> Option<Vec<LogLine>> {
        self.entries.get(&id).map(|entry| entry.supervisor.logs())
    }

    /// The retained stderr diagnostics of one engine.
    pub fn stderr_tail(&self, id: EngineId) -> Option<Vec<String>> {
        self.entries
            .get(&id)
            .map(|entry| entry.supervisor.stderr_tail())
    }

    /// A snapshot of one engine's status and logs.
    pub fn status(&self, id: EngineId) -> Option<EngineStatus> {
        self.entries.get(&id).map(|entry| entry.status(id))
    }

    /// Snapshots of every managed engine in id order.
    pub fn statuses(&self) -> Vec<EngineStatus> {
        self.entries
            .iter()
            .map(|(&id, entry)| entry.status(id))
            .collect()
    }

    /// Gracefully stop one engine and record the outcome.
    pub async fn stop(&mut self, id: EngineId) -> Result<ExitInfo, SupervisorError> {
        let supervisor = {
            let entry = self
                .entries
                .get_mut(&id)
                .ok_or(SupervisorError::UnknownEngine(id))?;
            entry.mark_stopping();
            Arc::clone(&entry.supervisor)
        };
        let result = supervisor.stop().await;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.record_result(&result);
        }
        result
    }

    /// Kill one engine immediately and record the outcome.
    pub async fn kill(&mut self, id: EngineId) -> Result<ExitInfo, SupervisorError> {
        let supervisor = {
            let entry = self
                .entries
                .get_mut(&id)
                .ok_or(SupervisorError::UnknownEngine(id))?;
            entry.mark_stopping();
            Arc::clone(&entry.supervisor)
        };
        let result = supervisor.kill().await;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.record_result(&result);
        }
        result
    }

    /// Gracefully stop every engine in id order (concurrently, with each
    /// engine's own timeouts) and return the results sorted by id.
    pub async fn stop_all(&mut self) -> Vec<(EngineId, EngineResult)> {
        self.close_all(false).await
    }

    /// Kill every engine immediately (concurrently) and return the results
    /// sorted by id.
    pub async fn kill_all(&mut self) -> Vec<(EngineId, EngineResult)> {
        self.close_all(true).await
    }

    /// Alias for [`EnginePool::stop_all`].
    pub async fn shutdown(&mut self) -> Vec<(EngineId, EngineResult)> {
        self.stop_all().await
    }

    async fn close_all(&mut self, forced: bool) -> Vec<(EngineId, EngineResult)> {
        let jobs = self
            .entries
            .iter_mut()
            .map(|(&id, entry)| {
                entry.mark_stopping();
                (id, Arc::clone(&entry.supervisor))
            })
            .collect::<Vec<_>>();
        let mut handles = Vec::with_capacity(jobs.len());
        for (id, supervisor) in jobs {
            let handle = tokio::spawn(async move {
                let result = if forced {
                    supervisor.kill().await
                } else {
                    supervisor.stop().await
                };
                (id, result)
            });
            handles.push((id, handle));
        }
        let mut results = Vec::with_capacity(handles.len());
        for (id, handle) in handles {
            let result = match handle.await {
                Ok((_, result)) => result,
                Err(error) => Err(SupervisorError::Wait {
                    program: format!("engine {id}"),
                    message: format!("the close task failed: {error}"),
                }),
            };
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.record_result(&result);
            }
            results.push((id, result));
        }
        results.sort_by_key(|(id, _)| *id);
        results
    }

    /// Remove an engine from the pool without stopping it. The returned
    /// supervisor keeps its child alive until it is stopped or dropped.
    pub fn remove(&mut self, id: EngineId) -> Option<Arc<Supervisor>> {
        self.entries.remove(&id).map(|entry| entry.supervisor)
    }
}

impl Drop for EnginePool {
    fn drop(&mut self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            // No runtime can drive async shutdown. Dropping the entries drops
            // each Arc<Supervisor>, whose Drop kills its child.
            return;
        };
        for entry in self.entries.values() {
            if entry.supervisor.exit_info().is_some() {
                continue;
            }
            let supervisor = Arc::clone(&entry.supervisor);
            handle.spawn(async move {
                let _ = supervisor.stop().await;
            });
        }
    }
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

fn write_stderr_tail(f: &mut fmt::Formatter<'_>, tail: &[String]) -> fmt::Result {
    if let Some(line) = tail
        .iter()
        .rev()
        .map(|line| line.trim())
        .find(|line| !line.is_empty())
    {
        write!(f, "; stderr: {}", clip(line, 400))?;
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

#[cfg(unix)]
fn exit_signal(status: &ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

#[cfg(not(unix))]
fn exit_signal(_status: &ExitStatus) -> Option<i32> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use crate::boundary::Backend;
    use crate::launch::RunConfig;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    /// A fake engine emitted READY, answers GEN with two tokens and DONE, and
    /// exits 0 on QUIT.
    const COOPERATIVE_ENGINE: &str = r#"#!/bin/sh
echo "booting fake engine" >&2
printf 'INFO engine=fake\n'
printf 'READY 4096 stop hold\n'
while IFS= read -r line; do
  case "$line" in
    GEN\ *)
      printf 'T 11\nT 12\n'
      printf 'DONE 2 4 1.0 2.0 stop\n'
      ;;
    STOP)
      ;;
    QUIT)
      exit 0
      ;;
  esac
done
exit 0
"#;

    /// Starts, prints READY, and exits non-zero after a short delay.
    const CRASH_AFTER_READY: &str = r#"
import sys, time
sys.stdout.write("READY 4096\n")
sys.stdout.flush()
sys.stderr.write("fatal: fake crash\n")
sys.stderr.flush()
time.sleep(0.1)
sys.exit(7)
"#;

    /// Exits before it can report READY.
    const CRASH_BEFORE_READY: &str = r#"
import sys
sys.stderr.write("cannot load fake model\n")
sys.stderr.flush()
sys.exit(3)
"#;

    /// Prints diagnostics and never reports READY.
    const NEVER_READY: &str = r#"
import sys, time
sys.stderr.write("still loading\n")
sys.stderr.flush()
time.sleep(30)
"#;

    /// Prints READY, ignores SIGTERM and ignores stdin, so stopping it must
    /// escalate through terminate to kill.
    const STUBBORN_ENGINE: &str = r#"
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.write("READY 2048\n")
sys.stdout.flush()
sys.stderr.write("stubborn fake engine\n")
sys.stderr.flush()
while True:
    time.sleep(0.05)
"#;

    /// Handles SIGTERM by writing a marker and exiting cleanly; stdin is
    /// ignored, so graceful stopping must fall through to the terminate step.
    const SIGTERM_HANDLER_ENGINE: &str = r#"
import os, signal, sys, time
received = []
def on_term(signum, frame):
    received.append(signum)
signal.signal(signal.SIGTERM, on_term)
sys.stdout.write("READY 3072\n")
sys.stdout.flush()
sys.stderr.write("sigterm fake engine\n")
sys.stderr.flush()
while not received:
    time.sleep(0.02)
with open(os.environ["BITINF_TERM_MARKER"], "w") as marker:
    marker.write("term %d\n" % received[0])
sys.exit(0)
"#;

    /// A small shell engine with its own context and token, a stdout protocol
    /// log line, and an optional marker written when it handles QUIT.
    fn shell_engine(context: u32, token: i64) -> String {
        format!(
            r#"#!/bin/sh
echo "engine-{context} starting" >&2
printf 'stdout diagnostic {context}\n'
printf 'READY {context} stop\n'
while IFS= read -r line; do
  case "$line" in
    GEN\ *)
      printf 'T {token}\n'
      printf 'DONE 1 3 1.0 2.0 stop\n'
      ;;
    STOP)
      ;;
    QUIT)
      if [ -n "$BITINF_QUIT_MARKER" ]; then printf 'quit\n' > "$BITINF_QUIT_MARKER"; fi
      exit 0
      ;;
  esac
done
exit 0
"#
        )
    }

    struct ScriptFile {
        dir: PathBuf,
        path: PathBuf,
    }

    impl ScriptFile {
        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for ScriptFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn script(name: &str, body: &str) -> ScriptFile {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "bitinf-supervisor-{}-{}-{}",
            std::process::id(),
            stamp,
            NEXT_DIR.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).expect("create fixture directory");
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write fake engine");
        ScriptFile { dir, path }
    }

    fn executable_script(name: &str, body: &str) -> ScriptFile {
        use std::os::unix::fs::PermissionsExt;
        let file = script(name, body);
        std::fs::set_permissions(file.path(), std::fs::Permissions::from_mode(0o755))
            .expect("make the fake engine executable");
        file
    }

    fn python_profile(file: &ScriptFile) -> EngineProfile {
        EngineProfile {
            program: PathBuf::from("python3"),
            args: vec![file.path().to_string_lossy().into_owned()],
            env: BTreeMap::new(),
            cwd: None,
            timeout: None,
        }
    }

    fn shell_profile(file: &ScriptFile) -> EngineProfile {
        EngineProfile {
            program: file.path().to_path_buf(),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            timeout: None,
        }
    }

    fn test_timeouts() -> SupervisorTimeouts {
        SupervisorTimeouts {
            start: Duration::from_secs(5),
            stop: Duration::from_secs(2),
            terminate: Duration::from_secs(1),
            kill: Duration::from_secs(2),
        }
    }

    async fn wait_for<F>(mut condition: F, what: &str)
    where
        F: FnMut() -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn start_launch_reads_ready_streams_tokens_and_stops_cleanly() {
        let engine = executable_script("fake-engine.sh", COOPERATIVE_ENGINE);
        let config = RunConfig::new(
            engine.path(),
            "/unused/tokenizer",
            [] as [&str; 0],
            Backend::Cpu,
        );
        let launch = config.build_launch().expect("launch builds");
        let supervisor = Supervisor::from_launch(&launch, test_timeouts())
            .await
            .expect("fake engine starts");

        assert_eq!(supervisor.ready().context, 4096);
        assert!(supervisor.ready().can_stop);
        assert!(supervisor.ready().can_hold);
        assert!(!supervisor.ready().can_hold_batch);
        assert!(supervisor.pid().is_some());

        let mut events = supervisor.take_events().expect("event receiver");
        assert!(
            supervisor.take_events().is_none(),
            "the event receiver can only be taken once"
        );

        let bad = supervisor
            .send_command("GEN 1 1\nQUIT")
            .await
            .expect_err("a multi-line command is rejected");
        assert!(matches!(bad, SupervisorError::InvalidCommand(_)));

        supervisor
            .generate(4, &[1, 2, 3])
            .await
            .expect("GEN accepted");
        let mut tokens = Vec::new();
        let mut done = None;
        let collect = async {
            while let Some(event) = events.recv().await {
                match event {
                    Event::Token(id) => tokens.push(id),
                    Event::Done(record) => {
                        done = Some(record);
                        break;
                    }
                    _ => {}
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(5), collect)
            .await
            .expect("the stream completes");
        assert_eq!(tokens, vec![11, 12]);
        assert_eq!(done.expect("DONE record").generated, 2);

        wait_for(
            || {
                supervisor
                    .stderr_tail()
                    .iter()
                    .any(|line| line == "booting fake engine")
            },
            "stderr capture",
        )
        .await;

        let exit = tokio::time::timeout(Duration::from_secs(5), supervisor.stop())
            .await
            .expect("stop returns")
            .expect("clean stop");
        assert_eq!(exit.exit_code, Some(0));
        assert_eq!(exit.signal, None);
        assert!(exit.success());
        assert_eq!(
            supervisor
                .wait()
                .await
                .expect("exit status stays available")
                .exit_code,
            Some(0)
        );

        let drained = tokio::time::timeout(Duration::from_secs(5), async {
            while events.recv().await.is_some() {}
        })
        .await;
        assert!(drained.is_ok(), "the event channel closes after exit");
    }

    #[tokio::test]
    async fn raw_stop_and_quit_commands_end_a_cooperative_engine() {
        let engine = executable_script("fake-engine.sh", COOPERATIVE_ENGINE);
        let profile = EngineProfile {
            program: engine.path().to_path_buf(),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            timeout: None,
        };
        let supervisor = Supervisor::start(profile, test_timeouts())
            .await
            .expect("fake engine starts");
        supervisor.send_stop().await.expect("STOP written");
        supervisor.send_quit().await.expect("QUIT written");
        let exit = tokio::time::timeout(Duration::from_secs(5), supervisor.wait())
            .await
            .expect("wait returns")
            .expect("clean exit");
        assert!(exit.success());
    }

    #[tokio::test]
    async fn crash_after_ready_surfaces_exit_status_and_stderr() {
        let engine = script("crash-after-ready.py", CRASH_AFTER_READY);
        let supervisor = Supervisor::start(python_profile(&engine), test_timeouts())
            .await
            .expect("READY arrives before the crash");
        assert_eq!(supervisor.ready().context, 4096);

        let error = tokio::time::timeout(Duration::from_secs(5), supervisor.wait())
            .await
            .expect("wait returns")
            .expect_err("a crash is an error");
        let SupervisorError::Exited {
            exit, stderr_tail, ..
        } = &error
        else {
            panic!("expected Exited, got {error:?}");
        };
        assert_eq!(exit.exit_code, Some(7));
        assert_eq!(exit.signal, None);
        assert!(
            stderr_tail.iter().any(|line| line == "fatal: fake crash"),
            "{stderr_tail:?}"
        );
        let shown = error.to_string();
        assert!(shown.contains("exit code 7"), "{shown}");
        assert!(shown.contains("fatal: fake crash"), "{shown}");
    }

    #[tokio::test]
    async fn crash_before_ready_fails_start_with_stderr() {
        let engine = script("crash-before-ready.py", CRASH_BEFORE_READY);
        let error = Supervisor::start(python_profile(&engine), test_timeouts())
            .await
            .expect_err("no READY was reported");
        let SupervisorError::ExitedBeforeReady {
            exit, stderr_tail, ..
        } = &error
        else {
            panic!("expected ExitedBeforeReady, got {error:?}");
        };
        assert_eq!(exit.exit_code, Some(3));
        assert!(
            stderr_tail
                .iter()
                .any(|line| line == "cannot load fake model"),
            "{stderr_tail:?}"
        );
        let shown = error.to_string();
        assert!(shown.contains("exited before reporting READY"), "{shown}");
        assert!(shown.contains("exit code 3"), "{shown}");
    }

    #[tokio::test]
    async fn silent_engine_fails_start_after_the_short_start_timeout() {
        let engine = script("never-ready.py", NEVER_READY);
        let timeouts = SupervisorTimeouts {
            start: Duration::from_millis(150),
            terminate: Duration::from_millis(150),
            kill: Duration::from_millis(500),
            ..test_timeouts()
        };
        let started = Instant::now();
        let error = Supervisor::start(python_profile(&engine), timeouts)
            .await
            .expect_err("no READY within the start window");
        let SupervisorError::StartTimeout {
            timeout,
            stderr_tail,
            ..
        } = &error
        else {
            panic!("expected StartTimeout, got {error:?}");
        };
        assert_eq!(*timeout, Duration::from_millis(150));
        assert!(
            stderr_tail.iter().any(|line| line == "still loading"),
            "{stderr_tail:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "start timeout cleanup took {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn stop_escalates_through_terminate_to_kill_for_a_stubborn_engine() {
        let engine = script("stubborn.py", STUBBORN_ENGINE);
        let timeouts = SupervisorTimeouts {
            start: Duration::from_secs(5),
            stop: Duration::from_millis(150),
            terminate: Duration::from_millis(150),
            kill: Duration::from_secs(2),
        };
        let supervisor = Supervisor::start(python_profile(&engine), timeouts)
            .await
            .expect("stubborn engine starts");

        let started = Instant::now();
        let exit = tokio::time::timeout(Duration::from_secs(5), supervisor.stop())
            .await
            .expect("stop returns")
            .expect("the kill phase reports the exit");
        let elapsed = started.elapsed();
        assert_eq!(exit.signal, Some(9), "{exit:?}");
        assert!(!exit.success());
        assert!(
            elapsed >= Duration::from_millis(300),
            "the stop and terminate waits were both used: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "the kill wait bounded the stop: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn kill_ends_a_stubborn_engine_without_the_stop_grace() {
        let engine = script("stubborn-kill.py", STUBBORN_ENGINE);
        let supervisor = Supervisor::start(python_profile(&engine), test_timeouts())
            .await
            .expect("stubborn engine starts");

        let started = Instant::now();
        let exit = tokio::time::timeout(Duration::from_secs(5), supervisor.kill())
            .await
            .expect("kill returns")
            .expect("killed");
        assert_eq!(exit.signal, Some(9), "{exit:?}");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "kill must not wait for the stop grace: {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn missing_program_is_a_spawn_error() {
        let missing = format!("/nonexistent/bitinf-engine-{}", std::process::id());
        let profile = EngineProfile {
            program: PathBuf::from(&missing),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            timeout: None,
        };
        let error = Supervisor::start(profile, test_timeouts())
            .await
            .expect_err("the program does not exist");
        let SupervisorError::Spawn { program, .. } = &error else {
            panic!("expected Spawn, got {error:?}");
        };
        assert_eq!(program, &missing);
        let shown = error.to_string();
        assert!(shown.contains("could not start"), "{shown}");
        assert!(shown.contains("not found"), "{shown}");
    }

    #[tokio::test]
    async fn stop_uses_sigterm_and_waits_for_the_handler_to_exit() {
        let engine = script("sigterm-handler.py", SIGTERM_HANDLER_ENGINE);
        let marker = engine.dir.join("sigterm.marker");
        let mut profile = python_profile(&engine);
        profile.env.insert(
            "BITINF_TERM_MARKER".to_owned(),
            marker.to_string_lossy().into_owned(),
        );
        let timeouts = SupervisorTimeouts {
            start: Duration::from_secs(5),
            stop: Duration::from_millis(120),
            terminate: Duration::from_secs(2),
            kill: Duration::from_millis(500),
        };
        let supervisor = Supervisor::start(profile, timeouts)
            .await
            .expect("handler engine starts");

        let started = Instant::now();
        let exit = tokio::time::timeout(Duration::from_secs(5), supervisor.stop())
            .await
            .expect("stop returns")
            .expect("the SIGTERM handler exits cleanly");
        let elapsed = started.elapsed();
        assert!(exit.success(), "{exit:?}");
        assert_eq!(exit.exit_code, Some(0));
        assert_eq!(exit.signal, None);
        assert!(
            elapsed >= Duration::from_millis(120),
            "the stop grace was used before SIGTERM: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "the terminate wait returned before the kill timeout: {elapsed:?}"
        );
        let marker_text = std::fs::read_to_string(&marker).expect("handler wrote its marker");
        assert_eq!(marker_text.trim(), "term 15");
    }

    #[tokio::test]
    async fn pool_starts_independent_engines_lists_status_logs_and_tokens() {
        let engine_a = executable_script("pool-a.sh", &shell_engine(4096, 101));
        let engine_b = executable_script("pool-b.sh", &shell_engine(8192, 202));
        let mut pool = EnginePool::with_timeouts(test_timeouts());

        let a = pool
            .start("alpha", shell_profile(&engine_a))
            .await
            .expect("alpha starts");
        let b = pool
            .start("beta", shell_profile(&engine_b))
            .await
            .expect("beta starts");
        assert_eq!(pool.len(), 2);
        assert!(!pool.is_empty());
        assert_eq!(pool.ids(), vec![a, b]);
        assert_eq!(pool.find("alpha"), Some(a));
        assert_eq!(pool.find("beta"), Some(b));
        assert_eq!(pool.find("missing"), None);

        wait_for(
            || {
                let alpha_logs = pool.logs(a).unwrap_or_default();
                let beta_has_stderr = pool.status(b).is_some_and(|status| {
                    status
                        .stderr_tail
                        .iter()
                        .any(|line| line == "engine-8192 starting")
                });
                alpha_logs.iter().any(|line| {
                    line.source == Stream::Stdout && line.line == "stdout diagnostic 4096"
                }) && alpha_logs.iter().any(|line| {
                    line.source == Stream::Stderr && line.line == "engine-4096 starting"
                }) && beta_has_stderr
            },
            "per-engine logs",
        )
        .await;

        let statuses = pool.statuses();
        assert_eq!(statuses.len(), 2);
        let alpha = pool.status(a).expect("alpha status");
        assert_eq!(alpha.id, a);
        assert_eq!(alpha.name, "alpha");
        assert_eq!(alpha.program, engine_a.path().to_string_lossy());
        assert_eq!(alpha.ready.context, 4096);
        assert_eq!(alpha.state, EngineState::Running);
        assert!(alpha.pid.is_some());
        assert!(alpha.logs.iter().any(|line| {
            line.source == Stream::Stdout && line.line == "stdout diagnostic 4096"
        }));
        assert!(!alpha.logs.iter().any(|line| line.line.contains("8192")));
        assert_eq!(pool.stderr_tail(a).map(|lines| lines.len()), Some(1));

        let beta = pool.status(b).expect("beta status");
        assert_eq!(beta.name, "beta");
        assert_eq!(beta.ready.context, 8192);
        assert_eq!(beta.state, EngineState::Running);
        assert!(beta.logs.iter().any(|line| {
            line.source == Stream::Stdout && line.line == "stdout diagnostic 8192"
        }));
        assert!(!beta.logs.iter().any(|line| line.line.contains("4096")));

        let supervisor_a = pool.supervisor(a).expect("alpha handle");
        let mut events_a = pool.take_events(a).expect("alpha events");
        supervisor_a
            .generate(1, &[1])
            .await
            .expect("alpha GEN accepted");
        let mut tokens_a = Vec::new();
        let collect_a = async {
            while let Some(event) = events_a.recv().await {
                match event {
                    Event::Token(id) => tokens_a.push(id),
                    Event::Done(_) => break,
                    _ => {}
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(5), collect_a)
            .await
            .expect("alpha stream completes");
        assert_eq!(tokens_a, vec![101]);

        let supervisor_b = pool.supervisor(b).expect("beta handle");
        let mut events_b = pool.take_events(b).expect("beta events");
        supervisor_b
            .generate(1, &[1])
            .await
            .expect("beta GEN accepted");
        let mut tokens_b = Vec::new();
        let collect_b = async {
            while let Some(event) = events_b.recv().await {
                match event {
                    Event::Token(id) => tokens_b.push(id),
                    Event::Done(_) => break,
                    _ => {}
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(5), collect_b)
            .await
            .expect("beta stream completes");
        assert_eq!(tokens_b, vec![202]);

        let results = pool.stop_all().await;
        assert_eq!(results.len(), 2);
        for (id, result) in &results {
            let exit = result.as_ref().expect("clean pool stop");
            assert!(exit.success(), "engine {id} exit: {exit:?}");
            assert_eq!(exit.exit_code, Some(0));
        }
        for status in pool.statuses() {
            assert_eq!(status.state, EngineState::Stopped, "{status:?}");
            assert_eq!(
                status.exit.as_ref().and_then(|exit| exit.exit_code),
                Some(0)
            );
        }

        let again = pool
            .kill(a)
            .await
            .expect("killing a stopped engine returns its recorded exit");
        assert!(again.success());
        assert_eq!(
            pool.status(a).expect("alpha status").state,
            EngineState::Stopped
        );
    }

    #[tokio::test]
    async fn pool_reports_a_crashed_engine_while_another_stays_running() {
        let good = executable_script("pool-good.sh", &shell_engine(4096, 101));
        let bad = script("pool-crash.py", CRASH_AFTER_READY);
        let mut pool = EnginePool::with_timeouts(test_timeouts());

        let good_id = pool
            .start("good", shell_profile(&good))
            .await
            .expect("good engine starts");
        let bad_id = pool
            .start("bad", python_profile(&bad))
            .await
            .expect("crashing engine reaches READY");

        wait_for(
            || {
                pool.status(bad_id).is_some_and(|status| {
                    status.state == EngineState::Exited
                        && status.exit.as_ref().and_then(|exit| exit.exit_code) == Some(7)
                        && status
                            .logs
                            .iter()
                            .any(|line| line.line == "fatal: fake crash")
                })
            },
            "crashed engine status",
        )
        .await;

        let statuses = pool.statuses();
        let good_status = statuses
            .iter()
            .find(|status| status.id == good_id)
            .expect("good status");
        assert_eq!(good_status.state, EngineState::Running);
        let bad_status = statuses
            .iter()
            .find(|status| status.id == bad_id)
            .expect("bad status");
        assert_eq!(bad_status.state, EngineState::Exited);
        assert_eq!(
            bad_status.exit.as_ref().and_then(|exit| exit.exit_code),
            Some(7)
        );
        assert!(bad_status
            .stderr_tail
            .iter()
            .any(|line| line == "fatal: fake crash"));
        assert!(bad_status
            .logs
            .iter()
            .any(|line| line.source == Stream::Stderr && line.line == "fatal: fake crash"));

        let started = Instant::now();
        let results = pool.stop_all().await;
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "stop_all waited on an already-exited engine: {:?}",
            started.elapsed()
        );
        let (_, bad_result) = results
            .iter()
            .find(|(id, _)| *id == bad_id)
            .expect("bad result");
        let bad_exit = bad_result
            .as_ref()
            .expect("the crash exit is still reported as an exit");
        assert_eq!(bad_exit.exit_code, Some(7));
        let (_, good_result) = results
            .iter()
            .find(|(id, _)| *id == good_id)
            .expect("good result");
        assert!(good_result.as_ref().expect("good stop").success());

        let statuses = pool.statuses();
        assert_eq!(
            statuses
                .iter()
                .find(|status| status.id == bad_id)
                .expect("bad status")
                .state,
            EngineState::Exited
        );
        assert_eq!(
            statuses
                .iter()
                .find(|status| status.id == good_id)
                .expect("good status")
                .state,
            EngineState::Stopped
        );
    }

    #[tokio::test]
    async fn dropping_the_pool_gracefully_quits_running_engines() {
        let engine_a = executable_script("pool-drop-a.sh", &shell_engine(4096, 101));
        let engine_b = executable_script("pool-drop-b.sh", &shell_engine(8192, 202));
        let marker_a = engine_a.dir.join("quit-a.marker");
        let marker_b = engine_b.dir.join("quit-b.marker");
        let mut profile_a = shell_profile(&engine_a);
        profile_a.env.insert(
            "BITINF_QUIT_MARKER".to_owned(),
            marker_a.to_string_lossy().into_owned(),
        );
        let mut profile_b = shell_profile(&engine_b);
        profile_b.env.insert(
            "BITINF_QUIT_MARKER".to_owned(),
            marker_b.to_string_lossy().into_owned(),
        );

        let timeouts = SupervisorTimeouts {
            start: Duration::from_secs(5),
            stop: Duration::from_secs(3),
            terminate: Duration::from_millis(500),
            kill: Duration::from_secs(1),
        };
        let mut pool = EnginePool::with_timeouts(timeouts);
        let a = pool.start("alpha", profile_a).await.expect("alpha starts");
        let b = pool.start("beta", profile_b).await.expect("beta starts");
        let mut events_a = pool.take_events(a).expect("alpha events");
        let mut events_b = pool.take_events(b).expect("beta events");
        let exit_a = pool.supervisor(a).expect("alpha handle").exit_watch();
        let exit_b = pool.supervisor(b).expect("beta handle").exit_watch();

        drop(pool);

        wait_for(
            || marker_a.exists() && marker_b.exists(),
            "QUIT markers written during drop",
        )
        .await;
        let exit_a = wait_exit_watch(exit_a, Some(Duration::from_secs(5)))
            .await
            .expect("alpha exit after drop");
        let exit_b = wait_exit_watch(exit_b, Some(Duration::from_secs(5)))
            .await
            .expect("beta exit after drop");
        assert!(exit_a.success(), "{exit_a:?}");
        assert!(exit_b.success(), "{exit_b:?}");
        assert_eq!(
            std::fs::read_to_string(&marker_a)
                .expect("alpha marker")
                .trim(),
            "quit"
        );
        assert_eq!(
            std::fs::read_to_string(&marker_b)
                .expect("beta marker")
                .trim(),
            "quit"
        );

        for events in [&mut events_a, &mut events_b] {
            let closed = tokio::time::timeout(Duration::from_secs(5), async {
                while events.recv().await.is_some() {}
            })
            .await;
            assert!(closed.is_ok(), "the event channel closes after drop");
        }
    }

    #[tokio::test]
    async fn pool_adopts_an_existing_supervisor_and_reports_unknown_ids() {
        let engine = executable_script("pool-adopt.sh", &shell_engine(2048, 77));
        let supervisor = Supervisor::start(shell_profile(&engine), test_timeouts())
            .await
            .expect("engine starts");
        let mut pool = EnginePool::with_timeouts(test_timeouts());
        let id = pool.adopt("adopted", supervisor);
        assert_eq!(pool.find("adopted"), Some(id));
        assert_eq!(pool.status(id).expect("adopted status").ready.context, 2048);

        let exit = pool.stop(id).await.expect("adopted engine stops cleanly");
        assert!(exit.success());

        let unknown = pool.stop(id + 999).await.expect_err("unknown id");
        assert_eq!(unknown, SupervisorError::UnknownEngine(id + 999));
        assert!(unknown.to_string().contains("no engine with id"));
        assert_eq!(
            pool.kill(id + 999).await.expect_err("unknown id"),
            SupervisorError::UnknownEngine(id + 999)
        );
        assert!(pool.status(id + 999).is_none());
        assert!(pool.remove(id + 999).is_none());
        assert_eq!(pool.len(), 1);
        let removed = pool.remove(id).expect("the stopped engine is removed");
        assert!(removed.exit_info().is_some_and(|exit| exit.success()));
        assert!(pool.is_empty());
        assert!(pool.stop_all().await.is_empty());
    }
}
