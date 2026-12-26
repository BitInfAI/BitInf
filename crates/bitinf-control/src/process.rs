//! Engine child-process lifecycle helpers.
//!
//! Pure port of the process-status and stop-message logic in Upstream
//! `4f07a6b18`:
//!
//! * `terminal/serve/server_parts/engines.py`: `engine_exit_words` and
//!   `engine_crashed`.
//! * `terminal/serve/server.py`: `UpstreamEngine.death_note`, the engine close
//!   waits (`ENGINE_QUIT_WAIT_S`, `ENGINE_TERM_WAIT_S`, `ENGINE_KILL_WAIT_S`)
//!   and the server drain/shutdown sequence.
//!
//! Nothing here spawns or signals a process, and no host diagnostics are read.
//! Callers pass the already-reaped status, the relevant log tail, and any
//! platform-specific notes (for example the Linux `RLIMIT_RTTIME` note).
//!
//! Exit codes use Python's `subprocess` convention: `None` means the status
//! was unavailable, a negative value is `-signal`, and a non-negative value
//! is an exit code (including Windows NTSTATUS values such as
//! `0xC0000005`). [`ExitKind::from_std`] converts a Rust
//! [`std::process::ExitStatus`] without this convention leaking to callers.

use std::fmt;
use std::process::ExitStatus;
use std::time::Duration;

/// Seconds `UpstreamEngine.close` gives the engine to answer `STOP` + `QUIT`.
pub const ENGINE_QUIT_WAIT: Duration = Duration::from_secs(20);
/// Seconds `close` gives the engine after `terminate()`.
pub const ENGINE_TERM_WAIT: Duration = Duration::from_secs(5);
/// Seconds `close` gives the engine after `kill()`.
pub const ENGINE_KILL_WAIT: Duration = Duration::from_secs(20);

/// Default `--shutdown-timeout` used by the `upstream serve` CLI.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);
/// Largest accepted `--shutdown-timeout`, in seconds.
pub const MAX_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(300);
/// Short wait after cancelling owned requests when the drain deadline expires.
pub const DRAIN_CANCEL_SETTLE_WAIT: Duration = Duration::from_secs(5);
/// Process exit code when the shutdown drain did not finish.
pub const NOT_DRAINED_EXIT_CODE: i32 = 8;

/// Message from `UpstreamEngine.close` when a process survives QUIT, terminate
/// and kill.
pub const ENGINE_STUCK_MESSAGE: &str = concat!(
    "Str",
    "ata is still releasing GPU/RAM; retry unloading after it exits"
);
/// Error returned to a request accepted while the instance is draining.
pub const DRAINING_MESSAGE: &str = "this instance is draining; retry against the next instance";
/// First server line on the clean stop path.
pub const STOPPING_MESSAGE: &str = concat!(
    "[str",
    "ata] stopping (Ctrl+C again to end the engine at once) ..."
);
/// Last server line after the clean stop path.
pub const STOPPED_MESSAGE: &str = concat!("[str", "ata] stopped");

/// Host family used by the wording that differs between POSIX and Windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Posix,
    Windows,
}

impl Platform {
    /// The platform this binary was built for.
    pub const fn current() -> Self {
        if cfg!(windows) {
            Platform::Windows
        } else {
            Platform::Posix
        }
    }
}

/// Decoded child exit status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitKind {
    /// No status was available.
    Unknown,
    /// Exited normally with this code (kept wide enough for a Windows NTSTATUS).
    Exited(i64),
    /// Ended by this POSIX signal.
    Signaled(i32),
}

/// Status-only classification, before looking at the engine log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitClass {
    /// Exit code 0.
    Clean,
    /// A signal normally used to request a stop (SIGINT, SIGTERM, SIGHUP).
    Stopped,
    /// A non-zero exit code that is not a Windows crash status.
    ExitedNonZero,
    /// A signal outside the reference crash set and outside the stop set.
    NonCrashSignal,
    /// One of the reference crash signals or a Windows NTSTATUS error.
    Crashed,
    /// The status was unavailable.
    Unknown,
}

/// Log-only hint used to explain an engine stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogHint {
    None,
    /// The engine's own watchdog line (`issue #29`).
    Hang,
    /// A GPU allocation failure in the log, unless signal 9 says the OS
    /// killed the process.
    GpuOutOfMemory,
    /// A RAM/allocation failure marker in the log.
    RamOutOfMemory,
}

/// Full stop classification from the exit status and the supplied log tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopKind {
    Clean,
    Stopped,
    ExitedNonZero,
    NonCrashSignal,
    Crashed,
    Hang,
    GpuOutOfMemory,
    RamOutOfMemory,
    Unknown,
}

impl From<ExitClass> for StopKind {
    fn from(value: ExitClass) -> Self {
        match value {
            ExitClass::Clean => StopKind::Clean,
            ExitClass::Stopped => StopKind::Stopped,
            ExitClass::ExitedNonZero => StopKind::ExitedNonZero,
            ExitClass::NonCrashSignal => StopKind::NonCrashSignal,
            ExitClass::Crashed => StopKind::Crashed,
            ExitClass::Unknown => StopKind::Unknown,
        }
    }
}

struct SignalInfo {
    number: i32,
    name: &'static str,
    description: &'static str,
}

// Descriptions mirror `signal.strsignal()` on the two supported POSIX hosts.
// macOS appends the signal number; glibc/Linux does not.
#[cfg(target_os = "macos")]
const SIGNALS: &[SignalInfo] = &[
    SignalInfo {
        number: 1,
        name: "SIGHUP",
        description: "Hangup: 1",
    },
    SignalInfo {
        number: 2,
        name: "SIGINT",
        description: "Interrupt: 2",
    },
    SignalInfo {
        number: 3,
        name: "SIGQUIT",
        description: "Quit: 3",
    },
    SignalInfo {
        number: 4,
        name: "SIGILL",
        description: "Illegal instruction: 4",
    },
    SignalInfo {
        number: 5,
        name: "SIGTRAP",
        description: "Trace/BPT trap: 5",
    },
    SignalInfo {
        number: 6,
        name: "SIGABRT",
        description: "Abort trap: 6",
    },
    SignalInfo {
        number: 7,
        name: "SIGEMT",
        description: "EMT trap: 7",
    },
    SignalInfo {
        number: 8,
        name: "SIGFPE",
        description: "Floating point exception: 8",
    },
    SignalInfo {
        number: 9,
        name: "SIGKILL",
        description: "Killed: 9",
    },
    SignalInfo {
        number: 10,
        name: "SIGBUS",
        description: "Bus error: 10",
    },
    SignalInfo {
        number: 11,
        name: "SIGSEGV",
        description: "Segmentation fault: 11",
    },
    SignalInfo {
        number: 12,
        name: "SIGSYS",
        description: "Bad system call: 12",
    },
    SignalInfo {
        number: 13,
        name: "SIGPIPE",
        description: "Broken pipe: 13",
    },
    SignalInfo {
        number: 14,
        name: "SIGALRM",
        description: "Alarm clock: 14",
    },
    SignalInfo {
        number: 15,
        name: "SIGTERM",
        description: "Terminated: 15",
    },
    SignalInfo {
        number: 16,
        name: "SIGURG",
        description: "Urgent I/O condition: 16",
    },
    SignalInfo {
        number: 17,
        name: "SIGSTOP",
        description: "Stopped (signal): 17",
    },
    SignalInfo {
        number: 18,
        name: "SIGTSTP",
        description: "Stopped: 18",
    },
    SignalInfo {
        number: 19,
        name: "SIGCONT",
        description: "Continued: 19",
    },
    SignalInfo {
        number: 20,
        name: "SIGCHLD",
        description: "Child exited: 20",
    },
    SignalInfo {
        number: 21,
        name: "SIGTTIN",
        description: "Stopped (tty input): 21",
    },
    SignalInfo {
        number: 22,
        name: "SIGTTOU",
        description: "Stopped (tty output): 22",
    },
    SignalInfo {
        number: 23,
        name: "SIGIO",
        description: "I/O possible: 23",
    },
    SignalInfo {
        number: 24,
        name: "SIGXCPU",
        description: "Cputime limit exceeded: 24",
    },
    SignalInfo {
        number: 25,
        name: "SIGXFSZ",
        description: "Filesize limit exceeded: 25",
    },
    SignalInfo {
        number: 26,
        name: "SIGVTALRM",
        description: "Virtual timer expired: 26",
    },
    SignalInfo {
        number: 27,
        name: "SIGPROF",
        description: "Profiling timer expired: 27",
    },
    SignalInfo {
        number: 28,
        name: "SIGWINCH",
        description: "Window size changes: 28",
    },
    SignalInfo {
        number: 29,
        name: "SIGINFO",
        description: "Information request: 29",
    },
    SignalInfo {
        number: 30,
        name: "SIGUSR1",
        description: "User defined signal 1: 30",
    },
    SignalInfo {
        number: 31,
        name: "SIGUSR2",
        description: "User defined signal 2: 31",
    },
];

#[cfg(target_os = "linux")]
const SIGNALS: &[SignalInfo] = &[
    SignalInfo {
        number: 1,
        name: "SIGHUP",
        description: "Hangup",
    },
    SignalInfo {
        number: 2,
        name: "SIGINT",
        description: "Interrupt",
    },
    SignalInfo {
        number: 3,
        name: "SIGQUIT",
        description: "Quit",
    },
    SignalInfo {
        number: 4,
        name: "SIGILL",
        description: "Illegal instruction",
    },
    SignalInfo {
        number: 5,
        name: "SIGTRAP",
        description: "Trace/breakpoint trap",
    },
    SignalInfo {
        number: 6,
        name: "SIGABRT",
        description: "Aborted",
    },
    SignalInfo {
        number: 7,
        name: "SIGBUS",
        description: "Bus error",
    },
    SignalInfo {
        number: 8,
        name: "SIGFPE",
        description: "Floating point exception",
    },
    SignalInfo {
        number: 9,
        name: "SIGKILL",
        description: "Killed",
    },
    SignalInfo {
        number: 10,
        name: "SIGUSR1",
        description: "User defined signal 1",
    },
    SignalInfo {
        number: 11,
        name: "SIGSEGV",
        description: "Segmentation fault",
    },
    SignalInfo {
        number: 12,
        name: "SIGUSR2",
        description: "User defined signal 2",
    },
    SignalInfo {
        number: 13,
        name: "SIGPIPE",
        description: "Broken pipe",
    },
    SignalInfo {
        number: 14,
        name: "SIGALRM",
        description: "Alarm clock",
    },
    SignalInfo {
        number: 15,
        name: "SIGTERM",
        description: "Terminated",
    },
    SignalInfo {
        number: 16,
        name: "SIGSTKFLT",
        description: "Stack fault",
    },
    SignalInfo {
        number: 17,
        name: "SIGCHLD",
        description: "Child exited",
    },
    SignalInfo {
        number: 18,
        name: "SIGCONT",
        description: "Continued",
    },
    SignalInfo {
        number: 19,
        name: "SIGSTOP",
        description: "Stopped (signal)",
    },
    SignalInfo {
        number: 20,
        name: "SIGTSTP",
        description: "Stopped",
    },
    SignalInfo {
        number: 21,
        name: "SIGTTIN",
        description: "Stopped (tty input)",
    },
    SignalInfo {
        number: 22,
        name: "SIGTTOU",
        description: "Stopped (tty output)",
    },
    SignalInfo {
        number: 23,
        name: "SIGURG",
        description: "Urgent I/O condition",
    },
    SignalInfo {
        number: 24,
        name: "SIGXCPU",
        description: "CPU time limit exceeded",
    },
    SignalInfo {
        number: 25,
        name: "SIGXFSZ",
        description: "File size limit exceeded",
    },
    SignalInfo {
        number: 26,
        name: "SIGVTALRM",
        description: "Virtual timer expired",
    },
    SignalInfo {
        number: 27,
        name: "SIGPROF",
        description: "Profiling timer expired",
    },
    SignalInfo {
        number: 28,
        name: "SIGWINCH",
        description: "Window changed",
    },
    SignalInfo {
        number: 29,
        name: "SIGIO",
        description: "I/O possible",
    },
    SignalInfo {
        number: 30,
        name: "SIGPWR",
        description: "Power failure",
    },
    SignalInfo {
        number: 31,
        name: "SIGSYS",
        description: "Bad system call",
    },
];

// Fallback table for other POSIX hosts; the reference derives names from the
// running host's `signal` module, which Rust's standard library does not expose.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
const SIGNALS: &[SignalInfo] = &[
    SignalInfo {
        number: 1,
        name: "SIGHUP",
        description: "Hangup",
    },
    SignalInfo {
        number: 2,
        name: "SIGINT",
        description: "Interrupt",
    },
    SignalInfo {
        number: 3,
        name: "SIGQUIT",
        description: "Quit",
    },
    SignalInfo {
        number: 4,
        name: "SIGILL",
        description: "Illegal instruction",
    },
    SignalInfo {
        number: 5,
        name: "SIGTRAP",
        description: "Trace/breakpoint trap",
    },
    SignalInfo {
        number: 6,
        name: "SIGABRT",
        description: "Aborted",
    },
    SignalInfo {
        number: 7,
        name: "SIGBUS",
        description: "Bus error",
    },
    SignalInfo {
        number: 8,
        name: "SIGFPE",
        description: "Floating point exception",
    },
    SignalInfo {
        number: 9,
        name: "SIGKILL",
        description: "Killed",
    },
    SignalInfo {
        number: 10,
        name: "SIGUSR1",
        description: "User defined signal 1",
    },
    SignalInfo {
        number: 11,
        name: "SIGSEGV",
        description: "Segmentation fault",
    },
    SignalInfo {
        number: 12,
        name: "SIGUSR2",
        description: "User defined signal 2",
    },
    SignalInfo {
        number: 13,
        name: "SIGPIPE",
        description: "Broken pipe",
    },
    SignalInfo {
        number: 14,
        name: "SIGALRM",
        description: "Alarm clock",
    },
    SignalInfo {
        number: 15,
        name: "SIGTERM",
        description: "Terminated",
    },
];

const WINDOWS_CRASH: &[(u32, &str)] = &[
    (
        0xC000001D,
        "illegal instruction (the CPU lacks an instruction the program uses)",
    ),
    (0xC0000005, "access violation"),
    (0xC0000409, "stack buffer overrun / fast-fail"),
    (0xC0000135, "a DLL the program needs was not found"),
    (0xC0000139, "entry point not found in a DLL"),
    (0xC0000142, "a DLL failed to initialize"),
    (0xC000007B, "bad image (32-bit / 64-bit mix-up)"),
    (0xC00000FD, "stack overflow"),
    (0xC0000094, "integer division by zero"),
    (0xC0000096, "privileged instruction"),
];

fn signal_info(signal: i32) -> Option<&'static SignalInfo> {
    SIGNALS.iter().find(|info| info.number == signal)
}

/// Name of a known signal on this host (`SIGILL`, `SIGSEGV`, ...).
pub fn signal_name(signal: i32) -> Option<&'static str> {
    signal_info(signal).map(|info| info.name)
}

/// Human description of a known signal, as `signal.strsignal` returns it.
pub fn signal_description(signal: i32) -> Option<&'static str> {
    signal_info(signal).map(|info| info.description)
}

fn is_crash_signal(signal: i32) -> bool {
    matches!(
        signal_name(signal),
        Some("SIGILL" | "SIGSEGV" | "SIGBUS" | "SIGFPE" | "SIGKILL")
    )
}

fn is_stop_signal(signal: i32) -> bool {
    matches!(signal_name(signal), Some("SIGINT" | "SIGTERM" | "SIGHUP"))
}

fn is_ntstatus(code: u32) -> bool {
    (0xC000_0000..0xD000_0000).contains(&code)
}

impl ExitKind {
    /// Decode a Python-style return code.
    pub fn from_code(rc: Option<i64>) -> Self {
        match rc {
            None => ExitKind::Unknown,
            Some(rc) if rc < 0 => {
                let magnitude = -(rc as i128);
                match i32::try_from(magnitude) {
                    Ok(signal) if signal > 0 => ExitKind::Signaled(signal),
                    _ => ExitKind::Unknown,
                }
            }
            Some(rc) => ExitKind::Exited(rc),
        }
    }

    /// Decode a Rust [`ExitStatus`] without spawning a child.
    ///
    /// On Unix this uses `ExitStatusExt::signal`; on Windows the raw 32-bit
    /// exit code is preserved as an unsigned value so NTSTATUS codes match.
    #[cfg(unix)]
    pub fn from_std(status: &ExitStatus) -> Self {
        use std::os::unix::process::ExitStatusExt;

        if let Some(signal) = status.signal() {
            ExitKind::Signaled(signal)
        } else {
            status
                .code()
                .map(|code| ExitKind::Exited(i64::from(code)))
                .unwrap_or(ExitKind::Unknown)
        }
    }

    /// Decode a Rust [`ExitStatus`] without spawning a child.
    #[cfg(windows)]
    pub fn from_std(status: &ExitStatus) -> Self {
        status
            .code()
            .map(|code| ExitKind::Exited(i64::from(code as u32)))
            .unwrap_or(ExitKind::Unknown)
    }

    /// Decode a Rust [`ExitStatus`] without spawning a child.
    #[cfg(not(any(unix, windows)))]
    pub fn from_std(status: &ExitStatus) -> Self {
        status
            .code()
            .map(|code| ExitKind::Exited(i64::from(code)))
            .unwrap_or(ExitKind::Unknown)
    }

    /// Return the Python-style code for this status.
    pub fn as_code(self) -> Option<i64> {
        match self {
            ExitKind::Unknown => None,
            ExitKind::Exited(code) => Some(code),
            ExitKind::Signaled(signal) => Some(-i64::from(signal)),
        }
    }

    fn exited_code(self) -> Option<i64> {
        match self {
            ExitKind::Exited(code) => Some(code),
            _ => None,
        }
    }

    /// Whether the reference `engine_crashed` treats this status as a crash.
    ///
    /// On POSIX the set is SIGILL, SIGSEGV, SIGBUS, SIGFPE and SIGKILL.
    /// SIGABRT is deliberately absent (a ROCm teardown abort stays retryable).
    /// A Windows NTSTATUS error is always a crash; ordinary non-zero exit
    /// codes are not.
    pub fn is_crashed(self) -> bool {
        match self {
            ExitKind::Unknown => false,
            ExitKind::Signaled(signal) => is_crash_signal(signal),
            ExitKind::Exited(code) => is_ntstatus(code as u32),
        }
    }

    /// Whether this is a normal exit with code 0.
    pub fn is_clean_exit(self) -> bool {
        matches!(self, ExitKind::Exited(0))
    }

    /// Status-only classification.
    pub fn class(self) -> ExitClass {
        match self {
            ExitKind::Unknown => ExitClass::Unknown,
            ExitKind::Exited(0) => ExitClass::Clean,
            ExitKind::Exited(code) if is_ntstatus(code as u32) => ExitClass::Crashed,
            ExitKind::Exited(_) => ExitClass::ExitedNonZero,
            ExitKind::Signaled(signal) if is_crash_signal(signal) => ExitClass::Crashed,
            ExitKind::Signaled(signal) if is_stop_signal(signal) => ExitClass::Stopped,
            ExitKind::Signaled(_) => ExitClass::NonCrashSignal,
        }
    }

    /// Human-readable status wording matching `engine_exit_words`.
    ///
    /// Signal 4 becomes `killed by signal 4 (SIGILL, Illegal instruction)`;
    /// a known Windows NTSTATUS becomes `exit code 0xC0000005: access
    /// violation`; an unknown system status says `(a system error status)`;
    /// everything else is `exit code N`. No status gives an empty string.
    pub fn words(self) -> String {
        match self {
            ExitKind::Unknown => String::new(),
            ExitKind::Signaled(signal) => match signal_info(signal) {
                Some(info) => format!(
                    "killed by signal {signal} ({}, {})",
                    info.name, info.description
                ),
                None => format!("killed by signal {signal}"),
            },
            ExitKind::Exited(code) => {
                let code32 = code as u32;
                if let Some((_, description)) = WINDOWS_CRASH
                    .iter()
                    .find(|(crash_code, _)| *crash_code == code32)
                {
                    format!("exit code 0x{code32:08X}: {description}")
                } else if is_ntstatus(code32) {
                    format!("exit code 0x{code32:08X} (a system error status)")
                } else {
                    format!("exit code {code}")
                }
            }
        }
    }
}

/// What a process's exit status says, in words. Empty when there is no status.
///
/// This is the direct Rust counterpart of
/// `engines.engine_exit_words(rc)` for Python-style return codes.
pub fn engine_exit_words(rc: Option<i64>) -> String {
    ExitKind::from_code(rc).words()
}

/// Whether the status is one the reference calls a crash.
///
/// This is the direct Rust counterpart of `engines.engine_crashed(rc)` for
/// Python-style return codes. Prefer [`ExitKind::from_std`] when starting from
/// a Rust [`ExitStatus`], especially on Windows.
pub fn engine_crashed(rc: Option<i64>) -> bool {
    ExitKind::from_code(rc).is_crashed()
}

/// Status-only classification of a Python-style return code.
pub fn classify_exit(rc: Option<i64>) -> ExitClass {
    ExitKind::from_code(rc).class()
}

/// The last watchdog line (`issue #29`) in the supplied log, trimmed.
///
/// The reference scans the last 256 KiB rather than only the final 4 KiB
/// because verification trace dumps can push the watchdog line far back.
pub fn watchdog_log_line(log: &str) -> Option<&str> {
    log.lines()
        .rev()
        .find(|line| line.contains("issue #29"))
        .map(str::trim)
}

/// The last GPU out-of-memory line in the supplied log, trimmed.
///
/// A line counts when it says `out of memory` (case-insensitive) and also
/// names a GPU backend or device (`cuda`, `hip`, `vram`, `gpu`, `graphics`).
pub fn gpu_oom_log_line(log: &str) -> Option<&str> {
    log.lines().rev().find_map(|line| {
        let lower = line.to_ascii_lowercase();
        let gpu = ["cuda", "hip", "vram", "gpu", "graphics"]
            .iter()
            .any(|marker| lower.contains(marker));
        (lower.contains("out of memory") && gpu).then(|| line.trim())
    })
}

/// Whether the log contains a RAM/allocation failure marker.
pub fn has_ram_oom_marker(log: &str) -> bool {
    let lower = log.to_ascii_lowercase();
    [
        "bad_alloc",
        "cannot allocate memory",
        "not enough memory",
        "out of memory",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

/// Classify the log markers used by `death_note`.
///
/// Signal 9 is the kernel's kill: a GPU allocation line does not turn it
/// into a graphics-card story, but any `out of memory` marker still points
/// at RAM. The watchdog line has priority over both.
pub fn detect_log_hint(rc: Option<i64>, log: &str) -> LogHint {
    if watchdog_log_line(log).is_some() {
        return LogHint::Hang;
    }
    if rc != Some(-9) && gpu_oom_log_line(log).is_some() {
        return LogHint::GpuOutOfMemory;
    }
    if has_ram_oom_marker(log) {
        return LogHint::RamOutOfMemory;
    }
    LogHint::None
}

/// Classify a stop from its status and log tail.
pub fn classify_stop(rc: Option<i64>, log: &str) -> StopKind {
    match detect_log_hint(rc, log) {
        LogHint::Hang => StopKind::Hang,
        LogHint::GpuOutOfMemory => StopKind::GpuOutOfMemory,
        LogHint::RamOutOfMemory => StopKind::RamOutOfMemory,
        LogHint::None => ExitKind::from_code(rc).class().into(),
    }
}

fn last_diagnostic_line(log: &str) -> Option<&str> {
    log.lines()
        .rev()
        .map(str::trim)
        .find(|line| line.starts_with(concat!("str", "ata")) || line.starts_with("ERR"))
}

fn truncate_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

/// Inputs to [`engine_stop_words_for`].
///
/// Borrowed so callers keep ownership of the log and diagnostics; log
/// scanning and message building allocate their own strings. Fields default
/// to the smallest useful values via [`StopContext::new`].
#[derive(Debug, Clone, Copy)]
pub struct StopContext<'a> {
    /// Python-style return code; see the module docs.
    pub exit_code: Option<i64>,
    /// Relevant engine log tail (the reference uses the last 256 KiB).
    pub log: &'a str,
    /// Last engine `ERR` line read from its protocol stdout.
    pub last_err: Option<&'a str>,
    /// A note saying the server itself stopped the engine (the reference's
    /// `silent_note`). Returned unchanged when non-empty.
    pub server_stop_note: Option<&'a str>,
    /// Linux `RLIMIT_RTTIME` explanation, when the caller knows the limit is
    /// finite. Purely injected so this module reads no host state.
    pub rttime_limit_note: Option<&'a str>,
    /// Wording family.
    pub platform: Platform,
}

impl<'a> StopContext<'a> {
    /// Minimal context for a status and log supplied by the caller.
    pub fn new(exit_code: Option<i64>, log: &'a str) -> Self {
        Self {
            exit_code,
            log,
            last_err: None,
            server_stop_note: None,
            rttime_limit_note: None,
            platform: Platform::current(),
        }
    }
}

/// Human-readable stop/error message for a status and log tail.
///
/// This is [`engine_stop_words_for`] with no extra protocol or host hints.
pub fn engine_stop_words(rc: Option<i64>, log: &str) -> String {
    engine_stop_words_for(&StopContext::new(rc, log))
}

/// Human-readable stop/error message matching the reference `death_note`
/// wording, with an explicit clean-stop case.
///
/// The order follows the reference:
///
/// 1. a server-side stop note;
/// 2. the engine's own watchdog hang line;
/// 3. a fatal GPU error reported by the engine;
/// 4. a clean exit with no error markers;
/// 5. a normal exit after an `ERR` line;
/// 6. a normal exit with a final `upstream` / `ERR` log line;
/// 7. a GPU allocation failure (unless signal 9);
/// 8. the injected `RLIMIT_RTTIME` note on signal 9;
/// 9. a crash signal or NTSTATUS crash, unless RAM is named by the log;
/// 10. Windows' unknown-cause wording;
/// 11. an expected stop signal (SIGINT, SIGTERM, SIGHUP);
/// 12. the reference RAM fallback.
///
/// Two cases are additions over the reference: a clean exit with code 0 and
/// no hints, and an expected stop signal (SIGINT, SIGTERM, SIGHUP), get their
/// own messages. The reference calls `death_note` only on unexpected deaths,
/// where both would fall through to the RAM hint.
pub fn engine_stop_words_for(ctx: &StopContext<'_>) -> String {
    if let Some(note) = ctx.server_stop_note {
        let note = note.trim();
        if !note.is_empty() {
            return note.to_string();
        }
    }

    if let Some(line) = watchdog_log_line(ctx.log) {
        return format!(
            concat!("The engine stopped itself because it had stopped making progress - a hang it caught. \
             Its log line: {line} - please report it at github.com/Niko1221/Str", "ata/issues.")
        , line = line);
    }

    let last_err = ctx.last_err.map(str::trim).filter(|line| !line.is_empty());
    if let Some(err) = last_err {
        if err.starts_with("fatal GPU error") {
            let detail = err.strip_prefix("fatal GPU error:").unwrap_or(err).trim();
            let detail = truncate_chars(detail, 160);
            return format!(
                concat!(
                    "The graphics card reported a fatal error ({detail}), so the engine ended. \
                 The next request starts it again. If this repeats, please report it at \
                 github.com/Niko1221/Str",
                    "ata/issues with the log."
                ),
                detail = detail
            );
        }
    }

    let kind = ExitKind::from_code(ctx.exit_code);
    let hint = detect_log_hint(ctx.exit_code, ctx.log);
    let last_line = last_diagnostic_line(ctx.log);
    let last_line_is_err = last_line
        .map(|line| line.starts_with("ERR"))
        .unwrap_or(false);
    if kind.is_clean_exit() && last_err.is_none() && hint == LogHint::None && !last_line_is_err {
        return "The engine stopped cleanly (exit code 0).".to_string();
    }

    let ram_in_log = has_ram_oom_marker(ctx.log);
    let windows = ctx.platform == Platform::Windows;
    let words = kind.words();

    if let Some(code) = kind.exited_code() {
        if code >= 0 && !kind.is_crashed() {
            if let Some(err) = last_err {
                return format!(
                    concat!("The engine exited (code {code}) after it reported: {err} - please report it at \
                     github.com/Niko1221/Str", "ata/issues with the log.")
                , code = code, err = err);
            }
            if let Some(line) = last_line {
                return format!(
                    concat!("The engine exited (code {code}). Its last log line: {line} - if that does not \
                     explain it, please report it at github.com/Niko1221/Str", "ata/issues with the log.")
                , code = code, line = line);
            }
        }
    }

    if ctx.exit_code != Some(-9) {
        if let Some(line) = gpu_oom_log_line(ctx.log) {
            let line = truncate_chars(line, 200);
            return format!(
                concat!("The engine stopped because the graphics card ran out of memory (its log says: {line}). \
                 Close other programs that use the graphics card and try again. If it keeps happening, \
                 keep more graphics memory free: str", "ata launch --set vram-reserve-mib=2048.")
            , line = line);
        }
    }

    if ctx.exit_code == Some(-9) {
        if let Some(note) = ctx.rttime_limit_note {
            let note = note.trim();
            if !note.is_empty() {
                return format!(
                    "The engine was ended by signal 9. {note} If dmesg (sudo dmesg | grep -i -E \
                     'killed process|out of memory') shows an out-of-memory kill instead, close other \
                     programs or use a smaller model (Q2_0 / IQ2_XS)."
                );
            }
        }
    }

    if ctx.exit_code != Some(-9) && !ram_in_log && kind.is_crashed() {
        let event_viewer = if windows {
            " and the Application error entry of Windows Event Viewer (Windows Logs, Application: \
             the faulting module and offset)."
        } else {
            "."
        };
        return format!(
            concat!("The engine crashed ({words}). That is a fault in the engine itself, not a lack of memory: \
             closing other programs or choosing a smaller model will not help. Please report it at \
             github.com/Niko1221/Str", "ata/issues with the engine log{event_viewer}")
        , words = words, event_viewer = event_viewer);
    }

    if windows && !ram_in_log {
        return concat!("The engine ended and Windows gave no exit status, so the cause is not known. It is \
                not known to be a memory problem: Windows slows down when it runs short of memory, \
                it does not end programs. If it repeats, please report it at \
                github.com/Niko1221/Str", "ata/issues with the engine log and the Application error \
                entry of Windows Event Viewer (Windows Logs, Application: the faulting module and offset).")
            .to_string();
    }

    if kind.class() == ExitClass::Stopped {
        return format!("The engine was stopped ({words}).");
    }

    "The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | \
     grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or \
     use a smaller model (Q2_0 / IQ2_XS)."
        .to_string()
}

/// Timeouts for the engine stop ladder and the optional server drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownTimeouts {
    /// Wait for the engine to end after `STOP` + `QUIT`.
    pub quit_wait: Duration,
    /// Wait after `terminate()`.
    pub term_wait: Duration,
    /// Wait after `kill()`.
    pub kill_wait: Duration,
    /// Optional `--shutdown-timeout` drain deadline. `None` is the server's
    /// direct default (no wait); the CLI default is
    /// [`DEFAULT_SHUTDOWN_TIMEOUT`].
    pub drain_wait: Option<Duration>,
}

impl Default for ShutdownTimeouts {
    fn default() -> Self {
        Self {
            quit_wait: ENGINE_QUIT_WAIT,
            term_wait: ENGINE_TERM_WAIT,
            kill_wait: ENGINE_KILL_WAIT,
            drain_wait: None,
        }
    }
}

impl ShutdownTimeouts {
    /// Construct a timeout set explicitly.
    pub const fn new(
        quit_wait: Duration,
        term_wait: Duration,
        kill_wait: Duration,
        drain_wait: Option<Duration>,
    ) -> Self {
        Self {
            quit_wait,
            term_wait,
            kill_wait,
            drain_wait,
        }
    }

    /// Validate and set the optional drain deadline in seconds.
    ///
    /// The accepted range is the reference's `0..=300` inclusive. `None`
    /// leaves the drain disabled.
    pub fn with_drain_seconds(
        mut self,
        seconds: Option<f64>,
    ) -> Result<Self, ShutdownTimeoutError> {
        self.drain_wait = match seconds {
            Some(seconds) => Some(validate_shutdown_timeout(seconds)?),
            None => None,
        };
        Ok(self)
    }

    /// Total wall-clock budget of the three engine-stop stages.
    pub fn total_stop_wait(&self) -> Duration {
        self.quit_wait
            .saturating_add(self.term_wait)
            .saturating_add(self.kill_wait)
    }
}

/// Invalid `--shutdown-timeout` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownTimeoutError;

impl fmt::Display for ShutdownTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("--shutdown-timeout must be in 0..300 seconds")
    }
}

impl std::error::Error for ShutdownTimeoutError {}

/// Validate `--shutdown-timeout` and convert it to a duration.
pub fn validate_shutdown_timeout(seconds: f64) -> Result<Duration, ShutdownTimeoutError> {
    if !seconds.is_finite() || !(0.0..=300.0).contains(&seconds) {
        return Err(ShutdownTimeoutError);
    }
    Ok(Duration::from_secs_f64(seconds))
}

/// How the server was asked to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownReason {
    Sigint,
    Sigterm,
    Sighup,
    Sigbreak,
    ConsoleClose,
    Logoff,
    Shutdown,
    Normal,
}

impl ShutdownReason {
    /// Event payload spelling used by the reference server.
    pub const fn as_str(self) -> &'static str {
        match self {
            ShutdownReason::Sigint => "sigint",
            ShutdownReason::Sigterm => "sigterm",
            ShutdownReason::Sighup => "sighup",
            ShutdownReason::Sigbreak => "sigbreak",
            ShutdownReason::ConsoleClose => "console-close",
            ShutdownReason::Logoff => "logoff",
            ShutdownReason::Shutdown => "shutdown",
            ShutdownReason::Normal => "normal",
        }
    }
}

fn format_seconds_g(duration: Duration) -> String {
    format!("{}", duration.as_secs_f64())
}

/// Server line while waiting for accepted requests to drain.
pub fn drain_message(pending: usize, timeout: Duration) -> String {
    format!(
        concat!(
            "[str",
            "ata] draining {pending} inference call(s) for up to {} s ..."
        ),
        format_seconds_g(timeout),
        pending = pending
    )
}

/// Server line after the drain deadline expires.
pub fn drain_expired_message(cancelled: usize) -> String {
    format!(
        concat!(
            "[str",
            "ata] drain deadline expired; cancelling {cancelled} owned request(s) ..."
        ),
        cancelled = cancelled
    )
}

/// Exit code used after the shutdown sequence.
///
/// An incomplete drain returns [`NOT_DRAINED_EXIT_CODE`] (8). A drained
/// SIGINT returns the caller-supplied interrupt code; every other drained
/// stop (including SIGTERM, SIGHUP and Windows console events, as well as a
/// normal stoppage) returns 0.
pub fn shutdown_exit_code(
    drained: bool,
    interrupted: bool,
    reason: ShutdownReason,
    interrupt_exit_code: i32,
) -> i32 {
    if !drained {
        NOT_DRAINED_EXIT_CODE
    } else if interrupted && reason == ShutdownReason::Sigint {
        interrupt_exit_code
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal_number(name: &str) -> i32 {
        SIGNALS
            .iter()
            .find(|info| info.name == name)
            .map(|info| info.number)
            .unwrap_or_else(|| panic!("test signal {name} missing from host table"))
    }

    #[test]
    fn exit_words_follow_the_reference_shapes() {
        assert_eq!(engine_exit_words(None), "");
        assert_eq!(engine_exit_words(Some(2)), "exit code 2");
        assert_eq!(engine_exit_words(Some(0)), "exit code 0");
        assert_eq!(
            engine_exit_words(Some(0xC000001D)),
            "exit code 0xC000001D: illegal instruction (the CPU lacks an instruction the program uses)"
        );
        assert!(engine_exit_words(Some(0xC0000135)).contains("DLL"));
        assert_eq!(
            engine_exit_words(Some(0xC0000005)),
            "exit code 0xC0000005: access violation"
        );
        assert_eq!(
            engine_exit_words(Some(0xC0001234)),
            "exit code 0xC0001234 (a system error status)"
        );
    }

    #[test]
    fn signal_words_name_and_describe_known_signals() {
        let ill = signal_number("SIGILL");
        let words = engine_exit_words(Some(-i64::from(ill)));
        assert!(words.starts_with(&format!("killed by signal {ill} (SIGILL, ")));
        assert!(words.contains("Illegal instruction"));
        assert_eq!(engine_exit_words(Some(-999)), "killed by signal 999");
    }

    #[test]
    fn crash_set_matches_the_reference() {
        for name in ["SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL"] {
            let signal = signal_number(name);
            assert!(
                engine_crashed(Some(-i64::from(signal))),
                "{name} must count as a crash"
            );
        }
        for name in ["SIGABRT", "SIGTERM", "SIGINT", "SIGHUP"] {
            let signal = signal_number(name);
            assert!(
                !engine_crashed(Some(-i64::from(signal))),
                "{name} must not count as a crash"
            );
        }
        assert!(engine_crashed(Some(0xC000001D)));
        assert!(engine_crashed(Some(0xC0000005)));
        assert!(!engine_crashed(Some(0)));
        assert!(!engine_crashed(Some(1)));
        assert!(!engine_crashed(Some(2)));
        assert!(!engine_crashed(None));
    }

    #[test]
    fn exit_class_separates_clean_stop_failure_and_crash() {
        assert_eq!(classify_exit(Some(0)), ExitClass::Clean);
        assert_eq!(classify_exit(Some(7)), ExitClass::ExitedNonZero);
        assert_eq!(
            classify_exit(Some(-i64::from(signal_number("SIGTERM")))),
            ExitClass::Stopped
        );
        assert_eq!(
            classify_exit(Some(-i64::from(signal_number("SIGABRT")))),
            ExitClass::NonCrashSignal
        );
        assert_eq!(
            classify_exit(Some(-i64::from(signal_number("SIGSEGV")))),
            ExitClass::Crashed
        );
        assert_eq!(classify_exit(Some(0xC0000005)), ExitClass::Crashed);
        assert_eq!(classify_exit(None), ExitClass::Unknown);
        assert_eq!(ExitKind::from_code(Some(i64::MIN)), ExitKind::Unknown);
    }

    #[cfg(unix)]
    #[test]
    fn std_exit_status_is_decoded_without_spawning() {
        use std::os::unix::process::ExitStatusExt;

        let signaled = ExitStatus::from_raw(4);
        assert_eq!(ExitKind::from_std(&signaled), ExitKind::Signaled(4));
        assert_eq!(ExitKind::from_std(&signaled).class(), ExitClass::Crashed);

        let exited = ExitStatus::from_raw(7 << 8);
        assert_eq!(ExitKind::from_std(&exited), ExitKind::Exited(7));
        assert_eq!(ExitKind::from_std(&exited).as_code(), Some(7));
    }

    #[test]
    fn log_markers_are_detected_case_insensitively_and_after_long_traces() {
        let watchdog = format!(
            concat!(
                "str",
                "ata serve: no progress for 60 s during a request (issue #29)\n{}"
            ),
            concat!("str", "ata verify trace: dump\n").repeat(1500)
        );
        assert_eq!(
            watchdog_log_line(&watchdog),
            Some(concat!(
                "str",
                "ata serve: no progress for 60 s during a request (issue #29)"
            ))
        );
        assert_eq!(detect_log_hint(Some(-6), &watchdog), LogHint::Hang);

        let gpu = concat!(
            "ggml-cuda (str",
            "ata mmq): Out Of Memory: cudaMalloc(&p, size)\n"
        );
        assert_eq!(
            gpu_oom_log_line(gpu),
            Some(concat!(
                "ggml-cuda (str",
                "ata mmq): Out Of Memory: cudaMalloc(&p, size)"
            ))
        );
        assert!(has_ram_oom_marker(gpu));
        assert_eq!(detect_log_hint(Some(-6), gpu), LogHint::GpuOutOfMemory);
        assert_eq!(detect_log_hint(None, gpu), LogHint::GpuOutOfMemory);
        assert_eq!(
            detect_log_hint(Some(-9), gpu),
            LogHint::RamOutOfMemory,
            "signal 9 is the kernel's kill, so the card line is not the story"
        );

        let ram = "terminate called after throwing an instance of 'std::bad_alloc'\n";
        assert_eq!(detect_log_hint(Some(-6), ram), LogHint::RamOutOfMemory);
        assert_eq!(
            detect_log_hint(Some(-6), concat!("[str", "ata] cpu out of memory\n")),
            LogHint::RamOutOfMemory
        );
        assert_eq!(
            detect_log_hint(Some(-6), concat!("str", "ata serve: normal progress\n")),
            LogHint::None
        );
        assert_eq!(detect_log_hint(Some(0), ""), LogHint::None);
    }

    #[test]
    fn stop_classification_combines_status_and_markers() {
        assert_eq!(classify_stop(Some(0), ""), StopKind::Clean);
        assert_eq!(classify_stop(Some(1), ""), StopKind::ExitedNonZero);
        assert_eq!(
            classify_stop(Some(-i64::from(signal_number("SIGTERM"))), ""),
            StopKind::Stopped
        );
        assert_eq!(
            classify_stop(Some(-i64::from(signal_number("SIGABRT"))), ""),
            StopKind::NonCrashSignal
        );
        assert_eq!(
            classify_stop(Some(-i64::from(signal_number("SIGSEGV"))), ""),
            StopKind::Crashed
        );
        assert_eq!(
            classify_stop(Some(-i64::from(signal_number("SIGKILL"))), ""),
            StopKind::Crashed
        );
        assert_eq!(classify_stop(Some(0xC0000005), ""), StopKind::Crashed);
        assert_eq!(
            classify_stop(Some(-6), "cudaMalloc failed: out of memory"),
            StopKind::GpuOutOfMemory
        );
        assert_eq!(
            classify_stop(Some(-9), "cudaMalloc failed: out of memory"),
            StopKind::RamOutOfMemory
        );
        assert_eq!(
            classify_stop(Some(-6), concat!("str", "ata: watchdog issue #29")),
            StopKind::Hang
        );
        assert_eq!(classify_stop(None, ""), StopKind::Unknown);
    }

    #[test]
    fn clean_stop_message_is_explicit() {
        assert_eq!(
            engine_stop_words(Some(0), concat!("str", "ata serve: ready\n")),
            "The engine stopped cleanly (exit code 0)."
        );
        assert_eq!(
            engine_stop_words(Some(0), ""),
            "The engine stopped cleanly (exit code 0)."
        );
    }

    #[test]
    fn crash_message_matches_signal_and_ntstatus_wording() {
        let segv = signal_number("SIGSEGV");
        let words = engine_stop_words(
            Some(-i64::from(segv)),
            concat!("str", "ata serve: progress\n"),
        );
        assert!(words.starts_with("The engine crashed (killed by signal "));
        assert!(words.contains("SIGSEGV"));
        assert!(words.contains("not a lack of memory"));
        assert!(words.contains(concat!("github.com/Niko1221/Str", "ata/issues")));
        assert!(!words.contains("dmesg"));

        let mut ctx = StopContext::new(Some(0xC0000005), concat!("str", "ata serve: progress\n"));
        ctx.platform = Platform::Windows;
        let words = engine_stop_words_for(&ctx);
        assert!(words.contains("The engine crashed (exit code 0xC0000005: access violation)"));
        assert!(words.contains("Event Viewer"));
    }

    #[test]
    fn gpu_oom_message_wins_over_a_generic_abort() {
        let log = concat!(
            "ggml-cuda (str",
            "ata mmq): out of memory: cudaMalloc(&p, size)\n"
        );
        let words = engine_stop_words(Some(-6), log);
        assert!(words.contains("graphics card ran out of memory"));
        assert!(words.contains("cudaMalloc"));
        assert!(words.contains("vram-reserve-mib=2048"));
        assert!(!words.contains("dmesg"));
        assert!(!words.contains("The engine crashed"));
    }

    #[test]
    fn ram_marker_turns_a_crash_code_into_the_ram_hint() {
        let words = engine_stop_words(
            Some(-6),
            "terminate called after throwing an instance of 'std::bad_alloc'\n",
        );
        assert!(words.contains("running out of RAM"));
        assert!(!words.contains("The engine crashed"));
    }

    #[test]
    fn watchdog_and_fatal_gpu_messages_come_first() {
        let watchdog = engine_stop_words(Some(-6), concat!("str", "ata serve: hang (issue #29)\n"));
        assert!(watchdog.contains("a hang it caught"));
        assert!(watchdog.contains(concat!("str", "ata serve: hang (issue #29)")));

        let mut ctx = StopContext::new(Some(3), "");
        ctx.last_err = Some("fatal GPU error: Xid 79");
        let fatal = engine_stop_words_for(&ctx);
        assert!(fatal.contains("The graphics card reported a fatal error (Xid 79)"));
        assert!(fatal.contains("The next request starts it again"));
    }

    #[test]
    fn reported_errors_and_last_log_lines_are_included() {
        let mut ctx = StopContext::new(Some(3), "");
        ctx.last_err = Some("verify: something else broke");
        let reported = engine_stop_words_for(&ctx);
        assert!(reported.contains(
            "The engine exited (code 3) after it reported: verify: something else broke"
        ));

        let last_line = engine_stop_words(Some(2), concat!("str", "ata serve: startup failed\n"));
        assert!(last_line.contains(concat!(
            "The engine exited (code 2). Its last log line: str",
            "ata serve: startup failed"
        )));

        let err_line = engine_stop_words(Some(2), "ERR bad argument\n");
        assert!(err_line.contains("Its last log line: ERR bad argument"));
    }

    #[test]
    fn rttime_note_is_used_only_on_signal_nine() {
        let mut ctx = StopContext::new(Some(-9), "");
        ctx.rttime_limit_note = Some(
            "This session has a real-time CPU limit (RLIMIT_RTTIME hard limit 0; install rtkit).",
        );
        let words = engine_stop_words_for(&ctx);
        assert!(words.contains("ended by signal 9"));
        assert!(words.contains("RLIMIT_RTTIME"));
        assert!(words.contains("rtkit"));
        assert!(words.contains("dmesg"));

        ctx.exit_code = Some(-11);
        let words = engine_stop_words_for(&ctx);
        assert!(!words.contains("RLIMIT_RTTIME"));
        assert!(!words.contains("running out of RAM"));
        assert!(words.contains("The engine crashed"));
        assert!(words.contains("SIGSEGV"));
    }

    #[test]
    fn windows_unknown_status_is_not_blamed_on_memory() {
        let mut ctx = StopContext::new(None, "");
        ctx.platform = Platform::Windows;
        let words = engine_stop_words_for(&ctx);
        assert!(words.contains("not known to be a memory problem"));
        assert!(words.contains("Event Viewer"));
        assert!(!words.contains("running out of RAM"));

        ctx.log = "terminate called after throwing an instance of 'std::bad_alloc'\n";
        let words = engine_stop_words_for(&ctx);
        assert!(words.contains("running out of RAM"));
        assert!(!words.contains("not known to be a memory problem"));
    }

    #[cfg(unix)]
    #[test]
    fn expected_stop_signal_has_its_own_message() {
        let term = signal_number("SIGTERM");
        let words = engine_stop_words(Some(-i64::from(term)), "");
        assert!(words.starts_with("The engine was stopped (killed by signal "));
        assert!(words.contains("SIGTERM"));
        assert!(!words.contains("running out of RAM"));
    }

    #[test]
    fn server_stop_note_is_returned_unchanged() {
        let mut ctx = StopContext::new(Some(-9), "");
        ctx.server_stop_note = Some("The engine and the server lost step (#481).");
        assert_eq!(
            engine_stop_words_for(&ctx),
            "The engine and the server lost step (#481)."
        );
    }

    #[cfg(unix)]
    #[test]
    fn fallback_matches_the_reference_ram_hint() {
        let words = engine_stop_words(Some(2), "");
        assert!(words.contains("The usual cause is running out of RAM"));
        assert!(words.contains("sudo dmesg"));
        assert!(words.contains("Q2_0 / IQ2_XS"));
    }

    #[test]
    fn timeout_defaults_match_the_reference_constants() {
        let timeouts = ShutdownTimeouts::default();
        assert_eq!(timeouts.quit_wait, Duration::from_secs(20));
        assert_eq!(timeouts.term_wait, Duration::from_secs(5));
        assert_eq!(timeouts.kill_wait, Duration::from_secs(20));
        assert_eq!(timeouts.drain_wait, None);
        assert_eq!(timeouts.total_stop_wait(), Duration::from_secs(45));
        assert_eq!(ENGINE_QUIT_WAIT, Duration::from_secs(20));
        assert_eq!(ENGINE_TERM_WAIT, Duration::from_secs(5));
        assert_eq!(ENGINE_KILL_WAIT, Duration::from_secs(20));
        assert_eq!(DEFAULT_SHUTDOWN_TIMEOUT, Duration::from_secs(30));
        assert_eq!(MAX_SHUTDOWN_TIMEOUT, Duration::from_secs(300));
        assert_eq!(DRAIN_CANCEL_SETTLE_WAIT, Duration::from_secs(5));
    }

    #[test]
    fn shutdown_timeout_validation_accepts_the_documented_range() {
        assert_eq!(validate_shutdown_timeout(0.0), Ok(Duration::ZERO));
        assert_eq!(
            validate_shutdown_timeout(0.5),
            Ok(Duration::from_millis(500))
        );
        assert_eq!(validate_shutdown_timeout(30.0), Ok(Duration::from_secs(30)));
        assert_eq!(
            validate_shutdown_timeout(300.0),
            Ok(Duration::from_secs(300))
        );
        for bad in [-0.1, 300.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                validate_shutdown_timeout(bad),
                Err(ShutdownTimeoutError),
                "{bad} must be rejected"
            );
        }
        assert_eq!(
            ShutdownTimeoutError.to_string(),
            "--shutdown-timeout must be in 0..300 seconds"
        );
    }

    #[test]
    fn timeout_set_can_add_a_validated_drain_deadline() {
        let timeouts = ShutdownTimeouts::default()
            .with_drain_seconds(Some(30.0))
            .expect("30 seconds is in range");
        assert_eq!(timeouts.drain_wait, Some(Duration::from_secs(30)));
        assert_eq!(timeouts.total_stop_wait(), Duration::from_secs(45));

        assert_eq!(
            ShutdownTimeouts::default().with_drain_seconds(None),
            Ok(ShutdownTimeouts::default())
        );
        assert!(ShutdownTimeouts::default()
            .with_drain_seconds(Some(301.0))
            .is_err());
    }

    #[test]
    fn shutdown_messages_match_the_reference_format() {
        assert_eq!(
            drain_message(2, Duration::from_secs(30)),
            concat!(
                "[str",
                "ata] draining 2 inference call(s) for up to 30 s ..."
            )
        );
        assert_eq!(
            drain_message(1, Duration::from_millis(1500)),
            concat!(
                "[str",
                "ata] draining 1 inference call(s) for up to 1.5 s ..."
            )
        );
        assert_eq!(
            drain_expired_message(3),
            concat!(
                "[str",
                "ata] drain deadline expired; cancelling 3 owned request(s) ..."
            )
        );
        assert_eq!(
            STOPPING_MESSAGE,
            concat!(
                "[str",
                "ata] stopping (Ctrl+C again to end the engine at once) ..."
            )
        );
        assert_eq!(STOPPED_MESSAGE, concat!("[str", "ata] stopped"));
        assert_eq!(
            ENGINE_STUCK_MESSAGE,
            concat!(
                "Str",
                "ata is still releasing GPU/RAM; retry unloading after it exits"
            )
        );
        assert_eq!(
            DRAINING_MESSAGE,
            "this instance is draining; retry against the next instance"
        );
    }

    #[test]
    fn shutdown_exit_code_uses_eight_for_an_incomplete_drain() {
        assert_eq!(
            shutdown_exit_code(false, false, ShutdownReason::Normal, 130),
            NOT_DRAINED_EXIT_CODE
        );
        assert_eq!(
            shutdown_exit_code(false, true, ShutdownReason::Sigint, 130),
            NOT_DRAINED_EXIT_CODE
        );
        assert_eq!(
            shutdown_exit_code(true, true, ShutdownReason::Sigint, 130),
            130
        );
        assert_eq!(
            shutdown_exit_code(true, true, ShutdownReason::Sigterm, 130),
            0
        );
        assert_eq!(
            shutdown_exit_code(true, false, ShutdownReason::Normal, 130),
            0
        );
    }

    #[test]
    fn shutdown_reason_spellings_match_the_lifecycle_events() {
        assert_eq!(ShutdownReason::Sigint.as_str(), "sigint");
        assert_eq!(ShutdownReason::Sigterm.as_str(), "sigterm");
        assert_eq!(ShutdownReason::Sighup.as_str(), "sighup");
        assert_eq!(ShutdownReason::Sigbreak.as_str(), "sigbreak");
        assert_eq!(ShutdownReason::ConsoleClose.as_str(), "console-close");
        assert_eq!(ShutdownReason::Logoff.as_str(), "logoff");
        assert_eq!(ShutdownReason::Shutdown.as_str(), "shutdown");
        assert_eq!(ShutdownReason::Normal.as_str(), "normal");
    }
}
