//! `bitinf tune`: list/read tuning jobs and show an offline sweep plan.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py::_tune`,
//! `legacy_control/tuning.py::plan_tuning` (the static dimension table is
//! ported; the engine's flag inventory is not read) and
//! `legacy_control/tune_history.py` job store
//! (`<state_base>/tuning/<job-id>/job.json`). This port lists jobs, reads one
//! job, prints a plan from the static dimension table, runs a bounded sweep
//! through a local `--measure-command` hook (recording baseline/candidates/
//! recommendation in job.json), and shows the newest job with `report`.
//! `auto`, `apply` and `rollback` still need the full tuning harness.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::download::atomic_write_text;
use bitinf_control::feed_fetch::sha256_hex;
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};
use crate::downloads_cmd::state_base;

const BACKENDS: &[&str] = &["metal", "cuda", "hip", "sycl", "cpu"];

#[derive(Debug, Args)]
#[command(about = "List/read tuning jobs or show an offline tuning plan (no engine measurement)")]
#[command(
    after_help = "Offline. Not implemented (live measurement actions, exit 5): auto, report, run, apply, rollback."
)]
pub struct TuneArgs {
    #[command(subcommand)]
    command: TuneCommand,
    /// Tuning state folder (default: legacy_TUNE_DIR or <state_base>/tuning)
    #[arg(long, value_name = "DIR", global = true)]
    state_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum TuneCommand {
    /// List recorded tuning jobs
    List,
    /// Read a job's durable state and report
    Status {
        /// Job id
        job_id: String,
    },
    /// Show what a sweep would search, and why it cannot run offline
    Plan(TunePlanArgs),
    /// Live action: bounded tuning search with a preset (not implemented offline)
    Auto(TuneAutoArgs),
    /// Show the most recent recorded tuning job
    Report,
    /// Run a bounded local sweep through a measurement command hook (no engine protocol harness)
    Run {
        /// Engine binary label recorded in the plan (informational)
        #[arg(long)]
        engine: Option<String>,
        /// Backend family the measurements belong to
        #[arg(long, value_enum)]
        backend: BackendArg,
        /// Model identifier the measurements belong to
        #[arg(long)]
        model: String,
        /// Objective to optimize
        #[arg(long, value_enum, default_value_t = ObjectiveArg::Generation)]
        objective: ObjectiveArg,
        /// Candidate configurations to measure (plus the baseline)
        #[arg(long, default_value_t = 2)]
        trials: u32,
        /// Paired repeats per candidate
        #[arg(long, default_value_t = 1)]
        repeats: u32,
        /// Local measurement hook: command printing tokens_per_s (or JSON {"tokens_per_s": N}); receives legacy_TUNE_ARGS/legacy_TUNE_MODEL/legacy_TUNE_BACKEND
        #[arg(long, value_name = "COMMAND")]
        measure_command: Option<String>,
        /// Engine HTTP endpoint (loopback http://127.0.0.1:PORT) measured like bench (non-streaming chat completions)
        #[arg(long, value_name = "URL")]
        endpoint: Option<String>,
        /// Bearer token for --endpoint
        #[arg(long)]
        api_key: Option<String>,
        /// Prompt for --endpoint measurements
        #[arg(long)]
        prompt: Option<String>,
        /// max_tokens for --endpoint measurements
        #[arg(long)]
        max_tokens: Option<u32>,
    },
    /// Live action: apply a recommendation (not implemented offline)
    Apply {
        job_id: String,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Restore the configuration saved before a tune apply
    Rollback {
        application_id: String,
        /// Restore even when the config changed after the apply
        #[arg(long)]
        force: bool,
    },
}

#[derive(Debug, Args)]
struct TunePlanArgs {
    /// Engine binary to interrogate and measure
    #[arg(long)]
    engine: Option<String>,
    /// Backend family the engine package claims
    #[arg(long, value_enum)]
    backend: Option<BackendArg>,
    /// Model identifier the measurements belong to
    #[arg(long)]
    model: Option<String>,
    /// Run config to read backend/model from when flags are omitted
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Objective to optimize
    #[arg(long, value_enum, default_value_t = ObjectiveArg::Generation)]
    objective: ObjectiveArg,
    /// Bounded short sweep
    #[arg(long, default_value_t = 16)]
    trials: u32,
    /// Displayed total-time bound in seconds
    #[arg(long = "time", default_value_t = 1800.0)]
    total_time: f64,
    /// Paired repeats per candidate
    #[arg(long, default_value_t = 3)]
    repeats: u32,
    /// Hold a dimension constant instead of searching it (repeatable)
    #[arg(long = "hold")]
    hold: Vec<String>,
}

#[derive(Debug, Args)]
struct TuneAutoArgs {
    /// Installed model, profile or run config to tune
    target: Option<String>,
    /// Only plan; start nothing
    #[arg(long)]
    plan: bool,
    #[arg(long, default_value = "quick")]
    mode: String,
    #[arg(long, default_value = "speed")]
    goal: String,
    #[arg(long, default_value_t = 0)]
    leave_ram: u32,
    #[arg(long, value_enum, default_value_t = UseArg::Chat)]
    r#use: UseArg,
    #[arg(long, default_value_t = 1)]
    concurrency: u32,
    #[arg(long)]
    allow_small_differences: bool,
    #[arg(long)]
    allow_not_repeatable: bool,
    #[arg(long)]
    name: Option<String>,
    #[arg(long = "time")]
    minutes: Option<f64>,
    #[arg(long)]
    no_save: bool,
    #[arg(long)]
    gpu_lock: Option<String>,
    #[arg(long)]
    no_quiet_check: bool,
    #[arg(long)]
    serve_dir: Option<PathBuf>,
    #[arg(long)]
    work_dir: Option<PathBuf>,
    #[arg(long)]
    status_file: Option<PathBuf>,
    #[arg(long, default_value_t = 900.0)]
    boot_timeout: f64,
    /// Local measurement hook command (prints tokens_per_s); required for a local sweep
    #[arg(long, value_name = "COMMAND")]
    measure_command: Option<String>,
    /// Engine binary label recorded in the plan
    #[arg(long)]
    engine: Option<String>,
    /// Backend family (default cuda)
    #[arg(long, value_enum)]
    backend: Option<BackendArg>,
    /// Model identifier override
    #[arg(long)]
    model: Option<String>,
    /// Engine HTTP endpoint (loopback http://127.0.0.1:PORT) measured like bench
    #[arg(long, value_name = "URL")]
    endpoint: Option<String>,
    /// Bearer token for --endpoint
    #[arg(long)]
    api_key: Option<String>,
    /// Prompt for --endpoint measurements
    #[arg(long)]
    prompt: Option<String>,
    /// max_tokens for --endpoint measurements
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Trial count override (default: quick 4, thorough 8)
    #[arg(long)]
    trials: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Metal,
    Cuda,
    Hip,
    Sycl,
    Cpu,
}

impl BackendArg {
    fn as_str(self) -> &'static str {
        match self {
            BackendArg::Metal => "metal",
            BackendArg::Cuda => "cuda",
            BackendArg::Hip => "hip",
            BackendArg::Sycl => "sycl",
            BackendArg::Cpu => "cpu",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ObjectiveArg {
    Generation,
    Prefill,
    Latency,
}

impl ObjectiveArg {
    fn as_str(self) -> &'static str {
        match self {
            ObjectiveArg::Generation => "generation",
            ObjectiveArg::Prefill => "prefill",
            ObjectiveArg::Latency => "latency",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum UseArg {
    Chat,
    Coding,
}

fn store_root(platform: &Platform, explicit: Option<&PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path.clone();
    }
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("TUNE_DIR")) {
        return PathBuf::from(path);
    }
    state_base(platform).join("tuning")
}

fn valid_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !id.contains("..")
}

/// legacy `tuning.DIMENSIONS` (4f07a6b18 `legacy_control/tuning.py`): the
/// static searchable dimensions, values, backend families and notes. The
/// engine's own flag inventory is still not read in this port.
fn all_dimensions() -> Vec<Value> {
    vec![
        json!({"id": "ple_io", "flags": ["--ple-io"], "values": ["direct", "mmap", "ram"],
            "backends": ["metal", "cuda", "hip", "sycl", "cpu"],
            "help": "How the n-gram table is read: unbuffered SSD reads, mmap, or locked in RAM.",
            "benchmark_only": false}),
        json!({"id": "kv", "flags": ["--kv"], "values": ["fp16", "int8", "q4_0", "k8v4"],
            "backends": ["metal", "cuda", "hip", "sycl", "cpu"],
            "help": "KV storage format. Lower precision is cheaper and slightly less exact.",
            "benchmark_only": false}),
        json!({"id": "kv_grow", "flags": ["--kv-grow"], "values": [false, true],
            "backends": ["metal", "cuda", "hip", "sycl", "cpu"],
            "help": "Allocate KV only for the cells actually reached, returning VRAM to the expert cache.",
            "benchmark_only": false}),
        json!({"id": "expert_cache", "flags": ["--expert-cache"],
            "values": [0, 1024, 2048, 4096, 8192, 12288, 16384],
            "backends": ["cuda", "hip", "sycl"],
            "help": "MiB of device memory for the expert cache.",
            "benchmark_only": false}),
        json!({"id": "host_core", "flags": ["--host-core"], "values": ["first", "last"],
            "backends": ["cuda", "hip"],
            "help": "Which cores run the host-side work.",
            "benchmark_only": false}),
        json!({"id": "pool_affinity", "flags": ["--pool-affinity"], "values": ["all", "p-cores", "auto"],
            "backends": ["cuda", "hip"],
            "help": "CPU pool affinity for the expert I/O threads.",
            "benchmark_only": false}),
        json!({"id": "pool_workers", "flags": ["--pool-workers"], "values": [0, 2, 4, 8, 12, 16],
            "backends": ["cuda", "hip"],
            "help": "I/O workers; 0 means every physical core except the host's.",
            "benchmark_only": false}),
        json!({"id": "spec_min_p", "flags": ["--spec-min-p"], "values": [0.001, 0.1, 0.5, 0.9],
            "backends": ["metal", "cuda", "hip", "sycl", "cpu"],
            "help": "Draft-acceptance floor: how confident a speculative token must be to be proposed.",
            "benchmark_only": false}),
        json!({"id": "vram_reserve", "flags": ["--vram-reserve-mib"],
            "values": [256, 512, 768, 1024, 1280, 1536],
            "backends": ["cuda", "hip"],
            "help": "Device memory left free for other programs. NVIDIA/AMD only.",
            "benchmark_only": false}),
        json!({"id": "pcie_frac", "flags": ["--pcie-frac"], "values": [0.0, 0.25, 0.5, 0.75, 0.95],
            "backends": ["cuda", "hip"],
            "help": "Share of PCIe bandwidth the expert streamer may use. NVIDIA/AMD only.",
            "benchmark_only": false}),
        json!({"id": "prompt_cache_tail", "flags": ["--prompt-cache-tail"], "values": [false, true],
            "backends": ["cuda", "hip", "sycl"],
            "help": "Prompt-cache tail retention. BENCHMARK ONLY: measured, never exported.",
            "benchmark_only": true}),
    ]
}

/// legacy `tuning._why_excluded`: why a backend never sees a dimension.
fn dimension_excluded(dim: &Value, backend: &str) -> Option<String> {
    let offered = dim
        .get("backends")
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(backend)));
    if offered {
        return None;
    }
    if backend == "metal" {
        match dim.get("id").and_then(Value::as_str).unwrap_or("") {
            "vram_reserve" | "pcie_frac" | "expert_cache" => {
                return Some("the Apple Silicon engine does not parse this flag; it is an NVIDIA/AMD device concept, so a sweep could only record a boot failure".to_string())
            }
            "host_core" | "pool_affinity" | "pool_workers" => {
                return Some("the Metal build's CPU-side pool is not exposed; the flag parses but its entry point is one of the unported kernels".to_string())
            }
            _ => {}
        }
    }
    Some(format!("not a {backend} setting"))
}

fn measure_tokens_per_s(
    command: &str,
    engine: Option<&str>,
    backend: &str,
    model: &str,
    args: &str,
) -> Result<f64, String> {
    let mut builder = if cfg!(windows) {
        let mut builder = Command::new("cmd");
        builder.args(["/C", command]);
        builder
    } else {
        let mut builder = Command::new("sh");
        builder.args(["-c", command]);
        builder
    };
    builder
        .env(crate::a5_common::legacy_env("TUNE_ARGS"), args)
        .env(crate::a5_common::legacy_env("TUNE_MODEL"), model)
        .env(crate::a5_common::legacy_env("TUNE_BACKEND"), backend)
        .env(
            crate::a5_common::legacy_env("TUNE_ENGINE"),
            engine.unwrap_or(""),
        );
    let output = builder
        .output()
        .map_err(|error| format!("could not start measurement command: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "measurement command exited with status {}: {}",
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "signal".to_string()),
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err("measurement command printed no value".to_string());
    }
    if let Ok(value) = trimmed.parse::<f64>() {
        if value.is_finite() && value > 0.0 {
            return Ok(value);
        }
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(number) = value
            .get("tokens_per_s")
            .or_else(|| value.get("value"))
            .and_then(Value::as_f64)
        {
            if number.is_finite() && number > 0.0 {
                return Ok(number);
            }
        }
    }
    Err(format!(
        "measurement command output is not tokens_per_s: {}",
        trimmed.chars().take(120).collect::<String>()
    ))
}

fn measure_candidate(
    command: &str,
    engine: Option<&str>,
    backend: &str,
    model: &str,
    args: &str,
    repeats: u32,
) -> Result<(f64, usize), String> {
    let mut values = Vec::new();
    for _ in 0..repeats.max(1) {
        values.push(measure_tokens_per_s(command, engine, backend, model, args)?);
    }
    let median = median(values.clone()).ok_or_else(|| "no measurements".to_string())?;
    Ok((median, values.len()))
}

fn dimension_args(dim: &Value, value: &Value) -> Result<String, String> {
    let flag = dim
        .get("flags")
        .and_then(Value::as_array)
        .and_then(|flags| flags.first())
        .and_then(Value::as_str)
        .ok_or_else(|| "dimension has no flag".to_string())?;
    Ok(match value {
        Value::Bool(true) => flag.to_string(),
        Value::Bool(false) | Value::Null => String::new(),
        other => format!("{flag} {}", other.to_string().trim_matches('"')),
    })
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[mid - 1] + values[mid]) / 2.0)
    } else {
        Some(values[mid])
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_source(
    command: Option<&str>,
    endpoint: Option<&str>,
    api_key: Option<&str>,
    prompt: Option<&str>,
    max_tokens: Option<u32>,
    engine: Option<&str>,
    backend: &str,
    model: &str,
    args: &str,
    repeats: u32,
) -> Result<(f64, usize), String> {
    if let Some(url) = endpoint {
        let prompt = prompt.unwrap_or("Say hello.");
        let max_tokens = max_tokens.unwrap_or(16);
        let api_key = api_key.unwrap_or("local");
        let mut values = Vec::new();
        for _ in 0..repeats.max(1) {
            let (measured, _latency) =
                crate::bench_cmd::local_benchmark(url, model, prompt, max_tokens, api_key, false)
                    .map_err(|error| error.message)?;
            let value = measured["output_tok_s"].as_f64().ok_or_else(|| {
                "endpoint response had no completion_tokens/output_tok_s".to_string()
            })?;
            if !value.is_finite() || value <= 0.0 {
                return Err("endpoint measurement was not a positive tokens_per_s".to_string());
            }
            values.push(value);
        }
        let median = median(values.clone()).ok_or_else(|| "no measurements".to_string())?;
        return Ok((median, values.len()));
    }
    let command = command.ok_or_else(|| {
        "tune run needs --measure-command COMMAND or --endpoint http://127.0.0.1:PORT".to_string()
    })?;
    measure_candidate(command, engine, backend, model, args, repeats)
}

fn execute(
    platform: &Platform,
    args: TuneArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let root = store_root(platform, args.state_dir.as_ref());
    let result = (|| -> CmdResult<String> {
        match args.command {
            TuneCommand::List => {
                let mut jobs = Vec::new();
                if let Ok(entries) = fs::read_dir(&root) {
                    let mut dirs: Vec<PathBuf> =
                        entries.flatten().map(|entry| entry.path()).collect();
                    dirs.sort();
                    for dir in dirs {
                        let file = dir.join("job.json");
                        if !file.is_file() {
                            continue;
                        }
                        let Ok((data, _)) = read_json_file(&file, "tuning job") else {
                            continue;
                        };
                        let plan = data.get("plan").cloned().unwrap_or(json!({}));
                        jobs.push(json!({
                            "id": data.get("id").cloned().unwrap_or(Value::Null),
                            "state": data.get("state").cloned().unwrap_or(Value::Null),
                            "backend": plan.get("backend").cloned().unwrap_or(Value::Null),
                            "objective": plan.get("objective").cloned().unwrap_or(Value::Null),
                        }));
                    }
                }
                let human = if jobs.is_empty() {
                    "no tuning jobs recorded".to_string()
                } else {
                    jobs.iter()
                        .map(|job| {
                            let id: String =
                                job["id"].as_str().unwrap_or("").chars().take(12).collect();
                            format!(
                                "{}  {:<10} {:<8} {}",
                                id,
                                job["state"].as_str().unwrap_or("?"),
                                job["backend"].as_str().unwrap_or("?"),
                                job["objective"].as_str().unwrap_or("?")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_list",
                        "state_dir": root.to_string_lossy(),
                        "jobs": jobs,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Status { job_id } => {
                if !valid_job_id(&job_id) {
                    return Err(CmdError::input(format!("invalid job id {job_id:?}")));
                }
                let file = root.join(&job_id).join("job.json");
                if !file.is_file() {
                    return Err(CmdError::data(format!("no tuning job {job_id}")));
                }
                let (data, _) = read_json_file(&file, "tuning job")?;
                let plan = data.get("plan").cloned().unwrap_or(json!({}));
                let report = data.get("report").cloned().unwrap_or(json!({}));
                let mut lines = vec![
                    format!(
                        "job       {}",
                        data.get("id").and_then(Value::as_str).unwrap_or(&job_id)
                    ),
                    format!(
                        "state     {}",
                        data.get("state").and_then(Value::as_str).unwrap_or("?")
                    ),
                    format!(
                        "backend   {}  objective {}",
                        plan.get("backend").and_then(Value::as_str).unwrap_or("?"),
                        plan.get("objective").and_then(Value::as_str).unwrap_or("?")
                    ),
                ];
                if report.is_object() && report.as_object().is_some_and(|o| !o.is_empty()) {
                    lines.push(format!(
                        "metric    {} (higher is better: {})",
                        report.get("metric").and_then(Value::as_str).unwrap_or("?"),
                        report
                            .get("higher_is_better")
                            .and_then(Value::as_bool)
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "?".into())
                    ));
                    lines.push(format!(
                        "trials    {} of {}",
                        report
                            .get("trials_run")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                        plan.get("max_trials").and_then(Value::as_u64).unwrap_or(0)
                    ));
                    if report
                        .get("recommendation_available")
                        .and_then(Value::as_bool)
                        == Some(true)
                    {
                        if let Some(rec) = report.get("recommendation") {
                            lines.push(format!(
                                "recommend index {} median {} (baseline {})",
                                rec.get("candidate_index")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0),
                                rec.get("median").cloned().unwrap_or(Value::Null),
                                rec.get("baseline_median").cloned().unwrap_or(Value::Null)
                            ));
                        }
                    } else {
                        lines.push(format!(
                            "recommend none - {}",
                            report.get("reason").and_then(Value::as_str).unwrap_or("")
                        ));
                    }
                }
                match output {
                    OutputFormat::Human => Ok(lines.join("\n")),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_job",
                        "job": data,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Report => {
                let mut jobs: Vec<(PathBuf, Value)> = Vec::new();
                if let Ok(entries) = fs::read_dir(&root) {
                    let mut dirs: Vec<PathBuf> =
                        entries.flatten().map(|entry| entry.path()).collect();
                    dirs.sort();
                    dirs.reverse();
                    for dir in dirs {
                        let file = dir.join("job.json");
                        if let Ok((data, _)) = read_json_file(&file, "tuning job") {
                            jobs.push((file, data));
                            break;
                        }
                    }
                }
                let (path, job) = jobs
                    .pop()
                    .ok_or_else(|| CmdError::data("no tuning job recorded"))?;
                let report = job.get("report").cloned().unwrap_or(Value::Null);
                match output {
                    OutputFormat::Human => Ok(format!(
                        "job       {}\nstate     {}\nmetric    {}\nbaseline  {}",
                        job.get("id").and_then(Value::as_str).unwrap_or("?"),
                        job.get("state").and_then(Value::as_str).unwrap_or("?"),
                        report.get("metric").and_then(Value::as_str).unwrap_or("?"),
                        report.get("baseline").cloned().unwrap_or(Value::Null)
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_report",
                        "job": job,
                        "job_path": path.to_string_lossy(),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Run {
                engine,
                backend,
                model,
                objective,
                trials,
                repeats,
                measure_command,
                endpoint,
                api_key,
                prompt,
                max_tokens,
            } => {
                let command = measure_command.as_deref();
                if command.is_none() && endpoint.is_none() {
                    return Err(CmdError::input(
                        "tune run needs --measure-command COMMAND or --endpoint http://127.0.0.1:PORT",
                    ));
                }
                if trials == 0 {
                    return Err(CmdError::input("--trials must be at least 1"));
                }
                if repeats == 0 {
                    return Err(CmdError::input("--repeats must be at least 1"));
                }
                let backend_name = backend.as_str();
                let dimensions: Vec<Value> = all_dimensions()
                    .into_iter()
                    .filter(|dim| dimension_excluded(dim, backend_name).is_none())
                    .collect();
                let mut failures = Vec::new();
                let baseline_args = String::new();
                let baseline = match measure_source(
                    command,
                    endpoint.as_deref(),
                    api_key.as_deref(),
                    prompt.as_deref(),
                    max_tokens,
                    engine.as_deref(),
                    backend_name,
                    &model,
                    &baseline_args,
                    repeats,
                ) {
                    Ok((median, measured)) => json!({"median": median, "measured": measured}),
                    Err(error) => {
                        return Err(CmdError::data(format!(
                            "tune run baseline measurement failed: {error}"
                        )))
                    }
                };
                let baseline_median = baseline["median"].as_f64().unwrap_or(0.0);
                let mut trials_run = 0usize;
                let mut best: Option<(usize, f64, String, String, Value, Value)> = None;
                if !dimensions.is_empty() {
                    for trial in 0..trials as usize {
                        let dim = &dimensions[trial % dimensions.len()];
                        let values = dim["values"].as_array().cloned().unwrap_or_default();
                        if values.is_empty() {
                            continue;
                        }
                        let value = values[(trial / dimensions.len()) % values.len()].clone();
                        let args = match dimension_args(dim, &value) {
                            Ok(args) => args,
                            Err(error) => {
                                failures.push(
                                    json!({"index": trial, "status": "skipped", "reason": error}),
                                );
                                continue;
                            }
                        };
                        match measure_source(
                            command,
                            endpoint.as_deref(),
                            api_key.as_deref(),
                            prompt.as_deref(),
                            max_tokens,
                            engine.as_deref(),
                            backend_name,
                            &model,
                            &args,
                            repeats,
                        ) {
                            Ok((median_value, measured)) => {
                                trials_run += 1;
                                let better = best
                                    .as_ref()
                                    .map(|(_, current, ..)| median_value > *current)
                                    .unwrap_or(true);
                                if better {
                                    best = Some((
                                        trial,
                                        median_value,
                                        args.clone(),
                                        dim["id"].as_str().unwrap_or("").to_string(),
                                        value.clone(),
                                        json!({"median": median_value, "measured": measured, "args": args}),
                                    ));
                                }
                            }
                            Err(error) => failures.push(json!({
                                "index": trial,
                                "status": "failed",
                                "reason": error,
                                "args": args,
                            })),
                        }
                    }
                }
                let (recommendation_available, recommendation, reason) = match &best {
                    Some((index, value, args, dim, selected, detail))
                        if *value > baseline_median =>
                    {
                        (
                            true,
                            json!({
                                "candidate_index": index,
                                "median": value,
                                "baseline_median": baseline_median,
                                "args": args,
                                "dimension": dim,
                                "value": selected,
                                "measured": detail["measured"],
                            }),
                            Value::Null,
                        )
                    }
                    Some((_, _, _, _, _, _)) => (
                        false,
                        Value::Null,
                        json!("no candidate improved on the baseline measurement"),
                    ),
                    None => (
                        false,
                        Value::Null,
                        json!("no dimension candidate could be measured"),
                    ),
                };
                let created = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0);
                let job_id = format!(
                    "job-{:016x}",
                    (created ^ ((std::process::id() as u128) << 64)) & u128::from(u64::MAX)
                );
                let job = json!({
                    "schema_version": 1,
                    "id": job_id,
                    "state": "completed",
                    "plan": {
                        "backend": backend_name,
                        "objective": objective.as_str(),
                        "engine": engine.clone().unwrap_or_else(|| "(measurement hook)".to_string()),
                        "model": model,
                        "max_trials": trials,
                        "repeats": repeats,
                        "dimensions": dimensions.iter().map(|dim| dim["id"].clone()).collect::<Vec<_>>(),
                        "note": "measured through the local --measure-command hook; no engine protocol harness",
                    },
                    "report": {
                        "metric": "tokens_per_s",
                        "higher_is_better": true,
                        "trials_run": trials_run,
                        "baseline": baseline,
                        "recommendation_available": recommendation_available,
                        "recommendation": recommendation,
                        "reason": reason,
                        "failures": failures,
                    },
                });
                let job_dir = root.join(&job_id);
                fs::create_dir_all(&job_dir).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", job_dir.display()))
                })?;
                let job_path = job_dir.join("job.json");
                let mut text = serde_json::to_string_pretty(&job)
                    .map_err(|error| CmdError::new(2, format!("could not encode job: {error}")))?;
                text.push('\n');
                atomic_write_text(&job_path, &text).map_err(|error| {
                    CmdError::data(format!("could not write {}: {error}", job_path.display()))
                })?;
                match output {
                    OutputFormat::Human => Ok(format!(
                        "job       {}\nstate     completed\nbaseline  {:.4} tok/s\ntrials    {} of {} scheduled\nrecommend {}",
                        job["id"].as_str().unwrap_or(""),
                        baseline_median,
                        trials_run,
                        trials,
                        if recommendation_available {
                            format!(
                                "candidate {} ({:.4} tok/s vs baseline {:.4})",
                                recommendation["candidate_index"].as_u64().unwrap_or(0),
                                recommendation["median"].as_f64().unwrap_or(0.0),
                                baseline_median
                            )
                        } else {
                            reason.as_str().unwrap_or("none").to_string()
                        }
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_run",
                        "job": job,
                        "job_path": job_path.to_string_lossy(),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Auto(auto) => {
                let backend_name = auto.backend.unwrap_or(BackendArg::Cuda).as_str();
                let model = auto
                    .model
                    .clone()
                    .or_else(|| auto.target.clone())
                    .unwrap_or_else(|| "model".to_string());
                if auto.plan {
                    let value = json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_auto_plan",
                        "mode": auto.mode,
                        "goal": auto.goal,
                        "backend": backend_name,
                        "model": model,
                        "would_measure": !auto.no_save,
                        "note": "auto runs the local measurement-hook sweep and saves a preset unless --no-save; no engine protocol harness",
                    });
                    return match output {
                        OutputFormat::Human => Ok(format!(
                            "auto plan: model {model}, backend {backend_name}, mode {}, goal {} (local measurement hook)",
                            auto.mode, auto.goal
                        )),
                        OutputFormat::Json => serde_json::to_string(&value)
                            .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                    };
                }
                if auto.mode != "quick" && auto.mode != "thorough" {
                    return Err(CmdError::input("--mode must be quick or thorough"));
                }
                let command = auto.measure_command.as_deref();
                if command.is_none() && auto.endpoint.is_none() {
                    return Err(CmdError::input(
                        "tune auto needs --measure-command COMMAND or --endpoint http://127.0.0.1:PORT",
                    ));
                }
                let trials: u32 =
                    auto.trials
                        .unwrap_or(if auto.mode == "thorough" { 8 } else { 4 });
                if trials == 0 || trials > 64 {
                    return Err(CmdError::input("--trials must be in 1..64"));
                }
                let dimensions: Vec<Value> = all_dimensions()
                    .into_iter()
                    .filter(|dim| dimension_excluded(dim, backend_name).is_none())
                    .collect();
                let baseline = measure_source(
                    command,
                    auto.endpoint.as_deref(),
                    auto.api_key.as_deref(),
                    auto.prompt.as_deref(),
                    auto.max_tokens,
                    auto.engine.as_deref(),
                    backend_name,
                    &model,
                    "",
                    1,
                )
                .map_err(|error| CmdError::data(format!("tune auto baseline failed: {error}")))?;
                let baseline_median = baseline.0;
                let mut trials_log = Vec::new();
                let mut best: Option<(usize, f64, String, String)> = None;
                for trial in 0..trials as usize {
                    if dimensions.is_empty() {
                        break;
                    }
                    let dim = &dimensions[trial % dimensions.len()];
                    let values = dim["values"].as_array().cloned().unwrap_or_default();
                    if values.is_empty() {
                        continue;
                    }
                    let value = values[(trial / dimensions.len()) % values.len()].clone();
                    let args = match dimension_args(dim, &value) {
                        Ok(args) => args,
                        Err(error) => {
                            trials_log.push(
                                json!({"index": trial, "status": "skipped", "reason": error}),
                            );
                            continue;
                        }
                    };
                    match measure_source(
                        command,
                        auto.endpoint.as_deref(),
                        auto.api_key.as_deref(),
                        auto.prompt.as_deref(),
                        auto.max_tokens,
                        auto.engine.as_deref(),
                        backend_name,
                        &model,
                        &args,
                        1,
                    ) {
                        Ok((median_value, _measured)) => {
                            let faster = median_value > baseline_median
                                && best
                                    .as_ref()
                                    .map(|(_, current, ..)| median_value > *current)
                                    .unwrap_or(true);
                            if faster {
                                best = Some((
                                    trial,
                                    median_value,
                                    args.clone(),
                                    dim["id"].as_str().unwrap_or("").to_string(),
                                ));
                            }
                            trials_log.push(json!({
                                "index": trial,
                                "status": "measured",
                                "median": median_value,
                                "args": args,
                                "dimension": dim["id"],
                                "value": value,
                                "faster_than_baseline": median_value > baseline_median,
                            }));
                        }
                        Err(error) => trials_log.push(json!({
                            "index": trial,
                            "status": "failed",
                            "reason": error,
                            "args": args,
                        })),
                    }
                }
                let created = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0);
                let job_id = format!(
                    "job-{:016x}",
                    (created ^ ((std::process::id() as u128) << 64)) & u128::from(u64::MAX)
                );
                let recommendation_available = best.is_some();
                let recommendation = match &best {
                    Some((index, median_value, args, dimension)) => json!({
                        "candidate_index": index,
                        "median": median_value,
                        "baseline_median": baseline_median,
                        "args": args,
                        "dimension": dimension,
                    }),
                    None => Value::Null,
                };
                let reason = if recommendation_available {
                    Value::Null
                } else {
                    json!("no measured candidate beat the baseline; the settings are already the fastest measured")
                };
                let job = json!({
                    "schema_version": 1,
                    "id": job_id,
                    "state": "completed",
                    "plan": {
                        "backend": backend_name,
                        "objective": "generation",
                        "engine": auto.engine.clone().unwrap_or_else(|| "(measurement hook)".to_string()),
                        "model": model,
                        "max_trials": trials,
                        "repeats": 1,
                        "dimensions": dimensions.iter().map(|dim| dim["id"].clone()).collect::<Vec<_>>(),
                        "mode": auto.mode,
                        "goal": auto.goal,
                        "note": "measured through the local --measure-command hook; no engine protocol harness",
                    },
                    "report": {
                        "metric": "tokens_per_s",
                        "higher_is_better": true,
                        "trials_run": trials_log.iter().filter(|item| item["status"] == "measured").count(),
                        "baseline": {"median": baseline_median, "measured": baseline.1},
                        "recommendation_available": recommendation_available,
                        "recommendation": recommendation,
                        "reason": reason,
                        "trials": trials_log,
                    },
                });
                let job_dir = root.join(&job_id);
                fs::create_dir_all(&job_dir).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", job_dir.display()))
                })?;
                let job_path = job_dir.join("job.json");
                let mut text = serde_json::to_string_pretty(&job)
                    .map_err(|error| CmdError::new(2, format!("could not encode job: {error}")))?;
                text.push('\n');
                atomic_write_text(&job_path, &text).map_err(|error| {
                    CmdError::data(format!("could not write {}: {error}", job_path.display()))
                })?;
                let mut saved_preset: Option<PathBuf> = None;
                if recommendation_available && !auto.no_save {
                    let preset_dir =
                        match platform.env_value(&crate::a5_common::legacy_env("PRESET_DIR")) {
                            Some(dir) => PathBuf::from(dir),
                            None => crate::a5_common::profile_dir(platform)
                                .parent()
                                .map(|parent| parent.join("presets"))
                                .unwrap_or_else(|| {
                                    crate::a5_common::profile_dir(platform).join("presets")
                                }),
                        };
                    fs::create_dir_all(&preset_dir).map_err(|error| {
                        CmdError::data(format!(
                            "could not create preset folder {}: {error}",
                            preset_dir.display()
                        ))
                    })?;
                    let preset_id = format!(
                        "{:032x}",
                        (created.wrapping_add(1) ^ ((std::process::id() as u128) << 96))
                            & u128::from(u64::MAX)
                    );
                    let args_string = best
                        .as_ref()
                        .map(|(_, _, args, _)| args.clone())
                        .unwrap_or_default();
                    let tokens: Vec<&str> = args_string.split_whitespace().collect();
                    let mut args_map = serde_json::Map::new();
                    let mut index = 0;
                    while index < tokens.len() {
                        let flag = tokens[index];
                        if flag.starts_with("--") {
                            if index + 1 < tokens.len() && !tokens[index + 1].starts_with("--") {
                                args_map.insert(
                                    flag.trim_start_matches("--").to_string(),
                                    json!(tokens[index + 1]),
                                );
                                index += 2;
                            } else {
                                args_map
                                    .insert(flag.trim_start_matches("--").to_string(), json!(true));
                                index += 1;
                            }
                        } else {
                            index += 1;
                        }
                    }
                    let preset_name = auto
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("{model} {}", auto.mode));
                    let choices = json!({"model": model, "backend": backend_name});
                    let preset = json!({
                        "schema": crate::a5_common::legacy_dot("preset/1"),
                        "id": preset_id,
                        "name": preset_name,
                        "created_epoch": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
                        "choices": choices,
                        "slot": sha256_hex(serde_json::to_string(&choices).unwrap_or_default().as_bytes()).chars().take(32).collect::<String>(),
                        "identity": {},
                        "settings": {"args": args_map, "env": {}, "per_request": {}},
                        "baseline": {"decode_tok_s": baseline_median},
                        "measured": {"decode_tok_s": best.as_ref().map(|(_, value, ..)| *value)},
                        "tuner": {"mode": auto.mode, "version": "local-hook", "outcome": "improved"},
                        "recheck": {"last_ok": null},
                    });
                    let preset_path = preset_dir.join(format!("{preset_id}.json"));
                    let mut preset_text =
                        serde_json::to_string_pretty(&preset).map_err(|error| {
                            CmdError::new(2, format!("could not encode preset: {error}"))
                        })?;
                    preset_text.push('\n');
                    atomic_write_text(&preset_path, &preset_text).map_err(|error| {
                        CmdError::data(format!(
                            "could not write {}: {error}",
                            preset_path.display()
                        ))
                    })?;
                    saved_preset = Some(preset_path);
                }
                match output {
                    OutputFormat::Human => Ok(format!(
                        "job       {}\nbaseline  {:.4} tok/s\nrecommend {}\npreset    {}",
                        job_id,
                        baseline_median,
                        if recommendation_available {
                            format!(
                                "candidate {} ({})",
                                recommendation["candidate_index"],
                                recommendation["args"].as_str().unwrap_or("")
                            )
                        } else {
                            "none (baseline already fastest measured)".to_string()
                        },
                        saved_preset
                            .as_ref()
                            .map(|path| path.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "(not saved)".to_string())
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_auto",
                        "job": job,
                        "job_path": job_path.to_string_lossy(),
                        "preset_path": saved_preset.as_ref().map(|path| path.to_string_lossy()),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Apply { job_id, config } => {
                if !valid_job_id(&job_id) {
                    return Err(CmdError::input(format!("invalid job id {job_id:?}")));
                }
                let job_path = root.join(&job_id).join("job.json");
                let (job, _) = read_json_file(&job_path, "tuning job")?;
                let report = job.get("report").cloned().unwrap_or(json!({}));
                if report
                    .get("recommendation_available")
                    .and_then(Value::as_bool)
                    != Some(true)
                {
                    return Err(CmdError::data("tuning job has no recommendation to apply"));
                }
                let args_string = report["recommendation"]["args"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let tokens: Vec<String> =
                    args_string.split_whitespace().map(str::to_string).collect();
                if tokens.is_empty() {
                    return Err(CmdError::data("tuning recommendation has no arguments"));
                }
                let config_path = config.ok_or_else(|| {
                    CmdError::input(
                        "tune apply needs --config FILE (the run configuration to change)",
                    )
                })?;
                let (mut config_value, raw) = read_json_file(&config_path, "run config")?;
                let mut existing: Vec<String> = config_value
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
                let mut index = 0;
                while index < tokens.len() {
                    let flag = &tokens[index];
                    if !flag.starts_with("--") {
                        index += 1;
                        continue;
                    }
                    let mut group = vec![flag.clone()];
                    if index + 1 < tokens.len() && !tokens[index + 1].starts_with("--") {
                        group.push(tokens[index + 1].clone());
                        index += 2;
                    } else {
                        index += 1;
                    }
                    let mut filtered = Vec::with_capacity(existing.len() + 1);
                    let mut pos = 0;
                    while pos < existing.len() {
                        if existing[pos] == *flag {
                            pos += 1;
                            if pos < existing.len() && !existing[pos].starts_with("--") {
                                pos += 1;
                            }
                            continue;
                        }
                        filtered.push(existing[pos].clone());
                        pos += 1;
                    }
                    existing = filtered;
                    existing.extend(group);
                }
                config_value["args"] = json!(existing);
                let application_id = format!(
                    "apply-{:016x}",
                    (SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|duration| duration.as_nanos())
                        .unwrap_or(0)
                        ^ ((std::process::id() as u128) << 64))
                        & u128::from(u64::MAX)
                );
                let app_dir = root.join("applications").join(&application_id);
                fs::create_dir_all(&app_dir).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", app_dir.display()))
                })?;
                let backup = json!({
                    "schema_version": 1,
                    "kind": "tune_apply_backup",
                    "application_id": application_id,
                    "job_id": job_id,
                    "config_path": config_path.to_string_lossy(),
                    "config": serde_json::from_slice::<Value>(&raw).unwrap_or(Value::Null),
                });
                let mut backup_text = serde_json::to_string_pretty(&backup).map_err(|error| {
                    CmdError::new(2, format!("could not encode backup: {error}"))
                })?;
                backup_text.push('\n');
                let backup_path = app_dir.join("backup.json");
                atomic_write_text(&backup_path, &backup_text).map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        backup_path.display()
                    ))
                })?;
                let mut config_text =
                    serde_json::to_string_pretty(&config_value).map_err(|error| {
                        CmdError::new(2, format!("could not encode config: {error}"))
                    })?;
                config_text.push('\n');
                atomic_write_text(&config_path, &config_text).map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        config_path.display()
                    ))
                })?;
                let applied_sha256 = sha256_hex(config_text.as_bytes());
                let record = json!({
                    "schema_version": 1,
                    "kind": "tune_application",
                    "application_id": application_id,
                    "job_id": job_id,
                    "config_path": config_path.to_string_lossy(),
                    "args_applied": args_string,
                    "backup_path": backup_path.to_string_lossy(),
                    "applied_sha256": applied_sha256,
                });
                let mut record_text = serde_json::to_string_pretty(&record).map_err(|error| {
                    CmdError::new(2, format!("could not encode record: {error}"))
                })?;
                record_text.push('\n');
                let record_path = app_dir.join("application.json");
                atomic_write_text(&record_path, &record_text).map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        record_path.display()
                    ))
                })?;
                match output {
                    OutputFormat::Human => Ok(format!(
                        "applied {} to {} (application {application_id})",
                        args_string,
                        config_path.display()
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_apply",
                        "application": record,
                        "application_path": record_path.to_string_lossy(),
                        "record_path": record_path.to_string_lossy(),
                        "config": config_value,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Rollback {
                application_id,
                force,
            } => {
                let valid = !application_id.is_empty()
                    && application_id.len() <= 128
                    && application_id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
                if !valid {
                    return Err(CmdError::input("invalid application id"));
                }
                let app_dir = root.join("applications").join(&application_id);
                let (record, _) =
                    read_json_file(&app_dir.join("application.json"), "application record")?;
                let (backup, _) =
                    read_json_file(&app_dir.join("backup.json"), "application backup")?;
                let config_path = PathBuf::from(
                    record["config_path"]
                        .as_str()
                        .ok_or_else(|| CmdError::data("application record has no config_path"))?,
                );
                let config = backup["config"].clone();
                if !config.is_object() {
                    return Err(CmdError::data("application backup has no config object"));
                }
                if let Some(expected) = record.get("applied_sha256").and_then(Value::as_str) {
                    let current = fs::read(&config_path).map_err(|error| {
                        CmdError::data(format!(
                            "could not read {} for rollback check: {error}",
                            config_path.display()
                        ))
                    })?;
                    if !sha256_hex(&current).eq_ignore_ascii_case(expected) && !force {
                        return Err(CmdError::new(
                            6,
                            format!(
                                "{} changed since tune apply {application_id}; refusing rollback (pass --force to restore the backed-up config)",
                                config_path.display()
                            ),
                        ));
                    }
                }
                let mut text = serde_json::to_string_pretty(&config).map_err(|error| {
                    CmdError::new(2, format!("could not encode config: {error}"))
                })?;
                text.push('\n');
                atomic_write_text(&config_path, &text).map_err(|error| {
                    CmdError::data(format!(
                        "could not restore {}: {error}",
                        config_path.display()
                    ))
                })?;
                match output {
                    OutputFormat::Human => Ok(format!(
                        "restored {} from application {application_id}",
                        config_path.display()
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "tune_rollback",
                        "application_id": application_id,
                        "config_path": config_path.to_string_lossy(),
                        "restored": true,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            TuneCommand::Plan(plan_args) => {
                let mut backend: Option<String> = plan_args.backend.map(|b| b.as_str().to_string());
                let mut model = plan_args.model.clone();
                let mut engine = plan_args.engine.clone();
                if let Some(config_path) = &plan_args.config {
                    let (value, _) = read_json_file(config_path, "run config")?;
                    if backend.is_none() {
                        backend = value
                            .get("backend")
                            .and_then(Value::as_str)
                            .filter(|b| BACKENDS.contains(b))
                            .map(str::to_string);
                    }
                    if model.is_none() {
                        model = value
                            .get("model_name")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                    }
                    if engine.is_none() {
                        engine = value.get("exe").and_then(Value::as_str).map(str::to_string);
                    }
                }
                let backend = backend.ok_or_else(|| {
                    CmdError::input("tune plan needs --backend or a --config with a backend")
                })?;
                let model = model.ok_or_else(|| {
                    CmdError::input("tune plan needs --model or a --config with a model_name")
                })?;
                if plan_args.trials == 0 {
                    return Err(CmdError::input("--trials must be at least 1"));
                }
                if plan_args.repeats == 0 {
                    return Err(CmdError::input("--repeats must be at least 1"));
                }
                if !plan_args.total_time.is_finite() || plan_args.total_time <= 0.0 {
                    return Err(CmdError::input(
                        "--time must be a positive number of seconds",
                    ));
                }
                let all = all_dimensions();
                let all_ids: Vec<String> = all
                    .iter()
                    .filter_map(|dim| dim.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect();
                let mut dimensions = Vec::new();
                let mut fixed = serde_json::Map::new();
                let mut excluded = Vec::new();
                for dim in &all {
                    let id = dim
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if plan_args.hold.contains(&id) {
                        fixed.insert(id.clone(), json!("held constant by the caller"));
                        excluded.push(json!({
                            "id": id,
                            "reason": "held constant by the caller",
                        }));
                        continue;
                    }
                    if let Some(reason) = dimension_excluded(dim, &backend) {
                        excluded.push(json!({"id": id, "reason": reason}));
                        continue;
                    }
                    dimensions.push(dim.clone());
                }
                for held in &plan_args.hold {
                    if !all_ids.contains(held) {
                        excluded.push(json!({
                            "id": held,
                            "reason": "held constant, or not a dimension of this backend",
                        }));
                    }
                }
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "tune_plan",
                    "plan": {
                        "id": format!("offline-{backend}-{}", sanitize(&model)),
                        "backend": &backend,
                        "engine": engine.unwrap_or_else(|| "(not specified)".to_string()),
                        "model": model,
                        "objective": plan_args.objective.as_str(),
                        "engine_flags_known": false,
                        "dimensions": dimensions,
                        "excluded": excluded,
                        "fixed": fixed,
                        "max_trials": plan_args.trials,
                        "total_time_s": plan_args.total_time,
                        "repeats": plan_args.repeats,
                        "hold": plan_args.hold,
                        "note": "dimensions are the static tuning table; the engine flag inventory is not read and no sweep can run in this port",
                    },
                });
                let mut human = format!(
                    "engine    {}\nflags     not read (engine interrogation is not ported; static dimension table used)\nbackend   {backend}   objective {}   repeats {}\nbounds    at most {} trials, {:.0}s total\nsearches:\n",
                    payload["plan"]["engine"].as_str().unwrap_or("?"),
                    plan_args.objective.as_str(),
                    plan_args.repeats,
                    plan_args.trials,
                    plan_args.total_time
                );
                let dimensions = payload["plan"]["dimensions"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                if dimensions.is_empty() {
                    human.push_str("  (none: this backend offers no searchable dimension)\n");
                }
                for dim in &dimensions {
                    let flags = dim["flags"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" ");
                    let values = dim["values"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    human.push_str(&format!(
                        "  {:<18} {}  values [{}]{}\n",
                        dim["id"].as_str().unwrap_or("?"),
                        flags,
                        values,
                        if dim["benchmark_only"].as_bool() == Some(true) {
                            "  (benchmark only: never exported)"
                        } else {
                            ""
                        }
                    ));
                }
                human.push_str("excluded:\n");
                for entry in payload["plan"]["excluded"].as_array().into_iter().flatten() {
                    human.push_str(&format!(
                        "  {:<18} {}\n",
                        entry["id"].as_str().unwrap_or("?"),
                        entry["reason"].as_str().unwrap_or("")
                    ));
                }
                human.push_str("\nApplying a result is a separate step; a sweep never writes the active profile.");
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                }
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

pub fn run(args: TuneArgs) -> ExitCode {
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

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_on(args: TuneArgs) -> (u8, String, String) {
        run_on_with(&platform(), args)
    }

    fn run_on_with(platform: &Platform, args: TuneArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn plan_args() -> TunePlanArgs {
        TunePlanArgs {
            engine: None,
            backend: Some(BackendArg::Cuda),
            model: Some("qwen/IQ3_S".into()),
            config: None,
            objective: ObjectiveArg::Generation,
            trials: 16,
            total_time: 1800.0,
            repeats: 3,
            hold: vec![],
        }
    }

    #[test]
    fn plan_is_explicit_about_missing_measurement() {
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Plan(plan_args()),
            state_dir: None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["plan"]["backend"], "cuda");
        assert_eq!(value["plan"]["engine_flags_known"], false);
        let dimensions = value["plan"]["dimensions"].as_array().unwrap();
        assert_eq!(dimensions.len(), 11);
        assert!(dimensions.iter().any(|dim| dim["id"] == "ple_io"));
        assert!(dimensions.iter().any(|dim| dim["id"] == "kv"));
        assert_eq!(value["plan"]["excluded"], json!([]));
        assert_eq!(value["plan"]["id"], "offline-cuda-qwen-iq3-s");
    }

    #[test]
    fn plan_excludes_metal_unsupported_dimensions_and_honours_hold() {
        let mut args = plan_args();
        args.backend = Some(BackendArg::Metal);
        args.hold = vec!["kv".to_string(), "not_a_dimension".to_string()];
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Plan(args),
            state_dir: None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let dimensions = value["plan"]["dimensions"].as_array().unwrap();
        assert!(!dimensions.iter().any(|dim| dim["id"] == "kv"));
        assert!(!dimensions.iter().any(|dim| dim["id"] == "expert_cache"));
        let excluded = value["plan"]["excluded"].as_array().unwrap();
        assert!(excluded.iter().any(|entry| entry["id"] == "expert_cache"
            && entry["reason"].as_str().unwrap().contains("Apple Silicon")));
        assert!(excluded.iter().any(|entry| entry["id"] == "kv"
            && entry["reason"].as_str().unwrap().contains("held constant")));
        assert!(excluded
            .iter()
            .any(|entry| entry["id"] == "not_a_dimension"));
    }

    #[test]
    fn plan_needs_backend_and_model() {
        let mut args = plan_args();
        args.backend = None;
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Plan(args),
            state_dir: None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
    }

    #[test]
    fn list_and_status_read_jobs() {
        let root = std::env::temp_dir().join(format!("bitinf-a6-tune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let job_dir = root.join("job1");
        fs::create_dir_all(&job_dir).unwrap();
        fs::write(
            job_dir.join("job.json"),
            serde_json::to_string(&json!({
                "id":"job1","state":"completed",
                "plan":{"backend":"cuda","objective":"generation","max_trials":16},
                "report":{"metric":"tokens_per_s","higher_is_better":true,"trials_run":3,
                          "recommendation_available":false,"reason":"no candidate measured"}
            }))
            .unwrap(),
        )
        .unwrap();
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::List,
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["jobs"][0]["id"], "job1");
        assert_eq!(value["jobs"][0]["backend"], "cuda");

        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Status {
                job_id: "job1".into(),
            },
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["job"]["report"]["trials_run"], 3);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn missing_job_is_data_error() {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-tune-missing-{}", std::process::id()));
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Status {
                job_id: "none".into(),
            },
            state_dir: Some(root),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no tuning job"));
    }

    #[test]
    fn run_uses_local_measurement_hook_and_report_reads_it() {
        let root = std::env::temp_dir().join(format!("bitinf-p0-tune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Run {
                engine: None,
                backend: BackendArg::Cuda,
                model: "demo".into(),
                objective: ObjectiveArg::Generation,
                trials: 2,
                repeats: 1,
                measure_command: None,
                endpoint: None,
                api_key: None,
                prompt: None,
                max_tokens: None,
            },
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2, "{out}");

        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Run {
                engine: None,
                backend: BackendArg::Cuda,
                model: "demo".into(),
                objective: ObjectiveArg::Generation,
                trials: 2,
                repeats: 1,
                measure_command: Some("echo 10".into()),
                endpoint: None,
                api_key: None,
                prompt: None,
                max_tokens: None,
            },
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "tune_run");
        assert_eq!(value["job"]["state"], "completed");
        assert_eq!(value["job"]["report"]["baseline"]["median"], 10.0);
        assert_eq!(value["job"]["report"]["trials_run"], 2);
        assert_eq!(value["job"]["report"]["recommendation_available"], false);
        assert!(value["job"]["report"]["reason"]
            .as_str()
            .unwrap()
            .contains("no candidate"));

        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Report,
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "tune_report");
        assert_eq!(value["job"]["report"]["metric"], "tokens_per_s");
        let _ = fs::remove_dir_all(root);
    }
    #[cfg(unix)]
    #[test]
    fn auto_apply_rollback_with_local_hook() {
        let root = std::env::temp_dir().join(format!("bitinf-p0-tune-auto-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/opt/engine", "tokenizer": "/opt/tok",
                "model_name": "demo", "backend": "cuda",
                "args": ["--kv", "int8"]
            }))
            .unwrap(),
        )
        .unwrap();
        let mut env = EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("PRESET_DIR"),
            root.join("presets").to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, &root, env);
        let measure = format!(
            r#"case "${}" in *--ple-io*) echo 20;; *) echo 10;; esac"#,
            crate::a5_common::legacy_env("TUNE_ARGS")
        );
        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Auto(TuneAutoArgs {
                    target: Some("demo".into()),
                    plan: false,
                    mode: "quick".into(),
                    goal: "speed".into(),
                    leave_ram: 0,
                    r#use: UseArg::Chat,
                    concurrency: 1,
                    allow_small_differences: false,
                    allow_not_repeatable: false,
                    name: Some("Hook preset".into()),
                    minutes: None,
                    no_save: false,
                    gpu_lock: None,
                    no_quiet_check: true,
                    serve_dir: None,
                    work_dir: None,
                    status_file: None,
                    boot_timeout: 900.0,
                    measure_command: Some(measure.into()),
                    engine: None,
                    backend: Some(BackendArg::Cuda),
                    model: Some("demo".into()),
                    endpoint: None,
                    api_key: None,
                    prompt: None,
                    max_tokens: None,
                    trials: None,
                }),
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "tune_auto");
        assert_eq!(value["job"]["report"]["recommendation_available"], true);
        let preset_path = value["preset_path"].as_str().unwrap().to_string();
        assert!(PathBuf::from(&preset_path).is_file());
        let job_id = value["job"]["id"].as_str().unwrap().to_string();

        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Apply {
                    job_id: job_id.clone(),
                    config: Some(config.clone()),
                },
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let application_id = value["application"]["application_id"]
            .as_str()
            .unwrap()
            .to_string();
        let applied: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        let args = applied["args"].as_array().unwrap();
        assert!(args.iter().any(|arg| arg == "--ple-io"), "{out}");
        assert!(args.iter().any(|arg| arg == "direct"), "{out}");

        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Rollback {
                    application_id,
                    force: false,
                },
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let restored: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        assert_eq!(restored["args"], json!(["--kv", "int8"]));

        // Applying again then editing the config makes rollback conflict until --force.
        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Apply {
                    job_id,
                    config: Some(config.clone()),
                },
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let second_app = value["application"]["application_id"]
            .as_str()
            .unwrap()
            .to_string();
        let mut edited: Value =
            serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        edited["note"] = json!("user edit");
        fs::write(&config, serde_json::to_string_pretty(&edited).unwrap()).unwrap();
        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Rollback {
                    application_id: second_app.clone(),
                    force: false,
                },
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 6, "{out}");
        let (code, out, _) = run_on_with(
            &platform,
            TuneArgs {
                command: TuneCommand::Rollback {
                    application_id: second_app,
                    force: true,
                },
                state_dir: Some(root.join("tune")),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let restored: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        assert_eq!(restored["args"], json!(["--kv", "int8"]));
        assert!(restored.get("note").is_none());
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn run_uses_local_engine_endpoint() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buffer = [0u8; 8192];
                let _ = stream.read(&mut buffer);
                let body = r#"{"model":"mock","choices":[{"message":{"content":"hi"}}],"usage":{"completion_tokens":4}}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(), body
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-tune-endpoint-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let (code, out, _) = run_on(TuneArgs {
            command: TuneCommand::Run {
                engine: None,
                backend: BackendArg::Cuda,
                model: "demo".into(),
                objective: ObjectiveArg::Generation,
                trials: 1,
                repeats: 1,
                measure_command: None,
                endpoint: Some(format!("http://{addr}")),
                api_key: Some("local".into()),
                prompt: Some("hello".into()),
                max_tokens: Some(8),
            },
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "tune_run");
        assert_eq!(value["job"]["state"], "completed");
        assert!(
            value["job"]["report"]["baseline"]["median"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert_eq!(value["job"]["report"]["trials_run"], 1);
        let _ = server.join();
        let _ = fs::remove_dir_all(root);
    }
}
