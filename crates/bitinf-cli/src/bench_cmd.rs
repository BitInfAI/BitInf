//! `bitinf bench`: offline report/compare/list of saved serving benchmark
//! evidence.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py` (`_bench`),
//! `legacy_cli/bench.py` (`load`, `report`, `compare`, `format_summary`).
//! The report shape is `legacy.serving.benchmark` schema 1 (`results.json`).
//! This port formats saved reports and compares two successful runs with the
//! same workload signature. `run` is a minimal local-http loopback probe
//! (one non-streaming chat-completions request against http://localhost,
//! written as a normal schema-1 report); it never starts an engine/server and
//! never contacts a non-loopback address. `cancel` remains unsupported.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::feed_fetch::sha256_hex;
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{
    finish_ok, read_json_file, CmdError, CmdResult, OutputFormat, SCHEMA_VERSION,
};

const METRIC_KEYS: &[&str] = &[
    "p95_ttft_s",
    "p95_latency_s",
    "output_tok_s",
    "admission_full",
    "queue_wait_timeout",
    "admission_rejected_delta",
    "queue_timeouts_delta",
    "client_disconnect_delta",
    "companion_successful",
    "launch_spread_s",
    "peak_waiting",
    "peak_queued",
];
const PRIMARY_KINDS: &[&str] = &[
    "mixed",
    "overload",
    "serial",
    "cancel_prefill",
    "cancel_active",
    "cancel_queued",
    "recovery",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum BenchFormat {
    Human,
    Json,
    Markdown,
}

#[derive(Debug, Args)]
#[command(about = "Format, compare, list or run a local loopback benchmark (standard-v1 subset)")]
#[command(
    after_help = "run --url contacts only a loopback http server. Suites local-smoke-v1, serving-smoke, parallel-mixed-v1, parallel-overload-v1 and standard-v1 (warmup 1/performance 9/sanity 12 + optional concurrency 12) run local HTTP subsets (not the full docs/BENCHMARK_PROTOCOL.md suite); cancel --path DIR writes DIR/cancel.request which a running run observes between requests. --streaming parses SSE for p95_ttft_s; --concurrency N runs mixed/overload/concurrency workers; --corpus DIR verifies a legacy-layout standard-v1 fixture (MANIFEST.sha256/build.json/requests/) and runs its labels/prompts."
)]
pub struct BenchArgs {
    #[command(subcommand)]
    command: BenchCommand,
    /// Output format
    #[arg(long, value_enum, default_value_t = BenchFormat::Human, global = true)]
    output: BenchFormat,
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    /// Summarize an existing benchmark report (results.json or its folder)
    Report {
        /// results.json or a run folder containing it
        path: PathBuf,
        /// Also write Markdown to this new file
        #[arg(long, value_name = "NEW_FILE")]
        out: Option<PathBuf>,
    },
    /// Compare two saved successful runs with workload checks
    Compare {
        /// Baseline results.json or run folder
        baseline: PathBuf,
        /// Candidate results.json or run folder
        candidate: PathBuf,
        /// Also write Markdown to this new file
        #[arg(long, value_name = "NEW_FILE")]
        out: Option<PathBuf>,
    },
    /// List saved reports under a results folder (dry-run listing)
    List {
        /// Folder whose immediate subfolders hold results.json
        #[arg(long, value_name = "DIR")]
        dir: PathBuf,
    },
    /// Local loopback benchmark suite (http://127.0.0.1 / localhost only)
    Run {
        /// Server root, e.g. http://127.0.0.1:8080 (remote URLs are not contacted)
        #[arg(long, value_name = "URL")]
        url: String,
        /// New output directory for results.json (must not exist)
        #[arg(long, value_name = "NEW_DIRECTORY")]
        out: PathBuf,
        /// Suite label: local-smoke-v1, serving-smoke, standard-v1 or parallel-mixed-v1
        #[arg(long, default_value = "local-smoke-v1")]
        suite: String,
        /// Operator label for this run
        #[arg(long)]
        condition: Option<String>,
        /// Model name sent in the request (the response's model overrides it in the report)
        #[arg(long, default_value = "local")]
        model: String,
        /// Prompt text for the one measured request
        #[arg(long, default_value = "Say hello.")]
        prompt: String,
        /// max_tokens for the request
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        /// Bearer token sent to the local server
        #[arg(long, default_value = "local")]
        api_key: String,
        /// Use SSE streaming and measure time to first token
        #[arg(long)]
        streaming: bool,
        /// Concurrent workers for mixed/overload/concurrency phases (1..64, default 1)
        #[arg(long, default_value_t = 1)]
        concurrency: u32,
        /// standard-v1: also run the optional 12-request concurrency stage (three rounds of four)
        #[arg(long)]
        optional_concurrency: bool,
        /// legacy-style standard-v1 fixture directory (MANIFEST.sha256, build.json, requests/)
        #[arg(long, value_name = "DIR")]
        corpus: Option<PathBuf>,
    },
    /// Request cancellation of a running local benchmark (writes DIR/cancel.request)
    Cancel {
        /// Benchmark run directory (or its results.json)
        #[arg(long, value_name = "DIR")]
        path: PathBuf,
        /// Profile label (accepted for legacy flag parity; the local run is not profile-owned)
        #[arg(long)]
        profile: Option<String>,
    },
}

fn report_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("results.json")
    } else {
        path.to_path_buf()
    }
}

fn load_report(path: &Path) -> CmdResult<(Value, PathBuf)> {
    let target = report_path(path);
    let (value, _) = read_json_file(&target, "benchmark report")?;
    if value.get("kind").and_then(Value::as_str) != Some(bench_report_kind()) {
        return Err(CmdError::data(format!(
            "{} is not a {} report",
            target.display(),
            bench_report_kind()
        )));
    }
    if value.get("schema_version").and_then(Value::as_i64) != Some(1) {
        return Err(CmdError::data(format!(
            "{} does not use report schema 1",
            target.display()
        )));
    }
    Ok((value, target))
}

fn phase_summary(phase: &Value) -> Value {
    let kind = phase.get("kind").cloned().unwrap_or(Value::Null);
    let requested = phase.get("requested").cloned().unwrap_or(Value::Null);
    let workers = phase.get("client_workers").cloned().unwrap_or(Value::Null);
    let summary = phase.get("summary").cloned().unwrap_or(json!({}));
    json!({
        "kind": kind,
        "requested": requested,
        "client_workers": workers,
        "duration_s": phase.get("duration_s").cloned().unwrap_or(Value::Null),
        "summary": summary,
    })
}

fn summary_object(value: &Value) -> CmdResult<Value> {
    let phases: Vec<Value> = value
        .get("phases")
        .and_then(Value::as_array)
        .ok_or_else(|| CmdError::data("benchmark report has no phases array"))?
        .iter()
        .map(phase_summary)
        .collect();
    let successful = value
        .get("successful")
        .and_then(Value::as_bool)
        .ok_or_else(|| CmdError::data("benchmark report has no successful flag"))?;
    let suite = value
        .get("suite")
        .and_then(Value::as_str)
        .ok_or_else(|| CmdError::data("benchmark report has no suite"))?;
    Ok(json!({
        "run_id": value.get("run_id").cloned().unwrap_or(Value::Null),
        "suite": suite,
        "condition": value.get("condition").cloned().unwrap_or(Value::Null),
        "successful": successful,
        "cancelled": value.get("cancelled").cloned().unwrap_or(json!(false)),
        "model_id": value.get("model_id").cloned().unwrap_or(Value::Null),
        "profile_running_match": value.get("profile_running_match").cloned().unwrap_or(json!("unverified")),
        "request_counts": value.get("request_counts").cloned().unwrap_or(json!({})),
        "corpus": value.get("corpus").cloned().unwrap_or(Value::Null),
        "phases": phases,
    }))
}

fn fmt_num(value: Option<&Value>) -> String {
    match value {
        Some(Value::Number(number)) => number
            .as_f64()
            .map(|n| format!("{n:.4}"))
            .unwrap_or_else(|| number.to_string()),
        Some(Value::String(text)) => text.clone(),
        _ => "--".to_string(),
    }
}

fn human_summary(value: &Value) -> String {
    let outcome = if value.get("cancelled").and_then(Value::as_bool) == Some(true) {
        "cancelled"
    } else if value.get("successful").and_then(Value::as_bool) == Some(true) {
        "passed"
    } else {
        "failed"
    };
    let mut lines = vec![format!(
        "{} - {}",
        value["suite"].as_str().unwrap_or("?"),
        outcome
    )];
    lines.push(format!(
        "run {}  model {}  condition {}",
        value["run_id"].as_str().unwrap_or("--"),
        value["model_id"].as_str().unwrap_or("--"),
        value["condition"].as_str().unwrap_or("--")
    ));
    lines.push(format!(
        "config match {}",
        value["profile_running_match"]
            .as_str()
            .unwrap_or("unverified")
    ));
    for phase in value["phases"].as_array().into_iter().flatten() {
        let summary = &phase["summary"];
        lines.push(format!(
            "  {} x{}  p95 ttft {}s  p95 latency {}s  output {} tok/s",
            phase["kind"].as_str().unwrap_or("?"),
            phase["requested"].as_u64().unwrap_or(0),
            fmt_num(summary.get("p95_ttft_s")),
            fmt_num(summary.get("p95_latency_s")),
            fmt_num(summary.get("output_tok_s")),
        ));
    }
    lines.join("\n")
}

fn markdown_summary(value: &Value) -> String {
    let mut out = vec![
        format!("# Benchmark {}", value["suite"].as_str().unwrap_or("?")),
        String::new(),
        format!(
            "- run: `{}`\n- model: `{}`\n- successful: `{}`\n- condition: {}",
            value["run_id"].as_str().unwrap_or("--"),
            value["model_id"].as_str().unwrap_or("--"),
            value["successful"].as_bool().unwrap_or(false),
            value["condition"].as_str().unwrap_or("--")
        ),
        String::new(),
        "| phase | requested | p95 TTFT (s) | p95 latency (s) | output tok/s |".to_string(),
        "|---|---|---|---|---|".to_string(),
    ];
    for phase in value["phases"].as_array().into_iter().flatten() {
        let summary = &phase["summary"];
        out.push(format!(
            "| {} | {} | {} | {} | {} |",
            phase["kind"].as_str().unwrap_or("?"),
            phase["requested"].as_u64().unwrap_or(0),
            fmt_num(summary.get("p95_ttft_s")),
            fmt_num(summary.get("p95_latency_s")),
            fmt_num(summary.get("output_tok_s")),
        ));
    }
    out.join("\n")
}

fn workload_signature(phase: &Value) -> CmdResult<Vec<(String, i64, String)>> {
    let rows = phase
        .get("requests")
        .and_then(Value::as_array)
        .ok_or_else(|| CmdError::data("benchmark comparison needs bounded request evidence"))?;
    if rows.len() > 64 {
        return Err(CmdError::data(
            "benchmark comparison needs bounded request evidence",
        ));
    }
    let mut signatures = Vec::with_capacity(rows.len());
    for row in rows {
        let prompt = row
            .get("prompt_sha256")
            .and_then(Value::as_str)
            .unwrap_or("");
        let label = row.get("label").and_then(Value::as_str).unwrap_or("");
        let max_tokens = row.get("max_tokens").and_then(Value::as_i64);
        let valid_hash = prompt.len() == 64
            && prompt
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        let valid_label = !label.is_empty()
            && label.len() <= 40
            && label.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
        let valid_tokens = max_tokens.is_some_and(|n| (1..=65536).contains(&n));
        if !(valid_hash && valid_label && valid_tokens) {
            return Err(CmdError::data(format!(
                "benchmark comparison needs valid request fingerprints (at {})",
                signatures.len()
            )));
        }
        signatures.push((
            prompt.to_string(),
            max_tokens.unwrap_or(0),
            label.to_string(),
        ));
    }
    signatures.sort();
    Ok(signatures)
}

type WorkloadSignature = Vec<(String, i64, String)>;
type PhaseSignature = (String, Value, Value, WorkloadSignature);

fn phase_signature(phase: &Value) -> CmdResult<PhaseSignature> {
    let kind = phase
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| CmdError::data("benchmark phase has no kind"))?
        .to_string();
    let requested = phase.get("requested").cloned().unwrap_or(Value::Null);
    let workers = phase.get("client_workers").cloned().unwrap_or(Value::Null);
    Ok((kind, requested, workers, workload_signature(phase)?))
}

fn metric_number(phase: &Value, key: &str) -> Option<f64> {
    let value = phase.get("summary")?.get(key)?;
    let number = value.as_f64()?;
    if !number.is_finite() || !(0.0..=1e9).contains(&number) {
        return None;
    }
    Some(number)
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

fn compare_reports(baseline: &Value, candidate: &Value) -> CmdResult<Value> {
    for (label, value) in [("baseline", baseline), ("candidate", candidate)] {
        if value.get("successful").and_then(Value::as_bool) != Some(true) {
            return Err(CmdError::data(format!(
                "benchmark comparison requires two successful runs ({label} is not successful)"
            )));
        }
    }
    let baseline_id = baseline.get("run_id").and_then(Value::as_str).unwrap_or("");
    let candidate_id = candidate
        .get("run_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !baseline_id.is_empty() && baseline_id == candidate_id {
        return Err(CmdError::input(
            "benchmark comparison needs two distinct runs",
        ));
    }
    let suite = baseline.get("suite").and_then(Value::as_str).unwrap_or("");
    let model = baseline
        .get("model_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    if suite != candidate.get("suite").and_then(Value::as_str).unwrap_or("")
        || model
            != candidate
                .get("model_id")
                .and_then(Value::as_str)
                .unwrap_or("")
        || model.is_empty()
    {
        return Err(CmdError::data("benchmark suite and model ID must match"));
    }
    let old_phases = baseline
        .get("phases")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let new_phases = candidate
        .get("phases")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if old_phases.is_empty() || old_phases.len() != new_phases.len() {
        return Err(CmdError::data("benchmark phase counts differ"));
    }
    for (old, new) in old_phases.iter().zip(new_phases.iter()) {
        if phase_signature(old)? != phase_signature(new)? {
            return Err(CmdError::data(
                "benchmark request workload or concurrency differs",
            ));
        }
    }
    let primary_kind = PRIMARY_KINDS
        .iter()
        .find(|kind| {
            old_phases
                .iter()
                .any(|phase| phase.get("kind").and_then(Value::as_str) == Some(**kind))
        })
        .copied()
        .unwrap_or_else(|| {
            old_phases[0]
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
        });
    let old_primary: Vec<&Value> = old_phases
        .iter()
        .filter(|phase| phase.get("kind").and_then(Value::as_str) == Some(primary_kind))
        .collect();
    let new_primary: Vec<&Value> = new_phases
        .iter()
        .filter(|phase| phase.get("kind").and_then(Value::as_str) == Some(primary_kind))
        .collect();
    let mut metrics = serde_json::Map::new();
    for key in METRIC_KEYS {
        let old = median(
            old_primary
                .iter()
                .filter_map(|p| metric_number(p, key))
                .collect(),
        );
        let new = median(
            new_primary
                .iter()
                .filter_map(|p| metric_number(p, key))
                .collect(),
        );
        let delta_percent = match (old, new) {
            (Some(a), Some(b)) if a != 0.0 => Some((b - a) / a * 100.0),
            _ => None,
        };
        metrics.insert(
            key.to_string(),
            json!({"baseline": old, "candidate": new, "delta_percent": delta_percent}),
        );
    }
    let mut warnings = vec![
        "driver, engine binary, model artifact and monitor attachment are not attested by these reports".to_string(),
    ];
    let old_profile = baseline
        .get("profile_identity")
        .and_then(Value::as_object)
        .and_then(|p| p.get("source_sha256"));
    let new_profile = candidate
        .get("profile_identity")
        .and_then(Value::as_object)
        .and_then(|p| p.get("source_sha256"));
    if old_profile.is_none() || new_profile.is_none() {
        warnings.push("source config identity missing from one or both reports".to_string());
    } else if old_profile != new_profile {
        return Err(CmdError::data("benchmark source config digests differ"));
    }
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "ok": true,
        "kind": "bench_compare",
        "suite": suite,
        "model_id": model,
        "primary_kind": primary_kind,
        "primary_phases": old_primary.len(),
        "baseline": {
            "run_id": baseline_id,
            "condition": baseline.get("condition").cloned().unwrap_or(Value::Null),
            "profile_running_match": baseline.get("profile_running_match").cloned().unwrap_or(json!("unverified")),
        },
        "candidate": {
            "run_id": candidate_id,
            "condition": candidate.get("condition").cloned().unwrap_or(Value::Null),
            "profile_running_match": candidate.get("profile_running_match").cloned().unwrap_or(json!("unverified")),
        },
        "median_primary_metrics": metrics,
        "warnings": warnings,
    }))
}

fn human_compare(value: &Value) -> String {
    let mut lines = vec![format!(
        "{} - provisional comparison ({} {} phases)",
        value["suite"].as_str().unwrap_or("?"),
        value["primary_phases"].as_u64().unwrap_or(0),
        value["primary_kind"].as_str().unwrap_or("?")
    )];
    lines.push(format!(
        "Baseline {}  Candidate {}",
        value["baseline"]["condition"]
            .as_str()
            .or_else(|| value["baseline"]["run_id"].as_str())
            .unwrap_or("--"),
        value["candidate"]["condition"]
            .as_str()
            .or_else(|| value["candidate"]["run_id"].as_str())
            .unwrap_or("--")
    ));
    for (label, key, unit) in [
        ("p95 TTFT", "p95_ttft_s", " s"),
        ("p95 latency", "p95_latency_s", " s"),
        ("output throughput", "output_tok_s", " tok/s"),
    ] {
        let metric = &value["median_primary_metrics"][key];
        match (metric["baseline"].as_f64(), metric["candidate"].as_f64()) {
            (Some(a), Some(b)) => {
                let change = metric["delta_percent"]
                    .as_f64()
                    .map(|d| format!(" ({d:+.2}%)"))
                    .unwrap_or_default();
                lines.push(format!("{label}: {a:.4}{unit} -> {b:.4}{unit}{change}"));
            }
            _ => lines.push(format!("{label}: unavailable")),
        }
    }
    for warning in value["warnings"].as_array().into_iter().flatten() {
        if let Some(text) = warning.as_str() {
            lines.push(format!("Note: {text}"));
        }
    }
    lines.join("\n")
}

fn markdown_compare(value: &Value) -> String {
    let mut lines = vec![
        format!(
            "# Benchmark comparison: {}",
            value["suite"].as_str().unwrap_or("?")
        ),
        String::new(),
        format!(
            "Baseline `{}` ({}) vs candidate `{}` ({}), primary kind `{}`.",
            value["baseline"]["run_id"].as_str().unwrap_or("--"),
            value["baseline"]["condition"].as_str().unwrap_or("--"),
            value["candidate"]["run_id"].as_str().unwrap_or("--"),
            value["candidate"]["condition"].as_str().unwrap_or("--"),
            value["primary_kind"].as_str().unwrap_or("?")
        ),
        String::new(),
        "| metric | baseline | candidate | change |".to_string(),
        "|---|---|---|---|".to_string(),
    ];
    for (key, metric) in value["median_primary_metrics"]
        .as_object()
        .into_iter()
        .flatten()
    {
        lines.push(format!(
            "| {key} | {} | {} | {} |",
            metric["baseline"]
                .as_f64()
                .map(|n| format!("{n:.4}"))
                .unwrap_or_else(|| "--".into()),
            metric["candidate"]
                .as_f64()
                .map(|n| format!("{n:.4}"))
                .unwrap_or_else(|| "--".into()),
            metric["delta_percent"]
                .as_f64()
                .map(|n| format!("{n:+.2}%"))
                .unwrap_or_else(|| "--".into()),
        ));
    }
    lines.join("\n")
}

fn write_new_file(path: &Path, text: &str) -> CmdResult<()> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(CmdError::input(format!(
            "refusing to overwrite existing file {}",
            path.display()
        )));
    }
    fs::write(path, format!("{text}\n"))
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))
}

fn parse_local_url(raw: &str) -> CmdResult<(String, u16, String)> {
    let Some(rest) = raw.strip_prefix("http://") else {
        return Err(CmdError::input(
            "bench run only contacts a loopback http:// URL (https and remote hosts are not supported)",
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/v1/chat/completions"),
    };
    if authority.is_empty() {
        return Err(CmdError::input("bench run --url needs a host and port"));
    }
    let (host, port) = authority.rsplit_once(':').ok_or_else(|| {
        CmdError::input("bench run --url needs host:port, e.g. http://127.0.0.1:8080")
    })?;
    if host != "127.0.0.1" && host != "localhost" && host != "[::1]" {
        return Err(CmdError::input(
            "bench run only contacts a loopback URL (127.0.0.1, localhost or [::1])",
        ));
    }
    let port: u16 = port
        .parse()
        .map_err(|_| CmdError::input("bench run --url has an invalid port"))?;
    if port == 0 {
        return Err(CmdError::input("bench run --url has an invalid port"));
    }
    let path = if path.is_empty() {
        "/v1/chat/completions"
    } else {
        path
    };
    Ok((authority.to_string(), port, path.to_string()))
}

pub(crate) fn local_benchmark(
    url: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    api_key: &str,
    streaming: bool,
) -> CmdResult<(Value, f64)> {
    if max_tokens == 0 || max_tokens > 65536 {
        return Err(CmdError::input("--max-tokens must be in 1..65536"));
    }
    let (authority, port, path) = parse_local_url(url)?;
    let host = if authority.starts_with('[') {
        authority
            .trim_start_matches('[')
            .split(']')
            .next()
            .unwrap_or("::1")
            .to_string()
    } else {
        authority
            .rsplit_once(':')
            .map(|(host, _)| host.to_string())
            .unwrap_or_else(|| authority.clone())
    };
    let address = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|error| CmdError::data(format!("could not resolve {authority}: {error}")))?
        .next()
        .ok_or_else(|| CmdError::data(format!("could not resolve {authority}")))?;
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": streaming,
    })
    .to_string();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {authority}\r\nAuthorization: Bearer {api_key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(10))
        .map_err(|error| CmdError::data(format!("could not connect to {authority}: {error}")))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .map_err(|error| CmdError::data(format!("could not set read timeout: {error}")))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|error| CmdError::data(format!("could not set write timeout: {error}")))?;
    let started = Instant::now();
    stream
        .write_all(request.as_bytes())
        .map_err(|error| CmdError::data(format!("could not send request: {error}")))?;
    stream
        .flush()
        .map_err(|error| CmdError::data(format!("could not flush request: {error}")))?;
    let normalised_url = format!("http://{authority}{path}");
    if streaming {
        use std::io::{BufRead, BufReader};
        let reader = BufReader::new(stream);
        let mut lines = reader.lines();
        let status_line = lines
            .next()
            .and_then(|line| line.ok())
            .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
        loop {
            match lines.next() {
                Some(Ok(line)) if line.is_empty() => break,
                Some(Ok(_)) => {}
                _ => {
                    return Err(CmdError::data(
                        "local server ended the stream headers early",
                    ))
                }
            }
        }
        if status != 200 {
            return Err(CmdError::data(format!(
                "local streaming benchmark request failed: HTTP {status}"
            )));
        }
        let mut ttft: Option<f64> = None;
        let mut usage_tokens: Option<u64> = None;
        let mut chunk_tokens = 0u64;
        let mut model_id = model.to_string();
        for line in lines {
            let Ok(line) = line else { break };
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                break;
            }
            if ttft.is_none() {
                ttft = Some(started.elapsed().as_secs_f64());
            }
            if let Ok(value) = serde_json::from_str::<Value>(data) {
                if let Some(name) = value.get("model").and_then(Value::as_str) {
                    if !name.is_empty() {
                        model_id = name.to_string();
                    }
                }
                if let Some(tokens) = value
                    .get("usage")
                    .and_then(|usage| usage.get("completion_tokens"))
                    .and_then(|value| value.as_u64().or_else(|| value.as_f64().map(|n| n as u64)))
                {
                    usage_tokens = Some(tokens);
                }
                if let Some(delta) = value
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|choices| choices.first())
                    .and_then(|choice| choice.get("delta"))
                    .and_then(|delta| delta.get("content"))
                    .and_then(Value::as_str)
                {
                    if !delta.is_empty() {
                        chunk_tokens += 1;
                    }
                }
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        let completion_tokens = usage_tokens.or_else(|| (chunk_tokens > 0).then_some(chunk_tokens));
        let output_tok_s = completion_tokens
            .filter(|tokens| *tokens > 0 && elapsed > 0.0)
            .map(|tokens| tokens as f64 / elapsed);
        return Ok((
            json!({
                "model_id": model_id,
                "server_root": normalised_url,
                "latency_s": elapsed,
                "ttft_s": ttft,
                "output_tok_s": output_tok_s,
                "completion_tokens": completion_tokens,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "streaming": true,
            }),
            elapsed,
        ));
    }
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|error| CmdError::data(format!("could not read response: {error}")))?;
    let elapsed = started.elapsed().as_secs_f64();
    let (head, response_body) = response.split_once("\r\n\r\n").ok_or_else(|| {
        CmdError::data("local server returned a malformed HTTP response (no header terminator)")
    })?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
    if status != 200 {
        let snippet: String = response_body.chars().take(200).collect();
        return Err(CmdError::data(format!(
            "local benchmark request failed: HTTP {status}: {snippet}"
        )));
    }
    let parsed: Value = serde_json::from_str(response_body)
        .map_err(|error| CmdError::data(format!("local server returned non-JSON body: {error}")))?;
    let completion_tokens = parsed
        .get("usage")
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(|value| value.as_u64().or_else(|| value.as_f64().map(|n| n as u64)));
    let model_id = parsed
        .get("model")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or(model)
        .to_string();
    let output_tok_s = completion_tokens
        .filter(|tokens| *tokens > 0 && elapsed > 0.0)
        .map(|tokens| tokens as f64 / elapsed);
    Ok((
        json!({
            "model_id": model_id,
            "server_root": normalised_url,
            "latency_s": elapsed,
            "ttft_s": Value::Null,
            "output_tok_s": output_tok_s,
            "completion_tokens": completion_tokens,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "streaming": false,
        }),
        elapsed,
    ))
}

type SuiteRequest = (String, u32, String);
type SuitePhase = (String, Vec<SuiteRequest>);

fn suite_phases(
    suite: &str,
    prompt: &str,
    max_tokens: u32,
    optional_concurrency: bool,
) -> CmdResult<Vec<SuitePhase>> {
    let short = |count: usize| -> Vec<SuiteRequest> {
        vec![(prompt.to_string(), max_tokens, "short".to_string()); count]
    };
    let long_prompt = "Explain how a serving system handles simultaneous short and long requests, including queue admission, prefill, decode slots and cancellation.";
    let mixed_request = |label: &str, max: u32| -> SuiteRequest {
        if label == "long" {
            (long_prompt.to_string(), max.min(128), "long".to_string())
        } else {
            (prompt.to_string(), max, "short".to_string())
        }
    };
    match suite {
        "local-smoke-v1" => Ok(vec![("serial".to_string(), short(1))]),
        "serving-smoke" | "parallel-mixed-v1" => Ok(vec![
            (
                "warmup".to_string(),
                vec![("Warm up.".to_string(), 8, "warmup".to_string())],
            ),
            ("serial".to_string(), short(3)),
            (
                "mixed".to_string(),
                vec![
                    mixed_request("short", max_tokens),
                    mixed_request("long", max_tokens),
                ],
            ),
        ]),
        "standard-v1" => {
            // Local subset of legacy's standard-v1 phases: warmup(1),
            // performance(9), sanity(12), optional concurrency(12).
            let performance: Vec<SuiteRequest> = (0..9)
                .map(|index| {
                    if index % 2 == 0 {
                        mixed_request("short", max_tokens)
                    } else {
                        mixed_request("long", max_tokens)
                    }
                })
                .collect();
            let sanity: Vec<SuiteRequest> = (0..12)
                .map(|index| {
                    if index % 3 == 1 {
                        mixed_request("long", max_tokens.min(64))
                    } else {
                        mixed_request("short", max_tokens.min(32))
                    }
                })
                .collect();
            let mut phases = vec![
                (
                    "warmup".to_string(),
                    vec![("Warm up.".to_string(), 8, "warmup".to_string())],
                ),
                ("performance".to_string(), performance),
                ("sanity".to_string(), sanity),
            ];
            if optional_concurrency {
                phases.push(("concurrency".to_string(), short(12)));
            }
            Ok(phases)
        }
        "parallel-overload-v1" => Ok(vec![
            (
                "warmup".to_string(),
                vec![("Warm up.".to_string(), 8, "warmup".to_string())],
            ),
            (
                "overload".to_string(),
                vec![
                    mixed_request("short", max_tokens),
                    mixed_request("long", max_tokens),
                    mixed_request("short", max_tokens),
                    mixed_request("long", max_tokens),
                ],
            ),
            (
                "recovery".to_string(),
                vec![
                    mixed_request("short", max_tokens),
                    mixed_request("short", max_tokens),
                ],
            ),
        ]),
        other => Err(CmdError::input(format!(
            "unknown suite {other:?}; expected local-smoke-v1, serving-smoke, standard-v1, parallel-mixed-v1 or parallel-overload-v1"
        ))),
    }
}

fn bench_report_kind() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| crate::a5_common::legacy_dot("serving.benchmark"))
        .as_str()
}

fn standard_protocol_id() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| crate::a5_common::legacy_dash("qwen38-thinking-v1-draft.1"))
        .as_str()
}

fn sanitize_label(raw: &str) -> String {
    let label: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let label = label.trim_matches('_').to_string();
    let label: String = label.chars().take(40).collect();
    if label.is_empty() {
        "request".to_string()
    } else {
        label
    }
}

fn prompt_from_messages(value: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(messages) = value.get("messages").and_then(Value::as_array) {
        for message in messages {
            let content = match message.get("content") {
                Some(Value::String(text)) => text.clone(),
                Some(Value::Array(items)) => items
                    .iter()
                    .filter_map(|item| item.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            parts.push(content);
        }
    }
    parts.join("\n")
}

fn corpus_phases(
    directory: &Path,
    optional_concurrency: bool,
) -> CmdResult<(Vec<SuitePhase>, Value, Vec<Value>)> {
    let manifest_path = directory.join("MANIFEST.sha256");
    let manifest = fs::read(&manifest_path).map_err(|error| {
        CmdError::data(format!(
            "standard-v1 corpus manifest {} could not be read: {error}",
            manifest_path.display()
        ))
    })?;
    let mut entries: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let text = std::str::from_utf8(&manifest)
        .map_err(|_| CmdError::data("corpus manifest is not UTF-8"))?;
    for line in text.lines() {
        let (digest, name) = line.split_once("  ").ok_or_else(|| {
            CmdError::data("corpus manifest line is malformed (expected SHA256  NAME)")
        })?;
        let valid = digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if !valid
            || name.is_empty()
            || name.starts_with('/')
            || name.starts_with('\\')
            || name.split('/').any(|part| part == "..")
        {
            return Err(CmdError::data("corpus manifest line is malformed"));
        }
        if entries
            .insert(name.to_string(), digest.to_string())
            .is_some()
        {
            return Err(CmdError::data(format!(
                "corpus manifest lists {name} twice"
            )));
        }
    }
    for (name, digest) in &entries {
        let path = directory.join(name);
        let bytes = fs::read(&path)
            .map_err(|_| CmdError::data(format!("corpus fixture file missing: {name}")))?;
        if !sha256_hex(&bytes).eq_ignore_ascii_case(digest) {
            return Err(CmdError::data(format!(
                "corpus fixture file changed: {name} (must match MANIFEST.sha256 byte for byte)"
            )));
        }
    }
    // Reject request files that the manifest does not list.
    if let Ok(entries_iter) = fs::read_dir(directory.join("requests")) {
        for entry in entries_iter.flatten() {
            if entry.path().extension().and_then(|ext| ext.to_str()) == Some("json") {
                let rel = format!("requests/{}", entry.file_name().to_string_lossy());
                if !entries.contains_key(&rel) {
                    return Err(CmdError::data(format!(
                        "corpus fixture file not in the manifest: {rel}"
                    )));
                }
            }
        }
    }
    let build: Value =
        serde_json::from_slice(&fs::read(directory.join("build.json")).map_err(|error| {
            CmdError::data(format!("corpus build.json could not be read: {error}"))
        })?)
        .map_err(|error| CmdError::data(format!("corpus build.json is invalid: {error}")))?;
    if build.get("protocol_id").and_then(Value::as_str) != Some(standard_protocol_id()) {
        return Err(CmdError::data(format!(
            "corpus build.json protocol_id must be {}",
            standard_protocol_id()
        )));
    }
    let rows = build
        .get("requests")
        .and_then(Value::as_array)
        .ok_or_else(|| CmdError::data("corpus build.json has no requests list"))?;
    let mut phases_map: std::collections::BTreeMap<String, Vec<SuiteRequest>> =
        std::collections::BTreeMap::new();
    let mut labels = Vec::new();
    let mut specs_out = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();
    for row in rows {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| CmdError::data("corpus build request entry has no id"))?;
        if !seen_ids.insert(id.to_string()) {
            return Err(CmdError::data(format!("corpus lists request {id} twice")));
        }
        let spec: Value = serde_json::from_slice(
            &fs::read(directory.join("requests").join(format!("{id}.json"))).map_err(|_| {
                CmdError::data(format!("corpus fixture file missing: requests/{id}.json"))
            })?,
        )
        .map_err(|error| CmdError::data(format!("corpus request {id} is invalid: {error}")))?;
        specs_out.push(spec.clone());
        let phase = spec
            .get("phase")
            .and_then(Value::as_str)
            .ok_or_else(|| CmdError::data(format!("corpus request {id} has no phase")))?;
        if !matches!(phase, "warmup" | "performance" | "sanity" | "concurrency") {
            return Err(CmdError::data(format!(
                "corpus request {id} has unknown phase {phase}"
            )));
        }
        let max_tokens = spec
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| (1..=65536).contains(value))
            .ok_or_else(|| {
                CmdError::data(format!("corpus request {id} has invalid max_output_tokens"))
            })?;
        let case_id = spec.get("case_id").and_then(Value::as_str).unwrap_or(id);
        let repetition = spec.get("repetition").and_then(Value::as_u64).unwrap_or(1);
        let label = sanitize_label(&format!("{case_id}_{repetition}"));
        labels.push(json!({
            "id": id,
            "phase": phase,
            "label": label,
            "max_tokens": max_tokens,
            "prompt_sha256": sha256_hex(prompt_from_messages(&spec).as_bytes()),
        }));
        phases_map.entry(phase.to_string()).or_default().push((
            prompt_from_messages(&spec),
            max_tokens,
            label,
        ));
    }
    let expected_counts = [
        ("warmup", 1usize),
        ("performance", 9),
        ("sanity", 12),
        ("concurrency", 12),
    ];
    for (phase, count) in expected_counts {
        let actual = phases_map.get(phase).map(Vec::len).unwrap_or(0);
        if actual != count {
            return Err(CmdError::data(format!(
                "corpus phase {phase} has {actual} requests, expected {count}"
            )));
        }
    }
    let mut phases = vec![
        (
            "warmup".to_string(),
            phases_map.remove("warmup").unwrap_or_default(),
        ),
        (
            "performance".to_string(),
            phases_map.remove("performance").unwrap_or_default(),
        ),
        (
            "sanity".to_string(),
            phases_map.remove("sanity").unwrap_or_default(),
        ),
    ];
    if optional_concurrency {
        phases.push((
            "concurrency".to_string(),
            phases_map.remove("concurrency").unwrap_or_default(),
        ));
    }
    let meta = json!({
        "loaded": true,
        "directory": directory.to_string_lossy(),
        "manifest_sha256": sha256_hex(&manifest),
        "protocol_id": standard_protocol_id(),
        "bundle": build.get("bundle").cloned().unwrap_or(Value::Null),
        "request_count": seen_ids.len(),
        "planned_counts": {"warmup": 1, "performance": 9, "sanity": 12, "concurrency": if optional_concurrency { 12 } else { 0 }},
        "requests": labels,
    });
    Ok((phases, meta, specs_out))
}

struct ChatOutcome {
    latency_s: f64,
    ttft_s: Option<f64>,
    completion_tokens: Option<u64>,
    content: String,
    tool_calls: Vec<Value>,
    model_id: String,
    server_root: String,
}

fn local_chat_request(
    url: &str,
    body: &Value,
    streaming: bool,
    api_key: &str,
) -> CmdResult<ChatOutcome> {
    let (authority, port, path) = parse_local_url(url)?;
    let host = if authority.starts_with('[') {
        authority
            .trim_start_matches('[')
            .split(']')
            .next()
            .unwrap_or("::1")
            .to_string()
    } else {
        authority
            .rsplit_once(':')
            .map(|(host, _)| host.to_string())
            .unwrap_or_else(|| authority.clone())
    };
    let address = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|error| CmdError::data(format!("could not resolve {authority}: {error}")))?
        .next()
        .ok_or_else(|| CmdError::data(format!("could not resolve {authority}")))?;
    let payload = body.to_string();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {authority}\r\nAuthorization: Bearer {api_key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(10))
        .map_err(|error| CmdError::data(format!("could not connect to {authority}: {error}")))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .map_err(|error| CmdError::data(format!("could not set read timeout: {error}")))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|error| CmdError::data(format!("could not set write timeout: {error}")))?;
    let started = Instant::now();
    stream
        .write_all(request.as_bytes())
        .map_err(|error| CmdError::data(format!("could not send request: {error}")))?;
    stream
        .flush()
        .map_err(|error| CmdError::data(format!("could not flush request: {error}")))?;
    let normalised_url = format!("http://{authority}{path}");
    if streaming {
        use std::io::{BufRead, BufReader};
        let reader = BufReader::new(stream);
        let mut lines = reader.lines();
        let status_line = lines
            .next()
            .and_then(|line| line.ok())
            .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
        loop {
            match lines.next() {
                Some(Ok(line)) if line.is_empty() => break,
                Some(Ok(_)) => {}
                _ => {
                    return Err(CmdError::data(
                        "local server ended the stream headers early",
                    ))
                }
            }
        }
        if status != 200 {
            return Err(CmdError::data(format!(
                "local corpus request failed: HTTP {status}"
            )));
        }
        let mut ttft = None;
        let mut usage_tokens = None;
        let mut chunk_tokens = 0u64;
        let mut content = String::new();
        let mut calls: std::collections::BTreeMap<u64, Value> = std::collections::BTreeMap::new();
        let mut model_id = crate::a5_common::legacy_name().to_string();
        for line in lines {
            let Ok(line) = line else { break };
            let lined = line.trim();
            let Some(data) = lined.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                break;
            }
            if ttft.is_none() {
                ttft = Some(started.elapsed().as_secs_f64());
            }
            if let Ok(value) = serde_json::from_str::<Value>(data) {
                if let Some(name) = value.get("model").and_then(Value::as_str) {
                    if !name.is_empty() {
                        model_id = name.to_string();
                    }
                }
                if let Some(tokens) = value
                    .get("usage")
                    .and_then(|usage| usage.get("completion_tokens"))
                    .and_then(|value| value.as_u64().or_else(|| value.as_f64().map(|n| n as u64)))
                {
                    usage_tokens = Some(tokens);
                }
                if let Some(choice) = value
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|choices| choices.first())
                {
                    if let Some(delta) = choice.get("delta") {
                        if let Some(text) = delta.get("content").and_then(Value::as_str) {
                            if !text.is_empty() {
                                content.push_str(text);
                                chunk_tokens += 1;
                            }
                        }
                        if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array)
                        {
                            for (position, call) in tool_calls.iter().enumerate() {
                                let index = call
                                    .get("index")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(position as u64);
                                let entry = calls.entry(index).or_insert_with(|| {
                                    json!({
                                        "name": "", "arguments": ""
                                    })
                                });
                                if let Some(function) = call.get("function") {
                                    if let Some(name) = function.get("name").and_then(Value::as_str)
                                    {
                                        entry["name"] = json!(name);
                                    }
                                    if let Some(args) =
                                        function.get("arguments").and_then(Value::as_str)
                                    {
                                        let existing =
                                            entry["arguments"].as_str().unwrap_or("").to_string();
                                        entry["arguments"] = json!(format!("{existing}{args}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        let completion_tokens = usage_tokens.or_else(|| (chunk_tokens > 0).then_some(chunk_tokens));
        return Ok(ChatOutcome {
            latency_s: elapsed,
            ttft_s: ttft,
            completion_tokens,
            content,
            tool_calls: calls.into_values().collect(),
            model_id,
            server_root: normalised_url,
        });
    }
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|error| CmdError::data(format!("could not read response: {error}")))?;
    let elapsed = started.elapsed().as_secs_f64();
    let (head, response_body) = response.split_once("\r\n\r\n").ok_or_else(|| {
        CmdError::data("local server returned a malformed HTTP response (no header terminator)")
    })?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| CmdError::data("local server returned no HTTP status"))?;
    if status != 200 {
        let snippet: String = response_body.chars().take(200).collect();
        return Err(CmdError::data(format!(
            "local corpus request failed: HTTP {status}: {snippet}"
        )));
    }
    let parsed: Value = serde_json::from_str(response_body)
        .map_err(|error| CmdError::data(format!("local server returned non-JSON body: {error}")))?;
    let completion_tokens = parsed
        .get("usage")
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(|value| value.as_u64().or_else(|| value.as_f64().map(|n| n as u64)));
    let message = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"));
    let content = message
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let tool_calls = message
        .and_then(|message| message.get("tool_calls"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(ChatOutcome {
        latency_s: elapsed,
        ttft_s: None,
        completion_tokens,
        content,
        tool_calls,
        model_id: parsed
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(crate::a5_common::legacy_name())
            .to_string(),
        server_root: normalised_url,
    })
}

fn evaluate_expected(expected: Option<&Value>, content: &str, tool_calls: &[Value]) -> Value {
    let Some(expected) = expected else {
        return Value::Null;
    };
    let kind = expected.get("kind").and_then(Value::as_str).unwrap_or("");
    let value = expected.get("value").cloned().unwrap_or(Value::Null);
    let passed = match kind {
        "json" => serde_json::from_str::<Value>(content.trim())
            .map(|actual| actual == value)
            .unwrap_or(false),
        "text" => value
            .as_str()
            .is_some_and(|wanted| content.contains(wanted)),
        "tool_call" => {
            let wanted_name = expected.get("name").and_then(Value::as_str).unwrap_or("");
            let wanted_args = expected.get("arguments").cloned().unwrap_or(Value::Null);
            tool_calls.iter().any(|call| {
                let function = call.get("function").unwrap_or(call);
                let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                let args = function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .and_then(|text| serde_json::from_str::<Value>(text).ok())
                    .unwrap_or_else(|| function.get("arguments").cloned().unwrap_or(Value::Null));
                name == wanted_name && args == wanted_args
            })
        }
        _ => false,
    };
    json!({
        "kind": kind,
        "expected": value,
        "passed": passed,
        "reason": if passed { "matched expected answer" } else { "answer did not match expected value" },
    })
}

#[allow(clippy::too_many_arguments)]
fn run_corpus_specs(
    url: &str,
    specs: &[Value],
    corpus_meta: &Value,
    optional_concurrency: bool,
    streaming: bool,
    api_key: &str,
    model: &str,
    suite: &str,
    condition: &str,
    concurrency: u32,
    cancel_file: &Path,
) -> CmdResult<Value> {
    let ordered = ["warmup", "performance", "sanity", "concurrency"];
    let mut phase_values = Vec::new();
    let mut concurrency_rounds = Vec::new();
    let mut cancelled = false;
    let mut successful = true;
    let mut model_id: Option<String> = None;
    let mut server_root: Option<String> = None;
    let mut max_round_wall = 0.0f64;
    let request_body = |spec: &Value| -> Value {
        let max_tokens = spec.get("max_output_tokens").cloned().unwrap_or(json!(16));
        let mut body = json!({
            "model": model,
            "messages": spec.get("messages").cloned().unwrap_or_else(|| json!([])),
            "stream": streaming,
            "stream_options": {"include_usage": true},
            "max_tokens": max_tokens,
            "seed": spec.get("seed").cloned().unwrap_or(json!(0)),
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "reasoning_effort": "xhigh",
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": true},
        });
        if let Some(tools) = spec.get("tools").filter(|value| !value.is_null()) {
            body["tools"] = tools.clone();
            body["tool_choice"] = spec
                .get("tool_choice")
                .filter(|value| !value.is_null())
                .cloned()
                .unwrap_or_else(|| json!("auto"));
        }
        body
    };
    let make_row = |spec: &Value, outcome: Result<&ChatOutcome, String>| -> Value {
        let id = spec.get("id").cloned().unwrap_or(Value::Null);
        let prompt_hash = sha256_hex(
            serde_json::to_string(spec.get("messages").unwrap_or(&Value::Null))
                .unwrap_or_default()
                .as_bytes(),
        );
        let evaluation = match outcome {
            Ok(value) => evaluate_expected(
                spec.get("expected").filter(|expected| !expected.is_null()),
                &value.content,
                &value.tool_calls,
            ),
            Err(_) => Value::Null,
        };
        let base = json!({
            "id": id,
            "phase": spec.get("phase").cloned().unwrap_or(Value::Null),
            "case_id": spec.get("case_id").cloned().unwrap_or(Value::Null),
            "repetition": spec.get("repetition").cloned().unwrap_or(json!(1)),
            "round": spec.get("round").cloned().unwrap_or(Value::Null),
            "seed": spec.get("seed").cloned().unwrap_or(json!(0)),
            "max_tokens": spec.get("max_output_tokens").cloned().unwrap_or(json!(0)),
            "concurrency": spec.get("concurrency").cloned().unwrap_or(json!(1)),
            "category": spec.get("category").cloned().unwrap_or(Value::Null),
            "prompt_sha256": prompt_hash,
            "expected": spec.get("expected").cloned().unwrap_or(Value::Null),
            "evaluation": evaluation,
        });
        match outcome {
            Ok(value) => json!({
                "id": base["id"], "phase": base["phase"], "case_id": base["case_id"],
                "repetition": base["repetition"], "round": base["round"], "seed": base["seed"],
                "max_tokens": base["max_tokens"], "concurrency": base["concurrency"],
                "category": base["category"], "prompt_sha256": base["prompt_sha256"],
                "expected": base["expected"], "evaluation": base["evaluation"],
                "latency_s": value.latency_s, "ttft_s": value.ttft_s,
                "completion_tokens": value.completion_tokens,
                "finish_reason": if value.content.is_empty() && value.tool_calls.is_empty() { "empty" } else { "stop" },
                "content_preview": value.content.chars().take(160).collect::<String>(),
                "tool_calls": value.tool_calls,
                "error": Value::Null,
            }),
            Err(error) => json!({
                "id": base["id"], "phase": base["phase"], "case_id": base["case_id"],
                "repetition": base["repetition"], "round": base["round"], "seed": base["seed"],
                "max_tokens": base["max_tokens"], "concurrency": base["concurrency"],
                "category": base["category"], "prompt_sha256": base["prompt_sha256"],
                "expected": base["expected"], "evaluation": base["evaluation"],
                "latency_s": Value::Null, "ttft_s": Value::Null,
                "completion_tokens": Value::Null, "finish_reason": Value::Null,
                "content_preview": "", "tool_calls": [], "error": error,
            }),
        }
    };
    for phase_name in ordered {
        if phase_name == "concurrency" && !optional_concurrency {
            continue;
        }
        let phase_specs: Vec<&Value> = specs
            .iter()
            .filter(|spec| spec.get("phase").and_then(Value::as_str) == Some(phase_name))
            .collect();
        if phase_specs.is_empty() {
            continue;
        }
        let mut rows_by_index: Vec<Option<Value>> = vec![None; phase_specs.len()];
        let mut latencies = Vec::new();
        let mut ttfts = Vec::new();
        let mut phase_tokens = 0u64;
        let mut phase_duration = 0.0f64;
        if phase_name == "concurrency" {
            let mut rounds: std::collections::BTreeMap<u64, Vec<usize>> =
                std::collections::BTreeMap::new();
            for (index, spec) in phase_specs.iter().enumerate() {
                let round = spec.get("round").and_then(Value::as_u64).unwrap_or(1);
                rounds.entry(round).or_default().push(index);
            }
            for (round, indices) in rounds {
                if cancel_file.exists() {
                    cancelled = true;
                    break;
                }
                let round_started = Instant::now();
                let results: Vec<(usize, CmdResult<ChatOutcome>)> = std::thread::scope(|scope| {
                    let handles: Vec<_> = indices
                        .iter()
                        .map(|index| {
                            let spec = phase_specs[*index];
                            let body = request_body(spec);
                            scope.spawn(move || {
                                (*index, local_chat_request(url, &body, streaming, api_key))
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle.join().unwrap_or_else(|_| {
                                (0, Err(CmdError::data("corpus worker panicked")))
                            })
                        })
                        .collect()
                });
                let mut request_ids = Vec::new();
                for (index, result) in results {
                    let spec = phase_specs[index];
                    request_ids.push(spec.get("id").cloned().unwrap_or(Value::Null));
                    match result {
                        Ok(outcome) => {
                            phase_duration += outcome.latency_s;
                            if let Some(tokens) = outcome.completion_tokens {
                                phase_tokens += tokens;
                            }
                            if let Some(ttft) = outcome.ttft_s {
                                ttfts.push(ttft);
                            }
                            latencies.push(outcome.latency_s);
                            if model_id.is_none() {
                                model_id = Some(outcome.model_id.clone());
                            }
                            if server_root.is_none() {
                                server_root = Some(outcome.server_root.clone());
                            }
                            let row = make_row(spec, Ok(&outcome));
                            if phase_name == "sanity"
                                && row["evaluation"]["passed"].as_bool() == Some(false)
                            {
                                successful = false;
                            }
                            rows_by_index[index] = Some(row);
                        }
                        Err(error) => {
                            successful = false;
                            rows_by_index[index] = Some(make_row(spec, Err(error.message)));
                        }
                    }
                }
                let wall = round_started.elapsed().as_secs_f64();
                max_round_wall = max_round_wall.max(wall);
                concurrency_rounds.push(json!({
                    "round": round,
                    "request_ids": request_ids,
                    "wall_s": wall,
                }));
            }
        } else {
            for (index, spec) in phase_specs.iter().enumerate() {
                if cancel_file.exists() {
                    cancelled = true;
                    break;
                }
                let body = request_body(spec);
                match local_chat_request(url, &body, streaming, api_key) {
                    Ok(outcome) => {
                        phase_duration += outcome.latency_s;
                        if let Some(tokens) = outcome.completion_tokens {
                            phase_tokens += tokens;
                        }
                        if let Some(ttft) = outcome.ttft_s {
                            ttfts.push(ttft);
                        }
                        latencies.push(outcome.latency_s);
                        if model_id.is_none() {
                            model_id = Some(outcome.model_id.clone());
                        }
                        if server_root.is_none() {
                            server_root = Some(outcome.server_root.clone());
                        }
                        let row = make_row(spec, Ok(&outcome));
                        if phase_name == "sanity"
                            && row["evaluation"]["passed"].as_bool() == Some(false)
                        {
                            successful = false;
                        }
                        rows_by_index[index] = Some(row);
                    }
                    Err(error) => {
                        successful = false;
                        rows_by_index[index] = Some(make_row(spec, Err(error.message)));
                    }
                }
            }
        }
        let rows: Vec<Value> = rows_by_index.into_iter().flatten().collect();
        let p95 = percentile_95(&latencies);
        let p95_ttft = percentile_95(&ttfts);
        let rate = if phase_tokens > 0 && phase_duration > 0.0 {
            Some(phase_tokens as f64 / phase_duration)
        } else {
            None
        };
        phase_values.push(json!({
            "kind": phase_name,
            "requested": rows.len(),
            "client_workers": if phase_name == "concurrency" { 4 } else { 1 },
            "duration_s": if phase_name == "concurrency" { max_round_wall } else { phase_duration },
            "requests": rows,
            "summary": {
                "p95_ttft_s": p95_ttft,
                "p95_latency_s": p95,
                "output_tok_s": rate,
            },
        }));
    }
    let run_id = format!(
        "{:032x}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
            & u128::from(u64::MAX)
    );
    let _ = concurrency;
    let request_counts: serde_json::Map<String, Value> = phase_values
        .iter()
        .map(|phase| {
            (
                phase["kind"].as_str().unwrap_or("?").to_string(),
                json!({"executed": phase["requested"], "planned": phase["requested"]}),
            )
        })
        .collect();
    Ok(json!({
        "schema_version": 1,
        "kind": bench_report_kind(),
        "run_id": run_id,
        "suite": suite,
        "started_at": SystemTime::now().duration_since(UNIX_EPOCH).map(|duration| duration.as_secs()).unwrap_or(0),
        "condition": condition,
        "successful": successful && !cancelled,
        "cancelled": cancelled,
        "model_id": model_id.unwrap_or_else(|| model.to_string()),
        "server_root": server_root,
        "profile_identity": null,
        "profile_running_match": "unverified",
        "instance_id": "local-http",
        "environment": {"server_root": server_root},
        "corpus": corpus_meta,
        "concurrency_rounds": concurrency_rounds,
        "request_counts": request_counts,
        "phases": phase_values,
        "limitations": [
            "local loopback HTTP corpus subset; concurrency rounds use a worker pool; engine telemetry is not attested",
            "condition is operator-supplied; no hardware attestation",
        ],
    }))
}

fn percentile_95(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let index = (((sorted.len() as f64) * 0.95).ceil() as usize).saturating_sub(1);
    Some(sorted[index.min(sorted.len() - 1)])
}

fn write_report_in_dir(out: &Path, report: &Value) -> CmdResult<PathBuf> {
    let path = out.join("results.json");
    let mut text = serde_json::to_string_pretty(report)
        .map_err(|error| CmdError::new(2, format!("could not encode report JSON: {error}")))?;
    text.push('\n');
    fs::write(&path, text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))?;
    Ok(path)
}

fn execute(
    _platform: &Platform,
    args: BenchArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let format = args.output;
    let result = (|| -> CmdResult<String> {
        match args.command {
            BenchCommand::Cancel { path, profile } => {
                let dir = if path.is_dir() {
                    path.clone()
                } else {
                    path.parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| path.clone())
                };
                if !dir.is_dir() {
                    return Err(CmdError::data(format!(
                        "benchmark run directory {} does not exist",
                        dir.display()
                    )));
                }
                let cancel_file = dir.join("cancel.request");
                fs::write(&cancel_file, b"cancel\n").map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        cancel_file.display()
                    ))
                })?;
                let value = json!({
                    "schema_version": SCHEMA_VERSION,
                    "ok": true,
                    "kind": "bench_cancel",
                    "path": dir.to_string_lossy(),
                    "cancel_file": cancel_file.to_string_lossy(),
                    "cancelled_requested": true,
                    "profile": profile,
                    "note": "a running local bench run observes cancel.request between requests",
                });
                match format {
                    BenchFormat::Json => serde_json::to_string(&value)
                        .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}"))),
                    BenchFormat::Human | BenchFormat::Markdown => {
                        Ok(format!("cancel requested for benchmark {}", dir.display()))
                    }
                }
            }
            BenchCommand::Run {
                url,
                out,
                suite,
                condition,
                model,
                prompt,
                max_tokens,
                api_key,
                streaming,
                concurrency,
                optional_concurrency,
                corpus,
            } => {
                if !(1..=64).contains(&concurrency) {
                    return Err(CmdError::input("--concurrency must be in 1..64"));
                }
                let (phases, corpus_meta, corpus_specs) = if suite == "standard-v1" {
                    if let Some(directory) = &corpus {
                        let (phases, meta, specs) = corpus_phases(directory, optional_concurrency)?;
                        (phases, Some(meta), Some(specs))
                    } else {
                        (
                            suite_phases(&suite, &prompt, max_tokens, optional_concurrency)?,
                            None,
                            None,
                        )
                    }
                } else {
                    (
                        suite_phases(&suite, &prompt, max_tokens, optional_concurrency)?,
                        None,
                        None,
                    )
                };
                if fs::symlink_metadata(&out).is_ok() {
                    return Err(CmdError::input(format!(
                        "output directory {} already exists; choose a new directory",
                        out.display()
                    )));
                }
                fs::create_dir_all(&out).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", out.display()))
                })?;
                let cancel_file = out.join("cancel.request");
                if let (Some(specs), Some(meta)) = (&corpus_specs, &corpus_meta) {
                    let report = run_corpus_specs(
                        &url,
                        specs,
                        meta,
                        optional_concurrency,
                        streaming,
                        &api_key,
                        &model,
                        &suite,
                        condition.as_deref().unwrap_or("local-loopback"),
                        concurrency,
                        &cancel_file,
                    )?;
                    let path = write_report_in_dir(&out, &report)?;
                    let report_summary = summary_object(&report)?;
                    return match format {
                        BenchFormat::Json => serde_json::to_string(&json!({
                            "schema_version": SCHEMA_VERSION,
                            "ok": true,
                            "kind": "bench_run",
                            "path": path.to_string_lossy(),
                            "report": report_summary,
                        }))
                        .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}"))),
                        BenchFormat::Human => Ok(format!(
                            "{}\nreport saved to {}",
                            human_summary(&report_summary),
                            path.display()
                        )),
                        BenchFormat::Markdown => Ok(format!(
                            "{}\nreport saved to {}",
                            markdown_summary(&report_summary),
                            path.display()
                        )),
                    };
                }
                let mut cancelled = false;
                let mut phase_values = Vec::new();
                let mut model_id: Option<String> = None;
                let mut server_root: Option<String> = None;
                'phases: for (kind, requests) in &phases {
                    let mut measured_latencies = Vec::new();
                    let mut measured_ttfts = Vec::new();
                    let mut phase_tokens = 0u64;
                    let mut phase_latency = 0.0f64;
                    let mut request_rows = Vec::new();
                    let workers = if matches!(kind.as_str(), "mixed" | "overload" | "concurrency") {
                        if kind == "concurrency" && concurrency == 1 {
                            4
                        } else {
                            concurrency as usize
                        }
                    } else {
                        1
                    };
                    if cancel_file.exists() {
                        cancelled = true;
                        break 'phases;
                    }
                    let results: Vec<(usize, CmdResult<(Value, f64)>)> = if workers > 1 {
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = requests
                                .iter()
                                .enumerate()
                                .map(|(index, (request_prompt, tokens, _label))| {
                                    let url = &url;
                                    let model = &model;
                                    let api_key = &api_key;
                                    scope.spawn(move || {
                                        (
                                            index,
                                            local_benchmark(
                                                url,
                                                model,
                                                request_prompt,
                                                *tokens,
                                                api_key,
                                                streaming,
                                            ),
                                        )
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|handle| {
                                    handle.join().unwrap_or_else(|_| {
                                        (0, Err(CmdError::data("benchmark worker panicked")))
                                    })
                                })
                                .collect()
                        })
                    } else {
                        let mut rows = Vec::new();
                        for (index, (request_prompt, tokens, _label)) in requests.iter().enumerate()
                        {
                            if cancel_file.exists() {
                                cancelled = true;
                                break;
                            }
                            rows.push((
                                index,
                                local_benchmark(
                                    &url,
                                    &model,
                                    request_prompt,
                                    *tokens,
                                    &api_key,
                                    streaming,
                                ),
                            ));
                        }
                        rows
                    };
                    for (index, result) in &results {
                        let (request_prompt, tokens, label) = &requests[*index];
                        let (measured, latency) = result.clone()?;
                        phase_latency += latency;
                        if let Some(completion) = measured["completion_tokens"].as_u64() {
                            phase_tokens += completion;
                        }
                        if let Some(ttft) = measured["ttft_s"].as_f64() {
                            measured_ttfts.push(ttft);
                        }
                        if model_id.is_none() {
                            model_id = measured["model_id"].as_str().map(str::to_string);
                        }
                        if server_root.is_none() {
                            server_root = measured["server_root"].as_str().map(str::to_string);
                        }
                        measured_latencies.push(latency);
                        request_rows.push(json!({
                            "prompt_sha256": sha256_hex(request_prompt.as_bytes()),
                            "max_tokens": tokens,
                            "label": label,
                        }));
                    }
                    let p95 = percentile_95(&measured_latencies);
                    let p95_ttft = percentile_95(&measured_ttfts);
                    let rate = if phase_tokens > 0 && phase_latency > 0.0 {
                        Some(phase_tokens as f64 / phase_latency)
                    } else {
                        None
                    };
                    phase_values.push(json!({
                        "kind": kind,
                        "requested": request_rows.len(),
                        "client_workers": workers,
                        "duration_s": phase_latency,
                        "requests": request_rows,
                        "summary": {
                            "p95_ttft_s": p95_ttft,
                            "p95_latency_s": p95,
                            "output_tok_s": rate,
                        },
                    }));
                }
                let run_id = format!(
                    "{:032x}",
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0)
                        & u128::from(u64::MAX)
                );
                let report = json!({
                    "schema_version": 1,
                    "kind": bench_report_kind(),
                    "run_id": run_id,
                    "suite": suite,
                    "started_at": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                    "condition": condition.unwrap_or_else(|| "local-loopback".to_string()),
                    "successful": !cancelled,
                    "cancelled": cancelled,
                    "model_id": model_id.unwrap_or_else(|| model.clone()),
                    "server_root": server_root,
                    "profile_identity": null,
                    "profile_running_match": "unverified",
                    "instance_id": "local-http",
                    "environment": {"server_root": server_root},
                    "corpus": corpus_meta.unwrap_or(Value::Null),
                    "request_counts": phase_values
                        .iter()
                        .map(|phase| {
                            (
                                phase["kind"].as_str().unwrap_or("?").to_string(),
                                json!({"executed": phase["requested"], "planned": phase["requested"]}),
                            )
                        })
                        .collect::<serde_json::Map<String, Value>>(),
                    "phases": phase_values,
                    "limitations": [
                        "local loopback HTTP subset; non-streaming requests leave p95 TTFT unavailable; mixed-phase concurrency is a simple worker pool",
                        "condition is operator-supplied; no engine telemetry or hardware attestation",
                        "this is not the full standard-v1 benchmark protocol"
                    ],
                });
                let path = write_report_in_dir(&out, &report)?;
                let report_summary = summary_object(&report)?;
                match format {
                    BenchFormat::Json => serde_json::to_string(&json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "kind": "bench_run",
                        "path": path.to_string_lossy(),
                        "report": report_summary,
                    }))
                    .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}"))),
                    BenchFormat::Human => Ok(format!(
                        "{}\nreport saved to {}",
                        human_summary(&report_summary),
                        path.display()
                    )),
                    BenchFormat::Markdown => Ok(format!(
                        "{}\nreport saved to {}",
                        markdown_summary(&report_summary),
                        path.display()
                    )),
                }
            }
            BenchCommand::Report { path, out } => {
                let (value, target) = load_report(&path)?;
                let summary = summary_object(&value)?;
                let text = match format {
                    BenchFormat::Json => serde_json::to_string(&json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "kind": "bench_report",
                        "path": target.to_string_lossy(),
                        "report": summary,
                    }))
                    .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}")))?,
                    BenchFormat::Human => human_summary(&summary),
                    BenchFormat::Markdown => markdown_summary(&summary),
                };
                if let Some(out) = out {
                    write_new_file(&out, &markdown_summary(&summary))?;
                }
                Ok(text)
            }
            BenchCommand::Compare {
                baseline,
                candidate,
                out,
            } => {
                let (base, _) = load_report(&baseline)?;
                let (cand, _) = load_report(&candidate)?;
                let compared = compare_reports(&base, &cand)?;
                let text = match format {
                    BenchFormat::Json => serde_json::to_string(&compared)
                        .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}")))?,
                    BenchFormat::Human => human_compare(&compared),
                    BenchFormat::Markdown => markdown_compare(&compared),
                };
                if let Some(out) = out {
                    write_new_file(&out, &markdown_compare(&compared))?;
                }
                Ok(text)
            }
            BenchCommand::List { dir } => {
                let mut entries = Vec::new();
                let mut folders: Vec<PathBuf> = fs::read_dir(&dir)
                    .map_err(|error| {
                        CmdError::data(format!("could not list {}: {error}", dir.display()))
                    })?
                    .flatten()
                    .map(|entry| entry.path())
                    .collect();
                folders.sort();
                for folder in folders {
                    let results = report_path(&folder);
                    if !results.is_file() {
                        continue;
                    }
                    match load_report(&folder).and_then(|(value, _)| summary_object(&value)) {
                        Ok(summary) => entries.push(json!({
                            "dir": folder.to_string_lossy(),
                            "run_id": summary["run_id"],
                            "suite": summary["suite"],
                            "condition": summary["condition"],
                            "successful": summary["successful"],
                        })),
                        Err(error) => entries.push(json!({
                            "dir": folder.to_string_lossy(),
                            "error": error.message,
                        })),
                    }
                }
                let human = if entries.is_empty() {
                    format!("No saved benchmark reports under {}", dir.display())
                } else {
                    entries
                        .iter()
                        .map(|entry| {
                            format!(
                                "{}  {}  {}  {}",
                                entry["dir"].as_str().unwrap_or(""),
                                entry["suite"].as_str().unwrap_or("?"),
                                entry["condition"].as_str().unwrap_or("--"),
                                entry["successful"]
                                    .as_bool()
                                    .map(|ok| if ok { "passed" } else { "failed" })
                                    .unwrap_or("invalid")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                match format {
                    BenchFormat::Json => serde_json::to_string(&json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "kind": "bench_list",
                        "dir": dir.to_string_lossy(),
                        "reports": entries,
                    }))
                    .map_err(|e| CmdError::new(2, format!("could not encode JSON: {e}"))),
                    BenchFormat::Human | BenchFormat::Markdown => Ok(human),
                }
            }
        }
    })();
    // JSON already carries its own envelope; human/markdown errors are printed
    // by finish_ok, so use a plain-output variant here.
    match format {
        BenchFormat::Json => finish_ok(result, OutputFormat::Json, stdout, stderr),
        BenchFormat::Human | BenchFormat::Markdown => match result {
            Ok(text) => {
                if writeln!(stdout, "{text}").is_err() {
                    let _ = writeln!(stderr, "bitinf: could not write command output");
                    return 2;
                }
                0
            }
            Err(error) => {
                let _ = writeln!(stderr, "bitinf: {}", error.message);
                error.code
            }
        },
    }
}

pub fn run(args: BenchArgs) -> ExitCode {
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

    fn run_on(args: BenchArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(&Platform::current(), args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn report(run_id: &str, output_tok_s: f64, model: &str) -> Value {
        json!({
            "schema_version": 1,
            "kind": bench_report_kind(),
            "run_id": run_id,
            "suite": "parallel-mixed-v1",
            "condition": run_id,
            "successful": true,
            "cancelled": false,
            "model_id": model,
            "profile_identity": {"source_sha256": "a".repeat(64)},
            "profile_running_match": "unverified",
            "phases": [
                {"kind":"warmup","requested":1,"client_workers":1,"duration_s":1.0,
                 "requests":[{"prompt_sha256":"b".repeat(64),"max_tokens":8,"label":"warmup"}],
                 "summary":{"p95_ttft_s":0.1,"p95_latency_s":0.2,"output_tok_s":10.0}},
                {"kind":"mixed","requested":2,"client_workers":2,"duration_s":2.0,
                 "requests":[{"prompt_sha256":"b".repeat(64),"max_tokens":8,"label":"short"},
                              {"prompt_sha256":"c".repeat(64),"max_tokens":16,"label":"long"}],
                 "summary":{"p95_ttft_s":0.5,"p95_latency_s":1.0,"output_tok_s":output_tok_s}},
                {"kind":"mixed","requested":2,"client_workers":2,"duration_s":2.0,
                 "requests":[{"prompt_sha256":"b".repeat(64),"max_tokens":8,"label":"short"},
                              {"prompt_sha256":"c".repeat(64),"max_tokens":16,"label":"long"}],
                 "summary":{"p95_ttft_s":0.7,"p95_latency_s":1.2,"output_tok_s":output_tok_s + 2.0}}
            ]
        })
    }

    fn temp(label: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-bench-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn write_report(root: &Path, name: &str, value: &Value) -> PathBuf {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("results.json"),
            serde_json::to_string(value).unwrap(),
        )
        .unwrap();
        dir
    }

    #[test]
    fn report_summarizes_phases() {
        let root = temp("report");
        let dir = write_report(&root, "run-a", &report("run-a", 100.0, "demo"));
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::Report {
                path: dir,
                out: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["report"]["phases"].as_array().unwrap().len(), 3);
        assert_eq!(
            value["report"]["phases"][1]["summary"]["output_tok_s"],
            100.0
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn compare_reports_delta_and_workload_mismatch() {
        let root = temp("compare");
        let base = write_report(&root, "base", &report("base", 100.0, "demo"));
        let cand = write_report(&root, "cand", &report("cand", 120.0, "demo"));
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::Compare {
                baseline: base.clone(),
                candidate: cand.clone(),
                out: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let metric = &value["median_primary_metrics"]["output_tok_s"];
        assert_eq!(metric["baseline"], 101.0);
        assert_eq!(metric["candidate"], 121.0);
        let delta = metric["delta_percent"].as_f64().unwrap();
        assert!((delta - (20.0 / 101.0 * 100.0)).abs() < 1e-9);

        let mut changed = report("other", 130.0, "demo");
        changed["phases"][1]["requests"][0]["max_tokens"] = json!(9);
        let other = write_report(&root, "other", &changed);
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::Compare {
                baseline: base,
                candidate: other,
                out: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("workload"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn compare_rejects_different_models() {
        let root = temp("models");
        let base = write_report(&root, "base", &report("base", 100.0, "demo"));
        let cand = write_report(&root, "cand", &report("cand", 120.0, "other"));
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::Compare {
                baseline: base,
                candidate: cand,
                out: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("model"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn list_reports_under_folder() {
        let root = temp("list");
        write_report(&root, "run-a", &report("run-a", 100.0, "demo"));
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::List { dir: root.clone() },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["reports"][0]["suite"], "parallel-mixed-v1");
        let _ = fs::remove_dir_all(root);
    }

    struct MockHttp {
        url: String,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl MockHttp {
        fn start(body: &'static str) -> Self {
            use std::net::TcpListener;
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::Arc;
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_thread = stop.clone();
            let handle = std::thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let mut buffer = [0u8; 8192];
                            let _ = stream.read(&mut buffer);
                            let response = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                url: format!("http://{addr}"),
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockHttp {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn run_writes_a_loadable_local_report() {
        let server = MockHttp::start(
            r#"{"model":"mock-model","choices":[{"message":{"content":"hi"}}],"usage":{"completion_tokens":4}}"#,
        );
        let root = temp("run");
        let out = root.join("run-a");
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out: out.clone(),
                suite: "local-smoke-v1".into(),
                condition: Some("fixture".into()),
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 1,
                optional_concurrency: false,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out_text}");
        let value: Value = serde_json::from_str(&out_text).unwrap();
        assert_eq!(value["kind"], "bench_run");
        assert_eq!(value["report"]["successful"], true);
        assert_eq!(value["report"]["model_id"], "mock-model");
        assert!(out.join("results.json").is_file());
        let (code, report_out, _) = run_on(BenchArgs {
            command: BenchCommand::Report {
                path: out.clone(),
                out: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{report_out}");
        let report: Value = serde_json::from_str(&report_out).unwrap();
        assert_eq!(
            report["report"]["phases"][0]["summary"]["p95_ttft_s"],
            Value::Null
        );
        assert!(report["report"]["phases"][0]["summary"]["output_tok_s"].is_number());

        // Existing output directory is refused.
        let (code, _, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out: out.clone(),
                suite: "local-smoke-v1".into(),
                condition: None,
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 1,
                optional_concurrency: false,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 2);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn run_refuses_non_loopback_url() {
        let root = temp("remote");
        let (code, out, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: "http://192.0.2.1:8080".into(),
                out: root.join("out"),
                suite: "local-smoke-v1".into(),
                condition: None,
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 1,
                optional_concurrency: false,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("loopback"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn standard_suite_runs_multiple_phases_and_cancel_requests() {
        let server = MockHttp::start(
            r#"{"model":"mock-model","choices":[{"message":{"content":"hi"}}],"usage":{"completion_tokens":4}}"#,
        );
        let root = temp("suite");
        let out = root.join("run-suite");
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out: out.clone(),
                suite: "serving-smoke".into(),
                condition: None,
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 1,
                optional_concurrency: false,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out_text}");
        let value: Value = serde_json::from_str(&out_text).unwrap();
        let phases = value["report"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 3);
        assert_eq!(phases[0]["kind"], "warmup");
        assert_eq!(phases[1]["kind"], "serial");
        assert_eq!(phases[1]["requested"], 3);
        assert_eq!(phases[2]["kind"], "mixed");
        assert_eq!(value["report"]["successful"], true);
        assert!(phases[1]["summary"]["output_tok_s"].is_number());

        let (code, cancel_text, _) = run_on(BenchArgs {
            command: BenchCommand::Cancel {
                path: out.clone(),
                profile: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{cancel_text}");
        let value: Value = serde_json::from_str(&cancel_text).unwrap();
        assert_eq!(value["cancelled_requested"], true);
        assert!(out.join("cancel.request").is_file());
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn streaming_streaming_ttft_and_concurrent_mixed_phase() {
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let server = std::thread::spawn(move || {
            while !stop_thread.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        std::thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let mut buffer = [0u8; 8192];
                            let _ = stream.read(&mut buffer);
                            let body = concat!(
                                "data: {\"model\":\"mock\",\"choices\":[{\"delta\":{\"content\":\"h\"}}]}\n\n",
                                "data: {\"choices\":[{\"delta\":{\"content\":\"i\"}}]}\n\n",
                                "data: {\"usage\":{\"completion_tokens\":2}}\n\n",
                                "data: [DONE]\n\n"
                            );
                            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(header.as_bytes());
                            let _ = stream.write_all(body.as_bytes());
                            let _ = stream.flush();
                        });
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        let root = temp("streaming");
        let out = root.join("run-stream");
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: format!("http://{addr}"),
                out: out.clone(),
                suite: "serving-smoke".into(),
                condition: Some("stream".into()),
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: true,
                concurrency: 2,
                optional_concurrency: false,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out_text}");
        let value: Value = serde_json::from_str(&out_text).unwrap();
        let phases = value["report"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 3);
        assert!(phases[0]["summary"]["p95_ttft_s"].is_number(), "{out_text}");
        assert_eq!(phases[2]["kind"], "mixed");
        assert_eq!(phases[2]["client_workers"], 2);
        assert!(phases[1]["summary"]["output_tok_s"].is_number());
        stop.store(true, Ordering::SeqCst);
        let _ = server.join();
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn standard_v1_runs_frozen_phase_counts_and_optional_concurrency() {
        let server = MockHttp::start(
            r#"{"model":"mock-model","choices":[{"message":{"content":"hi"}}],"usage":{"completion_tokens":4}}"#,
        );
        let root = temp("standard");
        let out = root.join("standard-run");
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out,
                suite: "standard-v1".into(),
                condition: None,
                model: "demo".into(),
                prompt: "hello".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 2,
                optional_concurrency: true,
                corpus: None,
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out_text}");
        let value: Value = serde_json::from_str(&out_text).unwrap();
        let phases = value["report"]["phases"].as_array().unwrap();
        let kinds: Vec<&str> = phases
            .iter()
            .map(|phase| phase["kind"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            vec!["warmup", "performance", "sanity", "concurrency"]
        );
        assert_eq!(phases[0]["requested"], 1);
        assert_eq!(phases[1]["requested"], 9);
        assert_eq!(phases[2]["requested"], 12);
        assert_eq!(phases[3]["requested"], 12);
        assert_eq!(phases[3]["client_workers"], 2);
        assert_eq!(
            value["report"]["request_counts"]["performance"]["executed"],
            9
        );
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn standard_v1_corpus_manifest_hashes_and_labels_are_verified() {
        let root = temp("corpus");
        let corpus = root.join("corpus");
        let requests_dir = corpus.join("requests");
        std::fs::create_dir_all(&requests_dir).unwrap();
        let counts = [
            ("warmup", 1usize),
            ("performance", 9),
            ("sanity", 12),
            ("concurrency", 12),
        ];
        let mut request_ids = Vec::new();
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for (phase, count) in counts {
            for index in 0..count {
                let id = format!("{phase}-{index}");
                let mut spec = json!({
                    "id": id, "phase": phase, "case_id": format!("case-{phase}-{index}"),
                    "repetition": index / 3 + 1, "max_output_tokens": 8, "seed": 7,
                    "temperature": 0.5,
                    "messages": [{"role": "user", "content": format!("frozen prompt {phase} {index}")}]
                });
                if phase == "sanity" {
                    spec["expected"] = json!({"kind": "json", "value": {"ok": true, "count": 3}});
                    spec["category"] = json!("instruction");
                }
                if phase == "concurrency" {
                    spec["round"] = json!(index / 4 + 1);
                    spec["concurrency"] = json!(4);
                }
                files.push((
                    format!("requests/{id}.json"),
                    serde_json::to_vec_pretty(&spec).unwrap(),
                ));
                request_ids.push(id);
            }
        }
        let build = json!({
            "protocol_id": standard_protocol_id(),
            "bundle": "local-fixture",
            "requests": request_ids.iter().map(|id| json!({"id": id})).collect::<Vec<_>>(),
        });
        std::fs::write(
            corpus.join("build.json"),
            serde_json::to_vec_pretty(&build).unwrap(),
        )
        .unwrap();
        files.push((
            "build.json".to_string(),
            serde_json::to_vec_pretty(&build).unwrap(),
        ));
        let mut manifest = String::new();
        for (name, bytes) in &files {
            if name.starts_with("requests/") {
                std::fs::write(corpus.join(name), bytes).unwrap();
            }
            manifest.push_str(&format!("{}  {}\n", sha256_hex(bytes), name));
        }
        std::fs::write(corpus.join("MANIFEST.sha256"), manifest.as_bytes()).unwrap();
        let server = MockHttp::start(
            r#"{"model":"mock-model","choices":[{"message":{"content":"{\"ok\": true, \"count\": 3}"}}],"usage":{"completion_tokens":4}}"#,
        );
        let out = root.join("run-corpus");
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out,
                suite: "standard-v1".into(),
                condition: None,
                model: "demo".into(),
                prompt: "unused".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 4,
                optional_concurrency: true,
                corpus: Some(corpus.clone()),
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 0, "{out_text}");
        let value: Value = serde_json::from_str(&out_text).unwrap();
        assert_eq!(value["report"]["corpus"]["loaded"], true);
        assert_eq!(
            value["report"]["corpus"]["protocol_id"],
            standard_protocol_id()
        );
        assert_eq!(value["report"]["corpus"]["request_count"], 34);
        assert_eq!(
            value["report"]["corpus"]["planned_counts"]["concurrency"],
            12
        );
        let manifest_sha = value["report"]["corpus"]["manifest_sha256"]
            .as_str()
            .unwrap();
        assert_eq!(
            manifest_sha,
            sha256_hex(&std::fs::read(corpus.join("MANIFEST.sha256")).unwrap())
        );
        let phases = value["report"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 4);
        assert_eq!(phases[1]["requested"], 9);
        assert_eq!(phases[2]["requested"], 12);
        assert_eq!(phases[3]["kind"], "concurrency");
        assert_eq!(phases[3]["client_workers"], 4);

        // Tampering with a request file must be rejected by the manifest check.
        std::fs::write(corpus.join("requests/warmup-0.json"), b"{}").unwrap();
        let (code, out_text, _) = run_on(BenchArgs {
            command: BenchCommand::Run {
                url: server.url.clone(),
                out: root.join("run-corpus2"),
                suite: "standard-v1".into(),
                condition: None,
                model: "demo".into(),
                prompt: "unused".into(),
                max_tokens: 8,
                api_key: "local".into(),
                streaming: false,
                concurrency: 1,
                optional_concurrency: false,
                corpus: Some(corpus),
            },
            output: BenchFormat::Json,
        });
        assert_eq!(code, 5, "{out_text}");
        assert!(out_text.contains("corpus fixture file changed"));
        let _ = fs::remove_dir_all(root);
    }
}
