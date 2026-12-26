//! `bitinf monitor`: one-shot or watched human summary of a loopback
//! BitInf/legacy telemetry server's `/v1/status` and `/metrics`.
//!
//! All HTTP I/O goes through `bitinf_tui::poll::{PollClient, PollEndpoint}`,
//! so the endpoint is restricted to loopback HTTP roots and the two read-only
//! telemetry paths. `/metrics` is accepted as either JSON (the legacy monitor
//! shape, aggregated by `bitinf_serve::monitor`) or the Prometheus text emitted
//! by the current BitInf server.

use std::fmt::Write as FmtWrite;
use std::io::{self, Write as IoWrite};
use std::process::ExitCode;
use std::time::Duration;

use bitinf_serve::monitor::{aggregate_monitor_metrics, MonitorSnapshot};
use bitinf_tui::poll::{PollClient, PollEndpoint, PollError, METRICS_PATH};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

fn parse_loopback_endpoint(raw: &str) -> Result<String, String> {
    PollEndpoint::parse(raw)
        .map(|endpoint| endpoint.base_url())
        .map_err(|error| error.to_string())
}

fn parse_positive_seconds(raw: &str) -> Result<u64, String> {
    match raw.parse::<u64>() {
        Ok(value) if value > 0 => Ok(value),
        _ => Err(format!(
            "expected a positive number of seconds, got {raw:?}"
        )),
    }
}

/// Output format for `bitinf monitor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum MonitorOutput {
    Human,
    Json,
}

/// Arguments for `bitinf monitor`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct MonitorArgs {
    /// Loopback telemetry server root, e.g. http://127.0.0.1:8080
    #[arg(
        long,
        value_name = "URL",
        default_value = "http://127.0.0.1:8080",
        value_parser = parse_loopback_endpoint
    )]
    pub endpoint: String,
    /// Poll once and exit (the default when --watch is absent)
    #[arg(long, conflicts_with = "watch")]
    pub once: bool,
    /// Keep polling until interrupted
    #[arg(long, conflicts_with = "once")]
    pub watch: bool,
    /// Seconds between polls in --watch mode
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 2,
        value_parser = parse_positive_seconds
    )]
    pub interval: u64,
    /// Overall timeout for each telemetry request, in seconds
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 3,
        value_parser = parse_positive_seconds
    )]
    pub timeout: u64,
    /// Output format: human summary or one structured JSON snapshot per poll
    #[arg(long, value_enum, default_value_t = MonitorOutput::Human)]
    pub output: MonitorOutput,
}

/// Values extracted from the current server's Prometheus `/metrics` text.
#[derive(Debug, Clone, PartialEq, Default)]
struct PrometheusMetrics {
    service: Option<String>,
    model: Option<String>,
    version: Option<String>,
    uptime_s: Option<f64>,
    start_time: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
enum MetricsPayload {
    Json(Value),
    Prometheus(PrometheusMetrics),
}

/// Parse `key="value"` label pairs from a Prometheus label list.
fn parse_labels(text: &str) -> Vec<(String, String)> {
    let mut labels = Vec::new();
    let mut index = 0usize;
    while index < text.len() {
        let rest = &text[index..];
        let Some(equals_at) = rest.find('=') else {
            break;
        };
        let key = rest[..equals_at]
            .trim()
            .trim_start_matches(',')
            .trim()
            .to_string();
        let after_equals = &rest[equals_at + 1..];
        if !after_equals.starts_with('"') {
            let Some(next_comma) = after_equals.find(',') else {
                break;
            };
            index += equals_at + 1 + next_comma + 1;
            continue;
        }
        let mut value = String::new();
        let mut escaped = false;
        let mut closed_at = None;
        for (offset, ch) in after_equals[1..].char_indices() {
            if escaped {
                value.push(ch);
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                closed_at = Some(1 + offset + ch.len_utf8());
                break;
            } else {
                value.push(ch);
            }
        }
        let Some(closed_at) = closed_at else {
            break;
        };
        if !key.is_empty() {
            labels.push((key, value));
        }
        index += equals_at + 1 + closed_at;
        let rest = &text[index..];
        if let Some(comma) = rest.find(',') {
            if rest[..comma].trim().is_empty() {
                index += comma + 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    labels
}

fn parse_prometheus(text: &str) -> PrometheusMetrics {
    let mut parsed = PrometheusMetrics::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(series) = parts.next() else {
            continue;
        };
        let Some(value_text) = parts.next() else {
            continue;
        };
        let value = value_text.parse::<f64>().ok();
        if let Some(labels) = series
            .strip_prefix("bitinf_service_info{")
            .and_then(|rest| rest.strip_suffix('}'))
        {
            for (key, label_value) in parse_labels(labels) {
                match key.as_str() {
                    "service" => parsed.service = Some(label_value),
                    "model" => parsed.model = Some(label_value),
                    "version" => parsed.version = Some(label_value),
                    _ => {}
                }
            }
        } else if series == "bitinf_uptime_seconds" {
            parsed.uptime_s = value;
        } else if series == "bitinf_start_time_seconds" {
            parsed.start_time = value;
        }
    }
    parsed
}

fn fetch_metrics(client: &PollClient) -> Result<MetricsPayload, PollError> {
    let response = client.get(METRICS_PATH)?;
    if !(200..300).contains(&response.status) {
        return Err(PollError::HttpStatus(response.status));
    }
    match serde_json::from_slice::<Value>(&response.body) {
        Ok(Value::Object(map)) => Ok(MetricsPayload::Json(Value::Object(map))),
        Ok(_) => Err(PollError::NotJsonObject),
        Err(json_error) => {
            let content_type = response.header("content-type").unwrap_or("");
            let text = String::from_utf8_lossy(&response.body);
            let looks_prometheus = content_type.to_ascii_lowercase().contains("text/plain")
                || text
                    .lines()
                    .any(|line| line.trim_start().starts_with("bitinf_"));
            if looks_prometheus {
                Ok(MetricsPayload::Prometheus(parse_prometheus(&text)))
            } else {
                Err(PollError::InvalidJson(json_error.to_string()))
            }
        }
    }
}

fn poll_data(client: &PollClient) -> Result<(Value, MetricsPayload), PollError> {
    let status = client.fetch_status()?;
    let metrics = fetch_metrics(client)?;
    Ok((status, metrics))
}

fn poll_rendered(
    client: &PollClient,
    endpoint: &PollEndpoint,
    output: MonitorOutput,
) -> Result<String, PollError> {
    let (status, metrics) = poll_data(client)?;
    match output {
        MonitorOutput::Human => Ok(format_monitor_summary(
            &endpoint.base_url(),
            &status,
            &metrics,
        )),
        MonitorOutput::Json => {
            Ok(snapshot_value(&endpoint.base_url(), &status, &metrics).to_string())
        }
    }
}

/// Structured parity snapshot. Keys are fixed: top-level `endpoint`, `metrics`,
/// `schema_version`, `status`; `metrics` carries `format` plus a `payload`
/// object. Missing Prometheus readings are explicit nulls.
fn snapshot_value(endpoint: &str, status: &Value, metrics: &MetricsPayload) -> Value {
    let metrics_value = match metrics {
        MetricsPayload::Json(document) => json!({
            "format": "json",
            "payload": document,
        }),
        MetricsPayload::Prometheus(parsed) => json!({
            "format": "prometheus",
            "payload": {
                "service": parsed.service.as_deref(),
                "model": parsed.model.as_deref(),
                "version": parsed.version.as_deref(),
                "uptime_seconds": parsed.uptime_s,
                "start_time_seconds": parsed.start_time,
            },
        }),
    };
    json!({
        "schema_version": 1,
        "endpoint": endpoint,
        "status": status,
        "metrics": metrics_value,
    })
}

fn text_field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

fn num_field(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

fn fmt_num(value: Option<f64>, digits: usize, unit: &str) -> String {
    match value {
        Some(number) if number.is_finite() => format!("{:.*}{unit}", digits, number),
        _ => "unknown".to_string(),
    }
}

fn fmt_uptime(value: Option<f64>) -> String {
    match value {
        Some(seconds) if seconds.is_finite() && seconds >= 0.0 => {
            format!("{}s", seconds.round() as u64)
        }
        _ => "unknown".to_string(),
    }
}

fn format_monitor_snapshot(out: &mut String, snapshot: &MonitorSnapshot) {
    let state = if snapshot.state_raw.is_empty() {
        format!("{:?}", snapshot.state).to_lowercase()
    } else {
        snapshot.state_raw.clone()
    };
    let _ = writeln!(out, "  State: {state} | queued {}", snapshot.queued);
    if snapshot.progress_done.is_some() || snapshot.progress_total.is_some() {
        let _ = writeln!(
            out,
            "  Progress: {} / {}",
            fmt_num(snapshot.progress_done, 0, ""),
            fmt_num(snapshot.progress_total, 0, "")
        );
    }
    if let Some(speed) = snapshot.speed_tok_s {
        let note = snapshot
            .speed_note
            .as_deref()
            .map(|note| format!(" ({note})"))
            .unwrap_or_default();
        let _ = writeln!(out, "  Speed: {} tok/s{note}", fmt_num(Some(speed), 1, ""));
    }
    if snapshot.engine.model.is_some() || snapshot.engine.version.is_some() {
        let mut line = String::from("  Engine:");
        if let Some(model) = &snapshot.engine.model {
            let _ = write!(line, " model {model}");
        }
        if let Some(version) = &snapshot.engine.version {
            let _ = write!(line, " version {version}");
        }
        let _ = writeln!(out, "{line}");
    }
    if let Some(error) = &snapshot.engine.error {
        let _ = writeln!(out, "  Engine error: {error}");
    }
    if snapshot.hardware.ram.used_gib.is_some() || snapshot.hardware.ram.total_gib.is_some() {
        let _ = writeln!(
            out,
            "  RAM: {} / {}",
            fmt_num(snapshot.hardware.ram.used_gib, 1, " GiB"),
            fmt_num(snapshot.hardware.ram.total_gib, 1, " GiB")
        );
    }

    let gpu = &snapshot.hardware.gpu;
    if gpu.name.is_some()
        || gpu.count.is_some()
        || gpu.util_pct.is_some()
        || gpu.vram_used_gib.is_some()
        || gpu.vram_total_gib.is_some()
        || gpu.temp_c.is_some()
        || gpu.power_w.is_some()
    {
        let mut line = String::from("  GPU:");
        if let Some(name) = &gpu.name {
            let _ = write!(line, " {name}");
        }
        if let Some(count) = gpu.count {
            let _ = write!(line, " x{}", fmt_num(Some(count), 0, ""));
        }
        if let Some(util) = gpu.util_pct {
            let _ = write!(line, " | util {}", fmt_num(Some(util), 0, "%"));
        }
        if gpu.vram_used_gib.is_some() || gpu.vram_total_gib.is_some() {
            let _ = write!(
                line,
                " | VRAM {} / {}",
                fmt_num(gpu.vram_used_gib, 1, " GiB"),
                fmt_num(gpu.vram_total_gib, 1, " GiB")
            );
        }
        if let Some(temp) = gpu.temp_c {
            let _ = write!(line, " | temp {}", fmt_num(Some(temp), 0, " C"));
        }
        if let Some(power) = gpu.power_w {
            let _ = write!(line, " | power {}", fmt_num(Some(power), 0, " W"));
        }
        let _ = writeln!(out, "{line}");
    }
    for card in &gpu.cards {
        let index = card
            .index
            .map(|value| value.to_string())
            .unwrap_or_else(|| "?".to_string());
        let mut line = format!("  GPU {index}:");
        if let Some(name) = &card.name {
            let _ = write!(line, " {name}");
        }
        if let Some(util) = card.util_pct {
            let _ = write!(line, " | util {}", fmt_num(Some(util), 0, "%"));
        }
        if card.mem_used_gib.is_some() || card.mem_total_gib.is_some() {
            let _ = write!(
                line,
                " | VRAM {} / {}",
                fmt_num(card.mem_used_gib, 1, " GiB"),
                fmt_num(card.mem_total_gib, 1, " GiB")
            );
        }
        if let Some(temp) = card.temp_c {
            let _ = write!(line, " | temp {}", fmt_num(Some(temp), 0, " C"));
        }
        if let Some(power) = card.power_w {
            let _ = write!(line, " | power {}", fmt_num(Some(power), 0, " W"));
        }
        let _ = writeln!(out, "{line}");
    }

    let cpu = &snapshot.hardware.cpu;
    if cpu.load_pct.is_some() || cpu.cores.is_some() || cpu.threads.is_some() {
        let mut line = String::from("  CPU:");
        if let Some(load) = cpu.load_pct {
            let _ = write!(line, " load {}", fmt_num(Some(load), 0, "%"));
        }
        if let Some(cores) = cpu.cores {
            let _ = write!(line, " | cores {}", fmt_num(Some(cores), 0, ""));
        }
        if let Some(threads) = cpu.threads {
            let _ = write!(line, " | threads {}", fmt_num(Some(threads), 0, ""));
        }
        let _ = writeln!(out, "{line}");
    }

    let disk = &snapshot.hardware.disk;
    if disk.read_mb_s.is_some() || disk.write_mb_s.is_some() {
        let _ = writeln!(
            out,
            "  Disk: read {} | write {}",
            fmt_num(disk.read_mb_s, 1, " MB/s"),
            fmt_num(disk.write_mb_s, 1, " MB/s")
        );
    }

    let experts = &snapshot.engine.expert_residency;
    if experts.slots.is_some() || experts.experts.is_some() {
        let _ = writeln!(
            out,
            "  Experts: {} / {} ({} residency)",
            fmt_num(experts.slots, 0, ""),
            fmt_num(experts.experts, 0, ""),
            experts.percent_text()
        );
    }
}

fn format_metrics_json(out: &mut String, value: &Value) {
    match aggregate_monitor_metrics(value) {
        Some(snapshot) => format_monitor_snapshot(out, &snapshot),
        None => out.push_str("  JSON object (no recognized monitor fields)\n"),
    }
}

fn format_metrics_prometheus(out: &mut String, metrics: &PrometheusMetrics) {
    out.push_str("  Format: Prometheus text\n");
    let _ = writeln!(
        out,
        "  Service: {}",
        metrics.service.as_deref().unwrap_or("unknown")
    );
    let _ = writeln!(
        out,
        "  Model: {}",
        metrics.model.as_deref().unwrap_or("unknown")
    );
    let _ = writeln!(
        out,
        "  Version: {}",
        metrics.version.as_deref().unwrap_or("unknown")
    );
    let _ = writeln!(out, "  Uptime: {}", fmt_uptime(metrics.uptime_s));
    if let Some(start_time) = metrics.start_time {
        let _ = writeln!(
            out,
            "  Start time: {} (unix seconds)",
            fmt_num(Some(start_time), 0, "")
        );
    }
}

/// Render the human summary. Pure function of the endpoint string, the parsed
/// `/v1/status` JSON and the parsed `/metrics` payload.
fn format_monitor_summary(endpoint: &str, status: &Value, metrics: &MetricsPayload) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "BitInf monitor  {endpoint}");
    out.push_str("Status (/v1/status):\n");
    let _ = writeln!(
        out,
        "  Service: {}",
        text_field(status, "service").unwrap_or("unknown")
    );
    let _ = writeln!(
        out,
        "  Model: {}",
        text_field(status, "model").unwrap_or("unknown")
    );
    let _ = writeln!(
        out,
        "  Version: {}",
        text_field(status, "version").unwrap_or("unknown")
    );
    let _ = writeln!(
        out,
        "  Uptime: {}",
        fmt_uptime(num_field(status, "uptime_s"))
    );
    if let Some(loaded) = status.get("loaded").and_then(Value::as_bool) {
        let _ = writeln!(out, "  Loaded: {}", if loaded { "yes" } else { "no" });
    }
    if let Some(state) = text_field(status, "state")
        .or_else(|| status.pointer("/live/state").and_then(Value::as_str))
    {
        let _ = writeln!(out, "  State: {state}");
    }
    out.push_str("Metrics (/metrics):\n");
    match metrics {
        MetricsPayload::Json(value) => format_metrics_json(&mut out, value),
        MetricsPayload::Prometheus(metrics) => format_metrics_prometheus(&mut out, metrics),
    }
    out
}

fn execute_once<W: IoWrite, E: IoWrite>(
    client: &PollClient,
    endpoint: &PollEndpoint,
    output: MonitorOutput,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    match poll_rendered(client, endpoint, output) {
        Ok(summary) => {
            if let Err(error) = writeln!(stdout, "{summary}") {
                let _ = writeln!(stderr, "bitinf: monitor: could not write summary: {error}");
                2
            } else {
                0
            }
        }
        Err(error) => {
            let _ = writeln!(stderr, "bitinf: monitor: {error}");
            6
        }
    }
}

/// Run `bitinf monitor`. One-shot failures print a readable error and exit 6;
/// invalid endpoints are rejected during argument parsing (exit 2).
pub fn run(args: MonitorArgs) -> ExitCode {
    let endpoint = match PollEndpoint::parse(&args.endpoint) {
        Ok(endpoint) => endpoint,
        Err(error) => {
            eprintln!("bitinf: monitor: {error}");
            return ExitCode::from(2);
        }
    };
    let client =
        PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(args.timeout));
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();

    if args.watch {
        loop {
            match poll_rendered(&client, &endpoint, args.output) {
                Ok(summary) => {
                    if let Err(error) = writeln!(stdout, "{summary}") {
                        let _ =
                            writeln!(stderr, "bitinf: monitor: could not write summary: {error}");
                        return ExitCode::from(2);
                    }
                    let _ = stdout.flush();
                }
                Err(error) => {
                    let _ = writeln!(stderr, "bitinf: monitor: {error}");
                    let _ = stderr.flush();
                }
            }
            std::thread::sleep(Duration::from_secs(args.interval));
        }
    }

    ExitCode::from(execute_once(
        &client,
        &endpoint,
        args.output,
        &mut stdout,
        &mut stderr,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread::{self, JoinHandle};

    use clap::{Parser, Subcommand};
    use serde_json::json;

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        command: TestCommand,
    }

    #[derive(Subcommand)]
    enum TestCommand {
        Monitor(MonitorArgs),
    }

    #[test]
    fn parses_monitor_flags_and_rejects_non_loopback() {
        let cli = TestCli::try_parse_from(["bitinf", "monitor"]).unwrap();
        let TestCommand::Monitor(args) = cli.command;
        assert_eq!(args.endpoint, "http://127.0.0.1:8080");
        assert!(!args.once);
        assert!(!args.watch);
        assert_eq!(args.interval, 2);
        assert_eq!(args.timeout, 3);
        assert_eq!(args.output, MonitorOutput::Human);

        let cli = TestCli::try_parse_from([
            "bitinf",
            "monitor",
            "--endpoint",
            "http://LOCALHOST:9000/",
            "--once",
            "--timeout",
            "5",
            "--output",
            "json",
        ])
        .unwrap();
        let TestCommand::Monitor(args) = cli.command;
        assert_eq!(args.endpoint, "http://localhost:9000");
        assert!(args.once);
        assert!(!args.watch);
        assert_eq!(args.timeout, 5);
        assert_eq!(args.output, MonitorOutput::Json);

        let cli =
            TestCli::try_parse_from(["bitinf", "monitor", "--watch", "--interval", "7"]).unwrap();
        let TestCommand::Monitor(args) = cli.command;
        assert!(args.watch);
        assert_eq!(args.interval, 7);

        assert!(TestCli::try_parse_from(["bitinf", "monitor", "--once", "--watch"]).is_err());
        assert!(TestCli::try_parse_from([
            "bitinf",
            "monitor",
            "--endpoint",
            "http://example.test:8080"
        ])
        .is_err());
        assert!(TestCli::try_parse_from([
            "bitinf",
            "monitor",
            "--endpoint",
            "https://127.0.0.1:8080"
        ])
        .is_err());
        assert!(TestCli::try_parse_from(["bitinf", "monitor", "--timeout", "0"]).is_err());
        assert!(TestCli::try_parse_from(["bitinf", "monitor", "--interval", "0"]).is_err());
    }

    #[test]
    fn parses_prometheus_service_labels_and_gauges() {
        let text = concat!(
            "# HELP bitinf_service_info Service identity and version.\n",
            "# TYPE bitinf_service_info gauge\n",
            "bitinf_service_info{service=\"bit\\\"inf\",model=\"m1\",version=\"0.1.0\"} 1\n",
            "bitinf_start_time_seconds 100\n",
            "bitinf_uptime_seconds 42\n",
        );
        let parsed = parse_prometheus(text);
        assert_eq!(parsed.service.as_deref(), Some("bit\"inf"));
        assert_eq!(parsed.model.as_deref(), Some("m1"));
        assert_eq!(parsed.version.as_deref(), Some("0.1.0"));
        assert_eq!(parsed.uptime_s, Some(42.0));
        assert_eq!(parsed.start_time, Some(100.0));
    }

    fn status_value() -> Value {
        json!({
            "service": "bitinf",
            "model": "qwen3",
            "version": "0.1.0",
            "started": 100,
            "uptime_s": 42
        })
    }

    fn metrics_json_value() -> Value {
        let gib = 1024.0 * 1024.0 * 1024.0;
        json!({
            "live": {
                "state": "reading",
                "queued": 2,
                "prompt_read": 5,
                "prompt_total": 10
            },
            "engine": {"model": "qwen3", "version": "8.0.0", "max_context": 8192},
            "hardware": {
                "gpu_util": 50.0,
                "gpu_mem_used": 2.0 * gib,
                "gpu_mem_total": 8.0 * gib,
                "gpu_temp": 60.0,
                "gpu_power": 100.0,
                "cpu_pct": 12.0,
                "ram_used": 4.0 * gib,
                "ram_total": 16.0 * gib
            },
            "hardware_static": {
                "gpu_name": "Test GPU",
                "gpu_count": 1,
                "cores": 8,
                "threads": 16
            }
        })
    }

    #[test]
    fn formats_json_metrics_summary_deterministically() {
        let summary = format_monitor_summary(
            "http://127.0.0.1:8080",
            &status_value(),
            &MetricsPayload::Json(metrics_json_value()),
        );
        assert_eq!(
            summary,
            concat!(
                "BitInf monitor  http://127.0.0.1:8080\n",
                "Status (/v1/status):\n",
                "  Service: bitinf\n",
                "  Model: qwen3\n",
                "  Version: 0.1.0\n",
                "  Uptime: 42s\n",
                "Metrics (/metrics):\n",
                "  State: reading | queued 2\n",
                "  Progress: 5 / 10\n",
                "  Engine: model qwen3 version 8.0.0\n",
                "  RAM: 4.0 GiB / 16.0 GiB\n",
                "  GPU: Test GPU x1 | util 50% | VRAM 2.0 GiB / 8.0 GiB | temp 60 C | power 100 W\n",
                "  CPU: load 12% | cores 8 | threads 16\n",
            )
        );
    }

    #[test]
    fn formats_prometheus_metrics_summary_and_unrecognized_json() {
        let metrics = PrometheusMetrics {
            service: Some("bitinf".to_string()),
            model: Some("qwen3".to_string()),
            version: Some("0.1.0".to_string()),
            uptime_s: Some(42.0),
            start_time: Some(100.0),
        };
        let summary = format_monitor_summary(
            "http://127.0.0.1:8080",
            &status_value(),
            &MetricsPayload::Prometheus(metrics),
        );
        assert!(summary.contains("Metrics (/metrics):\n  Format: Prometheus text\n"));
        assert!(summary.contains("  Service: bitinf\n"));
        assert!(summary.contains("  Uptime: 42s\n"));
        assert!(summary.contains("  Start time: 100 (unix seconds)\n"));

        let unknown = format_monitor_summary(
            "http://127.0.0.1:8080",
            &status_value(),
            &MetricsPayload::Json(json!({"other": 1})),
        );
        assert!(unknown.contains("  JSON object (no recognized monitor fields)\n"));
    }

    struct PollMock {
        base_url: String,
        handle: JoinHandle<()>,
    }

    impl PollMock {
        fn start(routes: Vec<(String, String, String, String)>, request_count: usize) -> Self {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let address = listener.local_addr().unwrap();
            let handle = thread::spawn(move || {
                for _ in 0..request_count {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut raw = Vec::new();
                    let mut buffer = [0u8; 1024];
                    loop {
                        match stream.read(&mut buffer) {
                            Ok(0) => break,
                            Ok(read) => {
                                raw.extend_from_slice(&buffer[..read]);
                                if raw.windows(4).any(|window| window == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let text = String::from_utf8_lossy(&raw);
                    let path = text.split_whitespace().nth(1).unwrap_or("");
                    let (status, content_type, body) = routes
                        .iter()
                        .find(|(route, _, _, _)| route == path)
                        .map(|(_, status, content_type, body)| {
                            (status.as_str(), content_type.as_str(), body.as_str())
                        })
                        .unwrap_or(("404 Not Found", "text/plain", "not found"));
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(body.as_bytes());
                    let _ = stream.flush();
                }
            });
            Self {
                base_url: format!("http://{address}"),
                handle,
            }
        }

        fn finish(self) {
            let _ = self.handle.join();
        }
    }

    fn json_route(path: &str, body: &Value) -> (String, String, String, String) {
        (
            path.to_string(),
            "200 OK".to_string(),
            "application/json".to_string(),
            body.to_string(),
        )
    }

    #[test]
    fn one_shot_poll_reads_json_telemetry_from_loopback_mock() {
        let mock = PollMock::start(
            vec![
                json_route("/v1/status", &status_value()),
                json_route("/metrics", &metrics_json_value()),
            ],
            2,
        );
        let endpoint = PollEndpoint::parse(&mock.base_url).unwrap();
        let client = PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(2));
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_once(
            &client,
            &endpoint,
            MonitorOutput::Human,
            &mut stdout,
            &mut stderr,
        );
        mock.finish();
        let stdout = String::from_utf8(stdout).unwrap();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert!(stdout.contains("BitInf monitor  "));
        assert!(stdout.contains("  Service: bitinf\n"));
        assert!(stdout.contains("  GPU: Test GPU x1 | util 50% | VRAM 2.0 GiB / 8.0 GiB"));
        assert!(stdout.contains("  CPU: load 12% | cores 8 | threads 16\n"));
    }

    #[test]
    fn one_shot_poll_renders_prometheus_metrics_from_bitinf_server() {
        let prometheus = concat!(
            "# HELP bitinf_service_info Service identity and version.\n",
            "# TYPE bitinf_service_info gauge\n",
            "bitinf_service_info{service=\"bitinf\",model=\"qwen3\",version=\"0.1.0\"} 1\n",
            "bitinf_start_time_seconds 100\n",
            "bitinf_uptime_seconds 42\n",
        );
        let mock = PollMock::start(
            vec![
                json_route("/v1/status", &status_value()),
                (
                    "/metrics".to_string(),
                    "200 OK".to_string(),
                    "text/plain; version=0.0.4; charset=utf-8".to_string(),
                    prometheus.to_string(),
                ),
            ],
            2,
        );
        let endpoint = PollEndpoint::parse(&mock.base_url).unwrap();
        let client = PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(2));
        let summary = poll_rendered(&client, &endpoint, MonitorOutput::Human).unwrap();
        mock.finish();
        assert!(summary.contains("Metrics (/metrics):\n  Format: Prometheus text\n"));
        assert!(summary.contains("  Service: bitinf\n"));
        assert!(summary.contains("  Uptime: 42s\n"));
    }

    #[test]
    fn json_snapshot_has_deterministic_keys_and_preserves_metric_documents() {
        let endpoint = "http://127.0.0.1:8080";
        let status = status_value();
        let metrics = MetricsPayload::Json(metrics_json_value());
        let first = snapshot_value(endpoint, &status, &metrics).to_string();
        let second = snapshot_value(endpoint, &status, &metrics).to_string();
        assert_eq!(first, second);
        assert!(first.starts_with("{\"endpoint\":\"http://127.0.0.1:8080\""));
        let parsed: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["endpoint"], endpoint);
        assert_eq!(parsed["status"], status_value());
        assert_eq!(parsed["metrics"]["format"], "json");
        assert_eq!(parsed["metrics"]["payload"], metrics_json_value());

        let prometheus = PrometheusMetrics {
            service: Some("bitinf".to_string()),
            model: Some("qwen3".to_string()),
            version: Some("0.1.0".to_string()),
            uptime_s: Some(42.0),
            start_time: Some(100.0),
        };
        let value = snapshot_value(
            endpoint,
            &status_value(),
            &MetricsPayload::Prometheus(prometheus),
        );
        assert_eq!(
            value,
            json!({
                "schema_version": 1,
                "endpoint": endpoint,
                "status": status_value(),
                "metrics": {
                    "format": "prometheus",
                    "payload": {
                        "service": "bitinf",
                        "model": "qwen3",
                        "version": "0.1.0",
                        "uptime_seconds": 42.0,
                        "start_time_seconds": 100.0
                    }
                }
            })
        );
    }

    #[test]
    fn one_shot_poll_emits_structured_json_when_requested() {
        let mock = PollMock::start(
            vec![
                json_route("/v1/status", &status_value()),
                json_route("/metrics", &metrics_json_value()),
            ],
            2,
        );
        let endpoint = PollEndpoint::parse(&mock.base_url).unwrap();
        let client = PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(2));
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_once(
            &client,
            &endpoint,
            MonitorOutput::Json,
            &mut stdout,
            &mut stderr,
        );
        mock.finish();
        let stdout = String::from_utf8(stdout).unwrap();
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
        let parsed: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["status"]["service"], "bitinf");
        assert_eq!(parsed["metrics"]["format"], "json");
        assert_eq!(parsed["metrics"]["payload"]["engine"]["model"], "qwen3");
        assert_eq!(stdout.lines().count(), 1);
    }

    #[test]
    fn one_shot_poll_errors_are_readable_and_nonzero() {
        let mock = PollMock::start(
            vec![
                json_route("/v1/status", &status_value()),
                (
                    "/metrics".to_string(),
                    "503 Service Unavailable".to_string(),
                    "application/json".to_string(),
                    "{}".to_string(),
                ),
            ],
            2,
        );
        let endpoint = PollEndpoint::parse(&mock.base_url).unwrap();
        let client = PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(2));
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_once(
            &client,
            &endpoint,
            MonitorOutput::Human,
            &mut stdout,
            &mut stderr,
        );
        mock.finish();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 6);
        assert!(stdout.is_empty());
        assert!(stderr.contains("bitinf: monitor: telemetry request failed: HTTP 503"));
    }
}
