//! `bitinf status`: render a saved legacy status report through the pure
//! parsers/formatters in `bitinf_control::status`, or probe this host.
//!
//! `--input FILE` normalizes saved doctor/v1-status/metrics JSON or doctor text.
//! Without `--input` (also explicitly with `--live`) the command calls
//! `bitinf_control::probe::probe_hardware()` and emits a real `MachineStatus`.
//! Live readings are best-effort: CPU/RAM/GPU fields a local probe does not
//! return stay absent (`None`), and GPU inventory depends on whichever of `nvidia-smi`,
//! `ioreg`, `lspci`, DRM sysfs, or PowerShell succeeds. The probe collects GPU
//! inventory only; utilization, temperature, power, used VRAM, loaded-model and
//! service readiness are not invented. Nothing is synthesized when a probe
//! fails.

use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::probe::probe_hardware;
use bitinf_control::status::{
    format_status_human, parse_doctor_human, parse_doctor_json, parse_machine_status_json,
    parse_status_human, parse_status_json, DoctorReport, Hardware, MachineStatus, StatusParseError,
};
use clap::{Args, ValueEnum};
use serde_json::Value;

/// Output format for `bitinf status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum StatusOutput {
    Human,
    Json,
}

/// Arguments for `bitinf status`.
#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Read a saved doctor/status/metrics report instead of probing live
    #[arg(long, value_name = "FILE", conflicts_with = "live")]
    input: Option<PathBuf>,
    /// Probe this host's CPU, RAM, and GPU inventory (default without --input)
    #[arg(
        long,
        long_help = "Probe this host's CPU, RAM, and GPU inventory (the default without --input). GPU data is best-effort from the local probe: unavailable readings stay unknown, and GPU utilization, temperature, power, used VRAM, and model/service readiness are not probed."
    )]
    live: bool,
    /// Output format
    #[arg(long, value_enum, default_value_t = StatusOutput::Human)]
    output: StatusOutput,
}

#[derive(Debug)]
enum StatusCommandError {
    ConflictingInputAndLive,
    Read {
        path: PathBuf,
        source: io::Error,
    },
    Parse {
        path: PathBuf,
        source: StatusParseError,
    },
    Encode(StatusParseError),
}

impl fmt::Display for StatusCommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConflictingInputAndLive => {
                f.write_str("use either --input FILE or --live, not both")
            }
            Self::Read { path, source } => {
                write!(
                    f,
                    "could not read status input {}: {source}",
                    path.display()
                )
            }
            Self::Parse { path, source } => {
                write!(
                    f,
                    "could not parse status input {}: {source}",
                    path.display()
                )
            }
            Self::Encode(source) => write!(f, "could not encode normalized status JSON: {source}"),
        }
    }
}

impl std::error::Error for StatusCommandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { source, .. } => Some(source),
            Self::Parse { source, .. } | Self::Encode(source) => Some(source),
            Self::ConflictingInputAndLive => None,
        }
    }
}

fn has_doctor_content(report: &DoctorReport) -> bool {
    !report.components.is_empty() || !report.issues.is_empty() || report.live_gpu_probe.is_some()
}

fn normalize_status_json(text: &str) -> Result<MachineStatus, StatusParseError> {
    let value: Value =
        serde_json::from_str(text).map_err(|error| StatusParseError::Json(error.to_string()))?;
    let object = value
        .as_object()
        .ok_or(StatusParseError::Invalid("JSON object"))?;

    // Keep this command's own JSON output re-readable. `parse_status_json`
    // would otherwise classify a normalized status as metrics because it has
    // a top-level `hardware` object.
    if object.contains_key("hardware") && object.contains_key("readiness") {
        return parse_machine_status_json(text);
    }

    match parse_status_json(text) {
        Ok(document) => Ok(document.machine_status()),
        Err(error) => {
            let looks_like_raw_doctor = ["components", "issues", "live_gpu_probe"]
                .iter()
                .any(|key| object.contains_key(*key));
            if looks_like_raw_doctor {
                parse_doctor_json(text).map(MachineStatus::from)
            } else {
                Err(error)
            }
        }
    }
}

fn normalize_status_text(text: &str) -> Result<MachineStatus, StatusParseError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.trim_start().starts_with('{') {
        return normalize_status_json(text);
    }

    let doctor = parse_doctor_human(text);
    if has_doctor_content(&doctor) {
        return Ok(MachineStatus::from(doctor));
    }

    parse_status_human(text)
}

fn render_status(
    status: &MachineStatus,
    output: StatusOutput,
) -> Result<String, StatusCommandError> {
    match output {
        StatusOutput::Human => Ok(format_status_human(status)),
        StatusOutput::Json => status.to_json_pretty().map_err(StatusCommandError::Encode),
    }
}

fn render_input(path: &Path, output: StatusOutput) -> Result<String, StatusCommandError> {
    let text = fs::read_to_string(path).map_err(|source| StatusCommandError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let status = normalize_status_text(&text).map_err(|source| StatusCommandError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    render_status(&status, output)
}

/// Build a live `MachineStatus` from probed hardware. Merging through
/// `Hardware::merge_from` gives deterministic GPU index ordering while leaving
/// identity and readiness untouched (`None`/unknown) because the local probe
/// does not answer those questions.
fn machine_status_from_hardware(hardware: Hardware) -> MachineStatus {
    let mut status = MachineStatus::default();
    status.hardware.merge_from(&hardware);
    status
}

fn render_hardware(hardware: Hardware, output: StatusOutput) -> Result<String, StatusCommandError> {
    render_status(&machine_status_from_hardware(hardware), output)
}

fn render_command<F>(
    input: Option<&Path>,
    live: bool,
    output: StatusOutput,
    probe: F,
) -> Result<String, StatusCommandError>
where
    F: FnOnce() -> Hardware,
{
    match (input, live) {
        (Some(_), true) => Err(StatusCommandError::ConflictingInputAndLive),
        (Some(path), false) => render_input(path, output),
        (None, _) => render_hardware(probe(), output),
    }
}

fn execute_with_probe<W: Write, E: Write, F>(
    args: StatusArgs,
    stdout: &mut W,
    stderr: &mut E,
    probe: F,
) -> u8
where
    F: FnOnce() -> Hardware,
{
    match render_command(args.input.as_deref(), args.live, args.output, probe) {
        Ok(text) => {
            if let Err(error) = writeln!(stdout, "{text}") {
                let _ = writeln!(stderr, "bitinf: could not write status output: {error}");
                return 2;
            }
            0
        }
        Err(error) => {
            let _ = writeln!(stderr, "bitinf: {error}");
            2
        }
    }
}

fn execute<W: Write, E: Write>(args: StatusArgs, stdout: &mut W, stderr: &mut E) -> u8 {
    execute_with_probe(args, stdout, stderr, probe_hardware)
}

/// Run `bitinf status`, returning exit code 0 on success and 2 on any input,
/// probe, or rendering failure.
pub fn run(args: StatusArgs) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute(args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bitinf_control::status::{CpuInfo, GpuEntry, MemoryInfo};
    use clap::{Parser, Subcommand};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(contents: &str) -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("bitinf-status-{}-{id}.txt", process::id()));
            fs::write(&path, contents).expect("write temp status fixture");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    const DOCTOR_JSON: &str = r#"{
      "schema_version": 1,
      "ok": true,
      "report": {
        "schema_version": 1,
        "profile": "fixture",
        "backend": "CUDA",
        "ok": true,
        "components": [
          {"name": "engine", "status": "ok", "required": true, "version": "8.0.0"}
        ],
        "issues": [
          {"code": "LOCAL_BUILD", "severity": "info", "message": "fixture engine"}
        ],
        "live_gpu_probe": {
          "status": "ok",
          "selected_indices": [0],
          "cards": [
            {"index": 0, "name": "NVIDIA RTX 6000", "memory_mib": 49140, "uuid": "GPU-0", "driver_version": "580.95"}
          ]
        }
      }
    }"#;

    const V1_STATUS_JSON: &str = r#"{
      "service": "engine-service",
      "model": "qwen3-30b",
      "loaded": true,
      "engine": "8.0.0",
      "uptime_s": 42,
      "vision": {"enabled": true, "available": false},
      "machine": {
        "gpu": {"name": "NVIDIA RTX 6000", "used_mib": 1024, "total_mib": 49140, "util_pct": 37.5, "temp_c": 61, "power_w": 250.5},
        "ram": {"used_gib": 8.5, "total_gib": 32.0}
      }
    }"#;

    const METRICS_JSON: &str = r#"{
      "backend": "rocm",
      "engine": {"model": "qwen3-30b", "version": "8.0.0"},
      "hardware": {
        "ram_used": 9126805504,
        "ram_total": 34359738368,
        "gpus": [
          {"index": 1, "name": "Radeon X", "mem_used": 536870912, "mem_total": 17179869184, "util": 10, "temp": 50, "power": 100},
          {"index": 0, "name": "Radeon Y", "mem_used": 1073741824, "mem_total": 25769803776, "util": 20, "temp": 60, "power": 110}
        ]
      },
      "hardware_static": {
        "cpu_name": "AMD EPYC",
        "cores": 8,
        "threads": 16,
        "gpu_count": 2,
        "gpu_name": "two cards are not synthesized from this aggregate"
      }
    }"#;

    const DOCTOR_HUMAN: &str = "\
            ok  engine  /opt/engine/engine
error: COMPONENT_MISSING: required component unavailable
Live GPU probe: ok
  GPU 0: NVIDIA RTX 6000 | 49140 MiB | driver 580.95 | GPU-test-0
";

    /// Probe-shaped hardware: inventory fields are present, live readings are
    /// intentionally absent, GPU order is unsorted, and RAM has no used value.
    fn injected_hardware() -> Hardware {
        Hardware {
            backend: Some("cuda".to_string()),
            gpus: vec![
                GpuEntry {
                    index: 1,
                    name: "NVIDIA RTX 6000".to_string(),
                    vram_mib: Some(49140),
                    backend: "cuda".to_string(),
                    uuid: Some("GPU-1".to_string()),
                    driver_version: Some("580.95".to_string()),
                    ..GpuEntry::default()
                },
                GpuEntry {
                    index: 0,
                    name: "NVIDIA GB10".to_string(),
                    vram_mib: None,
                    backend: "cuda".to_string(),
                    ..GpuEntry::default()
                },
            ],
            cpu: CpuInfo {
                name: Some("AMD Ryzen 9 7950X".to_string()),
                cores: Some(16),
                threads: Some(32),
                sockets: Some(1),
                numa_nodes: Some(1),
            },
            ram: MemoryInfo {
                used_bytes: None,
                total_bytes: Some(32 * (1u64 << 30)),
            },
            gpu_note: None,
        }
    }

    fn run_status_with_probe<F>(
        input: Option<&Path>,
        live: bool,
        output: StatusOutput,
        probe: F,
    ) -> (u8, String, String)
    where
        F: FnOnce() -> Hardware,
    {
        let args = StatusArgs {
            input: input.map(Path::to_path_buf),
            live,
            output,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_probe(args, &mut stdout, &mut stderr, probe);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    fn run_status(input: Option<&Path>, output: StatusOutput) -> (u8, String, String) {
        run_status_with_probe(input, false, output, Hardware::default)
    }

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        command: TestCommand,
    }

    #[derive(Subcommand)]
    enum TestCommand {
        Status(StatusArgs),
    }

    #[test]
    fn parses_status_flags_like_the_root_cli() {
        let cli = TestCli::try_parse_from([
            "bitinf",
            "status",
            "--input",
            "saved.json",
            "--output",
            "json",
        ])
        .unwrap();
        let TestCommand::Status(args) = cli.command;
        assert_eq!(args.input.as_deref(), Some(Path::new("saved.json")));
        assert!(!args.live);
        assert_eq!(args.output, StatusOutput::Json);

        let live = TestCli::try_parse_from(["bitinf", "status", "--live"]).unwrap();
        let TestCommand::Status(args) = live.command;
        assert_eq!(args.input, None);
        assert!(args.live);
        assert_eq!(args.output, StatusOutput::Human);

        let defaults = TestCli::try_parse_from(["bitinf", "status"]).unwrap();
        let TestCommand::Status(args) = defaults.command;
        assert_eq!(args.input, None);
        assert!(!args.live);
        assert_eq!(args.output, StatusOutput::Human);

        assert!(
            TestCli::try_parse_from(["bitinf", "status", "--input", "saved.json", "--live"])
                .is_err()
        );
    }

    #[test]
    fn doctor_json_is_normalized_in_human_and_json_output() {
        let temp = TempFile::new(DOCTOR_JSON);
        let (code, human, stderr) = run_status(Some(temp.path()), StatusOutput::Human);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            human,
            concat!(
                "Backend: cuda\n",
                "Loaded: unknown\n",
                "Ready: yes\n",
                "Engine ready: yes\n",
                "GPU ready: yes\n",
                "Vision ready: unknown\n",
                "GPU 0: NVIDIA RTX 6000 | 49140 MiB | backend cuda | driver 580.95 | uuid GPU-0\n",
            )
        );

        let (code, json, stderr) = run_status(Some(temp.path()), StatusOutput::Json);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(status.hardware.backend.as_deref(), Some("cuda"));
        assert_eq!(status.hardware.gpus.len(), 1);
        assert_eq!(status.hardware.gpus[0].vram_mib, Some(49140));
        assert_eq!(status.hardware.gpus[0].backend, "cuda");
        assert_eq!(status.readiness.ok, Some(true));
        assert_eq!(status.readiness.engine_ready, Some(true));
        assert_eq!(status.readiness.gpu_ready, Some(true));
        assert_eq!(status.readiness.model_loaded, None);
    }

    #[test]
    fn v1_status_and_metrics_json_are_normalized() {
        let v1 = TempFile::new(V1_STATUS_JSON);
        let (code, json, stderr) = run_status(Some(v1.path()), StatusOutput::Json);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(status.service.as_deref(), Some("engine-service"));
        assert_eq!(status.model.as_deref(), Some("qwen3-30b"));
        assert_eq!(status.engine.as_deref(), Some("8.0.0"));
        assert_eq!(status.uptime_s, Some(42));
        assert_eq!(status.readiness.model_loaded, Some(true));
        assert_eq!(status.readiness.vision_ready, Some(false));
        assert_eq!(status.hardware.ram.used_bytes, Some(9_126_805_504));
        assert_eq!(status.hardware.ram.total_bytes, Some(34_359_738_368));

        let metrics = TempFile::new(METRICS_JSON);
        let (code, human, stderr) = run_status(Some(metrics.path()), StatusOutput::Human);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(human.contains("Model: qwen3-30b"));
        assert!(human.contains("Backend: hip"));
        assert!(human.contains("GPU 0: Radeon Y | 24576 MiB | backend hip | used 1024 MiB"));
        assert!(human.contains("GPU 1: Radeon X | 16384 MiB | backend hip | used 512 MiB"));
        assert!(human.contains("CPU: AMD EPYC | cores 8 | threads 16"));
        assert!(human.contains("RAM: 8.5 / 32.0 GiB"));
    }

    #[test]
    fn human_doctor_text_is_normalized() {
        let temp = TempFile::new(DOCTOR_HUMAN);
        let (code, json, stderr) = run_status(Some(temp.path()), StatusOutput::Json);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(status.readiness.ok, Some(false));
        assert_eq!(status.readiness.engine_ready, Some(true));
        assert_eq!(status.readiness.gpu_ready, Some(true));
        assert_eq!(status.hardware.gpus.len(), 1);
        assert_eq!(status.hardware.gpus[0].backend, "unknown");
        assert_eq!(status.hardware.gpus[0].uuid.as_deref(), Some("GPU-test-0"));

        let (code, human, stderr) = run_status(Some(temp.path()), StatusOutput::Human);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(human.contains("Ready: no"));
        assert!(human.contains("Engine ready: yes"));
        assert!(human.contains("GPU ready: yes"));
    }

    #[test]
    fn raw_doctor_and_normalized_json_round_trip() {
        let raw = TempFile::new(
            r#"{"ok": true, "backend": "cpu", "components": [{"name": "engine", "status": "ok"}], "issues": []}"#,
        );
        let (code, json, stderr) = run_status(Some(raw.path()), StatusOutput::Json);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(status.hardware.backend.as_deref(), Some("cpu"));
        assert_eq!(status.readiness.ok, Some(true));
        assert_eq!(status.readiness.engine_ready, Some(true));

        let normalized = TempFile::new(&json);
        let (code, human, stderr) = run_status(Some(normalized.path()), StatusOutput::Human);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(human.contains("Backend: cpu"));
        assert!(human.contains("Ready: yes"));
        assert!(human.contains("Engine ready: yes"));
    }

    #[test]
    fn canonical_human_status_is_accepted() {
        let temp = TempFile::new(&format!(
            "Service: {}\nLoaded: yes\nGPU ready: no\n",
            crate::a5_common::legacy_name()
        ));
        let (code, json, stderr) = run_status(Some(temp.path()), StatusOutput::Json);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(
            status.service.as_deref(),
            Some(crate::a5_common::legacy_name())
        );
        assert_eq!(status.readiness.model_loaded, Some(true));
        assert_eq!(status.readiness.gpu_ready, Some(false));
    }

    const LIVE_HUMAN: &str = concat!(
        "Backend: cuda\n",
        "Loaded: unknown\n",
        "Ready: unknown\n",
        "Engine ready: unknown\n",
        "GPU ready: unknown\n",
        "Vision ready: unknown\n",
        "GPU 0: NVIDIA GB10 | unified memory | backend cuda\n",
        "GPU 1: NVIDIA RTX 6000 | 49140 MiB | backend cuda | driver 580.95 | uuid GPU-1\n",
        "CPU: AMD Ryzen 9 7950X | cores 16 | threads 32 | sockets 1 | numa_nodes 1\n",
        "RAM: ? / 32.0 GiB\n",
    );

    #[test]
    fn injected_hardware_merge_sorts_gpus_and_keeps_unknown_readiness() {
        let status = machine_status_from_hardware(injected_hardware());

        assert_eq!(status.schema_version, 1);
        assert_eq!(status.service, None);
        assert_eq!(status.model, None);
        assert_eq!(status.engine, None);
        assert_eq!(status.uptime_s, None);
        assert_eq!(status.readiness, Default::default());
        assert_eq!(status.hardware.backend.as_deref(), Some("cuda"));
        let indexes: Vec<u32> = status.hardware.gpus.iter().map(|gpu| gpu.index).collect();
        assert_eq!(indexes, vec![0, 1]);
        assert_eq!(status.hardware.gpus[0].name, "NVIDIA GB10");
        assert_eq!(status.hardware.gpus[0].vram_mib, None);
        assert_eq!(status.hardware.gpus[1].name, "NVIDIA RTX 6000");
        assert_eq!(status.hardware.gpus[1].vram_mib, Some(49140));
        assert_eq!(
            status.hardware.gpus[1].driver_version.as_deref(),
            Some("580.95")
        );
        assert!(status.hardware.gpus.iter().all(|gpu| {
            gpu.used_mib.is_none()
                && gpu.util_pct.is_none()
                && gpu.temp_c.is_none()
                && gpu.power_w.is_none()
        }));
        assert_eq!(
            status.hardware.cpu.name.as_deref(),
            Some("AMD Ryzen 9 7950X")
        );
        assert_eq!(status.hardware.cpu.cores, Some(16));
        assert_eq!(status.hardware.cpu.threads, Some(32));
        assert_eq!(status.hardware.ram.used_bytes, None);
        assert_eq!(status.hardware.ram.total_bytes, Some(32 * (1u64 << 30)));
    }

    #[test]
    fn injected_hardware_renders_human_and_json() {
        let (code, human, stderr) =
            run_status_with_probe(None, true, StatusOutput::Human, injected_hardware);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert_eq!(human, LIVE_HUMAN);

        let (code, json, stderr) =
            run_status_with_probe(None, true, StatusOutput::Json, injected_hardware);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert_eq!(
            parse_machine_status_json(&json).unwrap(),
            machine_status_from_hardware(injected_hardware())
        );
        assert!(!json.contains("\"service\""));
        assert!(!json.contains("\"model\""));
        assert!(json.contains("\"readiness\": {}"));
        assert!(json.contains("\"vram_mib\": null"));
        assert!(!json.contains("\"used_mib\""));
        assert!(!json.contains("\"util_pct\""));
        assert!(!json.contains("\"temp_c\""));
        assert!(!json.contains("\"power_w\""));
    }

    #[test]
    fn missing_input_defaults_to_live_probe() {
        let (code, human, stderr) =
            run_status_with_probe(None, false, StatusOutput::Human, injected_hardware);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert_eq!(human, LIVE_HUMAN);
    }

    #[test]
    fn empty_probe_hardware_has_no_invented_readings() {
        let expected = concat!(
            "Loaded: unknown\n",
            "Ready: unknown\n",
            "Engine ready: unknown\n",
            "GPU ready: unknown\n",
            "Vision ready: unknown\n",
        );
        let (code, human, stderr) =
            run_status_with_probe(None, false, StatusOutput::Human, Hardware::default);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert_eq!(human, expected);

        let (code, json, stderr) =
            run_status_with_probe(None, false, StatusOutput::Json, Hardware::default);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            parse_machine_status_json(&json).unwrap(),
            MachineStatus::default()
        );
    }

    #[test]
    fn live_with_input_is_rejected_without_probing() {
        let temp = TempFile::new("Service: fixture\n");
        let (code, stdout, stderr) =
            run_status_with_probe(Some(temp.path()), true, StatusOutput::Human, || {
                panic!("probe must not run when --input is also set")
            });
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("use either --input FILE or --live, not both"));
    }

    #[test]
    #[ignore = "probes the live host hardware"]
    fn live_host_probe_smoke() {
        let (code, human, stderr) =
            run_status_with_probe(None, true, StatusOutput::Human, probe_hardware);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert!(human.contains("Loaded: unknown"));
        assert!(human.contains("Ready: unknown"));

        let (code, json, stderr) =
            run_status_with_probe(None, true, StatusOutput::Json, probe_hardware);
        assert_eq!(code, 0, "stderr: {stderr}");
        let status = parse_machine_status_json(&json).unwrap();
        assert_eq!(status.service, None);
        assert_eq!(status.readiness, Default::default());
    }

    #[test]
    fn missing_unparseable_and_unknown_files_exit_two() {
        let absent = TempFile::new("");
        let absent_path = absent.path().to_path_buf();
        drop(absent);
        let (code, stdout, stderr) = run_status(Some(&absent_path), StatusOutput::Human);
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("could not read status input"));
        assert!(stderr.contains(&absent_path.display().to_string()));

        let invalid_json = TempFile::new("{not json");
        let (code, stdout, stderr) = run_status(Some(invalid_json.path()), StatusOutput::Human);
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("could not parse status input"));
        assert!(stderr.contains("invalid status JSON"));

        let unknown = TempFile::new("hello world\n");
        let (code, stdout, stderr) = run_status(Some(unknown.path()), StatusOutput::Json);
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("could not parse status input"));
    }
}
