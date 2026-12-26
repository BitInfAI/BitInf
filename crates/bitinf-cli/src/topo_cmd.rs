//! `bitinf topo`: GPU inventory/topology from the live local probe or a
//! saved hardware/status JSON document.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/topo_cmd.py` (engine program
//! `legacy-topo`, PCIe/peer-to-peer bandwidth measurement). The measuring
//! program itself is not part of this port: this command reports the card
//! inventory the existing probe knows and states that pair links are not
//! measured. It never runs an external program and changes nothing.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::discovery::Platform;
use bitinf_control::probe::probe_hardware;
use bitinf_control::status::{GpuEntry, Hardware};
use clap::Args;
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, load_saved_hardware, CmdError, CmdResult, OutputFormat};

#[derive(Debug, Args)]
#[command(
    about = "Show GPU inventory from this host or a saved hardware report (offline topology; no benchmark)"
)]
#[command(
    after_help = "Not implemented (live engine measurement, exit 5): topology helper pair bandwidth/latency probes, --exe. No files are changed."
)]
pub struct TopoArgs {
    /// Print the topology as JSON (schema_version 1)
    #[arg(long)]
    json: bool,
    /// Output format
    #[arg(long, value_enum)]
    output: Option<OutputFormat>,
    /// Read a saved hardware/status JSON instead of probing this host
    #[arg(long, value_name = "FILE", conflicts_with = "live")]
    input: Option<PathBuf>,
    /// Probe this host (default without --input)
    #[arg(long)]
    live: bool,
    /// Measurement program (not ported; naming one reports it as unsupported)
    #[arg(long, value_name = "PATH")]
    exe: Option<PathBuf>,
    /// Only inventory; no copies or kernels (the offline port always does this)
    #[arg(long)]
    no_measure: bool,
    /// Never enable peer access while measuring (no-op offline)
    #[arg(long)]
    no_p2p: bool,
    /// Probe only these GPU numbers, e.g. 0,1
    #[arg(long, value_name = "LIST")]
    devices: Option<String>,
    /// Seconds allowed for the measured probe (no-op offline)
    #[arg(long, value_name = "SECONDS", default_value_t = 180.0)]
    timeout: f64,
}

fn parse_devices(raw: &str) -> CmdResult<Vec<u32>> {
    let mut devices = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let index: u32 = part
            .parse()
            .map_err(|_| CmdError::input(format!("invalid device number {part:?} in --devices")))?;
        if !devices.contains(&index) {
            devices.push(index);
        }
    }
    if devices.is_empty() {
        return Err(CmdError::input("--devices needs at least one GPU number"));
    }
    Ok(devices)
}

fn device_json(gpu: &GpuEntry) -> Value {
    json!({
        "index": gpu.index,
        "name": gpu.name,
        "backend": gpu.backend,
        "vram_mib": gpu.vram_mib,
        "uuid": gpu.uuid,
        "driver_version": gpu.driver_version,
    })
}

fn human(hardware: &Hardware, source: &str, note: Option<&str>) -> String {
    let mut lines = vec![format!("gpu topology ({source})")];
    if hardware.gpus.is_empty() {
        lines.push("  no GPUs reported".to_string());
    }
    for gpu in &hardware.gpus {
        let vram = gpu
            .vram_mib
            .map(|mib| format!("{mib} MiB"))
            .unwrap_or_else(|| "VRAM unknown".to_string());
        lines.push(format!(
            "  GPU {}  {}  backend {}  {}",
            gpu.index, gpu.name, gpu.backend, vram
        ));
    }
    if let Some(note) = hardware.gpu_note.as_deref() {
        if !note.is_empty() {
            lines.push(format!("  note: {note}"));
        }
    }
    lines.push("links: not measured (topology helper is not ported)".to_string());
    if let Some(note) = note {
        lines.push(format!("note: {note}"));
    }
    lines.join("\n")
}

fn execute(
    _platform: &Platform,
    args: TopoArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = if args.json {
        OutputFormat::Json
    } else {
        args.output.unwrap_or(OutputFormat::Human)
    };
    let result = (|| -> CmdResult<String> {
        if let Some(exe) = &args.exe {
            if fs::metadata(exe).is_ok() {
                return Err(CmdError::data(
                    "the topology measurement program is not ported; this command reports GPU inventory only",
                ));
            }
            return Err(CmdError::data(format!(
                "no topology program at {}; this offline port does not measure links",
                exe.display()
            )));
        }
        let selected = match &args.devices {
            Some(raw) => Some(parse_devices(raw)?),
            None => None,
        };
        let (mut hardware, source) = match &args.input {
            Some(path) => (load_saved_hardware(path)?, "saved-input"),
            None => (probe_hardware(), "live-probe"),
        };
        if let Some(selected) = &selected {
            hardware.gpus.retain(|gpu| selected.contains(&gpu.index));
        }
        hardware.gpus.sort_by_key(|gpu| gpu.index);
        let note = if args.no_p2p {
            Some("--no-p2p accepted; no measurement runs offline")
        } else if args.no_measure {
            Some("inventory only (--no-measure)")
        } else {
            None
        };
        let devices: Vec<Value> = hardware.gpus.iter().map(device_json).collect();
        let payload = json!({
            "schema_version": 1,
            "ok": true,
            "kind": "gpu_topology",
            "source": source,
            "measured": false,
            "devices": devices,
            "links": [],
            "gpu_note": hardware.gpu_note,
            "backend": hardware.backend,
            "note": "inventory only; pair bandwidth/latency measurement (topology helper) is not ported",
            "timeout": args.timeout,
        });
        let text = human(&hardware, source, note);
        match output {
            OutputFormat::Human => Ok(text),
            OutputFormat::Json => serde_json::to_string(&payload)
                .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: TopoArgs) -> ExitCode {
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

    fn args(input: Option<PathBuf>, json: bool) -> TopoArgs {
        TopoArgs {
            json,
            output: None,
            input,
            live: false,
            exe: None,
            no_measure: false,
            no_p2p: false,
            devices: None,
            timeout: 180.0,
        }
    }

    fn run_on(args: TopoArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(&Platform::current(), args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn write_hardware(label: &str, value: Value) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-topo-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let path = root.join("hardware.json");
        fs::write(&path, serde_json::to_string(&value).unwrap()).unwrap();
        path
    }

    #[test]
    fn offline_topology_reads_saved_cards_and_filters_devices() {
        let path = write_hardware(
            "saved",
            json!({"hardware":{"backend":"cuda","gpus":[
                {"index":0,"name":"Card A","vram_mib":8192,"backend":"cuda"},
                {"index":1,"name":"Card B","vram_mib":16384,"backend":"cuda"}]}}),
        );
        let mut parsed = args(Some(path.clone()), true);
        parsed.devices = Some("1".to_string());
        let (code, out, _) = run_on(parsed);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["devices"].as_array().unwrap().len(), 1);
        assert_eq!(value["devices"][0]["index"], 1);
        assert_eq!(value["measured"], false);
        assert_eq!(value["links"], json!([]));
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn exe_is_reported_unsupported() {
        let mut parsed = args(None, true);
        parsed.exe = Some(PathBuf::from("/nonexistent/topo-helper"));
        let (code, out, _) = run_on(parsed);
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
    }

    #[test]
    fn device_list_validates_numbers() {
        let mut parsed = args(None, true);
        parsed.devices = Some("x".to_string());
        let (code, out, _) = run_on(parsed);
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
    }
}
