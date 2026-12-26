//! Best-effort live hardware probes.
//!
//! This slice ports the read-only hardware discovery behind Upstream's
//! `terminal/control/doctor.py` (`_nvidia_cards`) and
//! `terminal/serve/telemetry.py` (`_cpu_topology`, `_cpu_name`, RAM and GPU
//! naming) into Rust. Every probe is read-only, bounded by a timeout and an
//! output-size limit, and treats a missing tool, failed command or malformed
//! output as "unknown". No value is synthesized when a reading is unavailable.
//!
//! `nvidia-smi` is the primary GPU source on every platform. When it is absent
//! or fails, platform fallbacks look at macOS's `ioreg` IOAccelerator registry,
//! Linux's `lspci`/DRM sysfs, and Windows' `Win32_VideoController` list.
//!
//! The text parsers are public and pure so tests can feed deterministic fixture
//! output without touching the host.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use crate::status::{CpuInfo, GpuEntry, Hardware, MemoryInfo, MAX_CARDS};

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const IOREG_TIMEOUT: Duration = Duration::from_secs(10);
const POWERSHELL_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_PROBE_OUTPUT: usize = 64 * 1024;
const MAX_SYSCTL_OUTPUT: usize = 16 * 1024;
const MAX_LIST_OUTPUT: usize = 1024 * 1024;
const MAX_IOREG_OUTPUT: usize = 4 * 1024 * 1024;
const MAX_NAME_CHARS: usize = 128;
const MAX_DRIVER_CHARS: usize = 64;
const MAX_UUID_CHARS: usize = 128;
const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;

const WINDOWS_CPU_SCRIPT: &str = r#"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-CimInstance Win32_Processor | ForEach-Object { "$($_.Name)|$($_.NumberOfCores)|$($_.NumberOfLogicalProcessors)" }"#;
const WINDOWS_MEMORY_SCRIPT: &str = r#"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $os = Get-CimInstance Win32_OperatingSystem; "$($os.TotalVisibleMemorySize)|$($os.FreePhysicalMemory)""#;
const WINDOWS_GPU_SCRIPT: &str = r#"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name)|$($_.PNPDeviceID)|$($_.DriverVersion)" }"#;

/// Probe CPU name and count information from the live host.
///
/// Missing fields stay `None`. Linux reads `/proc/cpuinfo`; macOS uses
/// `sysctl`; Windows uses one bounded PowerShell query. Other platforms only
/// report the logical CPU count when the standard library can provide it.
pub fn probe_cpu() -> CpuInfo {
    probe_cpu_on(current_platform(), &SystemRunner)
}

/// Probe RAM from the live host.
///
/// Linux reads `/proc/meminfo`, macOS reads `sysctl hw.memsize`, and Windows
/// asks `Win32_OperatingSystem`. Missing fields stay `None`.
pub fn probe_ram() -> MemoryInfo {
    probe_ram_on(current_platform(), &SystemRunner)
}

/// Probe GPUs from the live host.
///
/// `nvidia-smi` is tried first. Platform fallbacks are then used to fill in
/// non-NVIDIA or missing-driver cards. An empty vector means no probe produced
/// a card; no placeholder entry is added.
pub fn probe_gpus() -> Vec<GpuEntry> {
    probe_gpus_on(current_platform(), &SystemRunner)
}

/// Run all live hardware probes and return the normalized status hardware
/// structure.
///
/// `backend` is set only when every detected card reports the same known
/// backend; a CPU-only or mixed-vendor result leaves it `None`.
pub fn probe_hardware() -> Hardware {
    let platform = current_platform();
    let runner = SystemRunner;
    let cpu = probe_cpu_on(platform, &runner);
    let ram = probe_ram_on(platform, &runner);
    let gpus = probe_gpus_on(platform, &runner);
    let backend = common_backend(&gpus);
    Hardware {
        backend,
        gpus,
        cpu,
        ram,
        gpu_note: None,
    }
}

// All variants are compiled on every target so platform branches stay testable.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Platform {
    Linux,
    MacOs,
    Windows,
    Other,
}

fn current_platform() -> Platform {
    #[cfg(target_os = "linux")]
    {
        Platform::Linux
    }
    #[cfg(target_os = "macos")]
    {
        Platform::MacOs
    }
    #[cfg(target_os = "windows")]
    {
        Platform::Windows
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Platform::Other
    }
}

trait CommandRunner {
    fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
        max_output: usize,
    ) -> Option<String>;
}

struct SystemRunner;

impl CommandRunner for SystemRunner {
    fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
        max_output: usize,
    ) -> Option<String> {
        run_command(program, args, timeout, max_output)
    }
}

enum Capture {
    Output(Vec<u8>),
    TooLarge,
}

fn run_command(
    program: &str,
    args: &[&str],
    timeout: Duration,
    max_output: usize,
) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut output = Vec::new();
        let mut buffer = [0u8; 8192];
        loop {
            match stdout.read(&mut buffer) {
                Ok(0) => {
                    let _ = tx.send(Capture::Output(output));
                    return;
                }
                Ok(count) => {
                    if output.len().saturating_add(count) > max_output {
                        let _ = tx.send(Capture::TooLarge);
                        return;
                    }
                    output.extend_from_slice(&buffer[..count]);
                }
                Err(_) => {
                    let _ = tx.send(Capture::TooLarge);
                    return;
                }
            }
        }
    });

    let deadline = Instant::now() + timeout;
    let mut output = None;
    let mut reader_done = false;
    loop {
        if !reader_done {
            match rx.try_recv() {
                Ok(Capture::Output(bytes)) => {
                    output = Some(bytes);
                    reader_done = true;
                }
                Ok(Capture::TooLarge) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    reader_done = true;
                }
            }
        }

        let status = match child.try_wait() {
            Ok(status) => status,
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        };
        if let Some(status) = status {
            if !reader_done {
                let remaining = deadline.saturating_duration_since(Instant::now());
                match rx.recv_timeout(remaining) {
                    Ok(Capture::Output(bytes)) => {
                        output = Some(bytes);
                    }
                    Ok(Capture::TooLarge) | Err(_) => return None,
                }
            }
            if !status.success() {
                return None;
            }
            return output.map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
        }

        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

fn clean_text(value: &str, limit: usize) -> Option<String> {
    let cleaned: String = value
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    let limited: String = trimmed.chars().take(limit).collect();
    let limited = limited.trim();
    (!limited.is_empty()).then(|| limited.to_string())
}

fn parse_digits_u64(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn parse_positive_u64(text: &str) -> Option<u64> {
    parse_digits_u64(text).filter(|value| *value > 0)
}

fn parse_positive_u32(text: &str) -> Option<u32> {
    u32::try_from(parse_positive_u64(text)?).ok()
}

fn parse_hex_u32(text: &str) -> Option<u32> {
    let trimmed = text.trim();
    let digits = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(digits, 16).ok()
}

/// Parse a positive decimal value from `sysctl -n` output.
pub fn parse_sysctl_u64(text: &str) -> Option<u64> {
    parse_positive_u64(text)
}

/// Parse a one-line CPU brand/name (from `sysctl` or PowerShell).
pub fn parse_cpu_model_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .and_then(|line| clean_text(line, MAX_NAME_CHARS))
}

fn available_threads() -> Option<u32> {
    u32::try_from(std::thread::available_parallelism().ok()?.get())
        .ok()
        .filter(|count| *count > 0)
}

/// Parse Linux `/proc/cpuinfo` text.
///
/// Counts logical CPUs and unique `(physical id, core id)` pairs; when core
/// ids are unavailable, the per-package `cpu cores` value is used with the
/// observed socket count. Unknown fields remain `None`.
pub fn parse_proc_cpuinfo(text: &str) -> CpuInfo {
    let mut cpu = CpuInfo::default();
    let mut threads = 0usize;
    let mut sockets = BTreeSet::new();
    let mut cores = BTreeSet::new();
    let mut cores_per_package = None;
    let mut block = Vec::new();

    for line in text.lines().chain(std::iter::once("")) {
        if !line.trim().is_empty() {
            block.push(line);
            continue;
        }
        if block.is_empty() {
            continue;
        }

        let mut has_processor = false;
        let mut model_name = None;
        let mut hardware = None;
        let mut model = None;
        let mut processor_name = None;
        let mut physical_id = None;
        let mut core_id = None;

        for line in &block {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let key = key.trim();
            let value = value.trim();
            match key {
                "processor" => has_processor = true,
                "model name" => {
                    if model_name.is_none() {
                        model_name = clean_text(value, MAX_NAME_CHARS);
                    }
                }
                "Hardware" => {
                    if hardware.is_none() {
                        hardware = clean_text(value, MAX_NAME_CHARS);
                    }
                }
                "Model" => {
                    if model.is_none() {
                        model = clean_text(value, MAX_NAME_CHARS);
                    }
                }
                "Processor" => {
                    if processor_name.is_none() {
                        processor_name = clean_text(value, MAX_NAME_CHARS);
                    }
                }
                "physical id" => physical_id = clean_text(value, 64),
                "core id" => core_id = clean_text(value, 64),
                "cpu cores" if cores_per_package.is_none() => {
                    cores_per_package = parse_positive_u32(value);
                }
                _ => {}
            }
        }

        if has_processor {
            threads = threads.saturating_add(1);
        }
        if let Some(physical) = physical_id {
            sockets.insert(physical.clone());
            if let Some(core) = core_id {
                cores.insert((Some(physical), core));
            }
        } else if let Some(core) = core_id {
            cores.insert((None, core));
        }
        if cpu.name.is_none() {
            cpu.name = model_name.or(hardware).or(model).or(processor_name);
        }
        block.clear();
    }

    cpu.threads = u32::try_from(threads).ok().filter(|count| *count > 0);
    cpu.sockets = u32::try_from(sockets.len()).ok().filter(|count| *count > 0);
    cpu.cores = u32::try_from(cores.len())
        .ok()
        .filter(|count| *count > 0)
        .or_else(|| {
            cores_per_package
                .map(|per_package| per_package.saturating_mul(cpu.sockets.unwrap_or(1)))
                .filter(|count| *count > 0)
        });
    cpu
}

/// Parse Linux `/proc/meminfo` text into byte-denominated memory usage.
///
/// `used` is `MemTotal - MemAvailable`; it stays `None` when either side is
/// missing or inconsistent. `total` stays `None` when `MemTotal` is missing.
pub fn parse_proc_meminfo(text: &str) -> MemoryInfo {
    let mut total_kib = None;
    let mut available_kib = None;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        if key != "MemTotal" && key != "MemAvailable" {
            continue;
        }
        let mut fields = rest.split_whitespace();
        let Some(number) = fields.next() else {
            continue;
        };
        let Some(value) = parse_digits_u64(number) else {
            continue;
        };
        if let Some(unit) = fields.next() {
            if !unit.eq_ignore_ascii_case("kB") {
                continue;
            }
        }
        if key == "MemTotal" {
            if value > 0 && total_kib.is_none() {
                total_kib = Some(value);
            }
        } else if available_kib.is_none() {
            available_kib = Some(value);
        }
    }

    let total = total_kib.and_then(|kib| kib.checked_mul(KIB));
    let available = available_kib.and_then(|kib| kib.checked_mul(KIB));
    let used = match (total, available) {
        (Some(total), Some(available)) if available <= total => Some(total - available),
        _ => None,
    };
    MemoryInfo {
        used_bytes: used,
        total_bytes: total,
    }
}

fn count_numa_nodes(root: &Path) -> Option<u32> {
    let mut count = 0u32;
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix("node") else {
            continue;
        };
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            count = count.saturating_add(1);
        }
    }
    (count > 0).then_some(count)
}

fn probe_cpu_on(platform: Platform, runner: &dyn CommandRunner) -> CpuInfo {
    match platform {
        Platform::MacOs => probe_macos_cpu(runner),
        Platform::Linux => probe_linux_cpu(),
        Platform::Windows => probe_windows_cpu(runner),
        Platform::Other => CpuInfo {
            threads: available_threads(),
            ..CpuInfo::default()
        },
    }
}

fn probe_macos_cpu(runner: &dyn CommandRunner) -> CpuInfo {
    let mut cpu = CpuInfo::default();
    if let Some(text) = runner.run(
        "sysctl",
        &["-n", "machdep.cpu.brand_string"],
        PROBE_TIMEOUT,
        MAX_SYSCTL_OUTPUT,
    ) {
        cpu.name = parse_cpu_model_line(&text);
    }
    if let Some(text) = runner.run(
        "sysctl",
        &["-n", "hw.logicalcpu", "hw.physicalcpu", "hw.packages"],
        PROBE_TIMEOUT,
        MAX_SYSCTL_OUTPUT,
    ) {
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let threads = lines.next().and_then(parse_positive_u32);
        let cores = lines.next().and_then(parse_positive_u32);
        let sockets = lines.next().and_then(parse_positive_u32);
        cpu.threads = threads;
        cpu.cores = cores;
        cpu.sockets = sockets;
    }
    if cpu.threads.is_none() {
        cpu.threads = available_threads();
    }
    cpu
}

fn probe_linux_cpu() -> CpuInfo {
    let mut cpu = std::fs::read_to_string("/proc/cpuinfo")
        .map(|text| parse_proc_cpuinfo(&text))
        .unwrap_or_default();
    if cpu.threads.is_none() {
        cpu.threads = available_threads();
    }
    cpu.numa_nodes = count_numa_nodes(Path::new("/sys/devices/system/node"));
    cpu
}

fn parse_windows_cpu(text: &str) -> CpuInfo {
    let mut cpu = CpuInfo::default();
    let mut cores = 0u64;
    let mut threads = 0u64;
    let mut sockets = 0u32;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.rsplitn(3, '|');
        let logical = parts.next().and_then(parse_positive_u32);
        let physical = parts.next().and_then(parse_positive_u32);
        let Some(name_raw) = parts.next() else {
            continue;
        };
        let Some(name) = clean_text(name_raw, MAX_NAME_CHARS) else {
            continue;
        };
        if let Some(physical) = physical {
            cores = cores.saturating_add(u64::from(physical));
            sockets = sockets.saturating_add(1);
        }
        if let Some(logical) = logical {
            threads = threads.saturating_add(u64::from(logical));
        }
        if cpu.name.is_none() {
            cpu.name = Some(name);
        }
    }
    cpu.cores = u32::try_from(cores).ok().filter(|count| *count > 0);
    cpu.threads = u32::try_from(threads).ok().filter(|count| *count > 0);
    cpu.sockets = (sockets > 0).then_some(sockets);
    cpu
}

fn probe_windows_cpu(runner: &dyn CommandRunner) -> CpuInfo {
    let args = [
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        WINDOWS_CPU_SCRIPT,
    ];
    let mut cpu = runner
        .run("powershell", &args, POWERSHELL_TIMEOUT, MAX_LIST_OUTPUT)
        .map(|text| parse_windows_cpu(&text))
        .unwrap_or_default();
    if cpu.name.is_none() {
        cpu.name = std::env::var("PROCESSOR_IDENTIFIER")
            .ok()
            .and_then(|value| clean_text(&value, MAX_NAME_CHARS));
    }
    if cpu.threads.is_none() {
        cpu.threads = available_threads();
    }
    cpu
}

fn probe_ram_on(platform: Platform, runner: &dyn CommandRunner) -> MemoryInfo {
    match platform {
        Platform::MacOs => probe_macos_ram(runner),
        Platform::Linux => std::fs::read_to_string("/proc/meminfo")
            .map(|text| parse_proc_meminfo(&text))
            .unwrap_or_default(),
        Platform::Windows => probe_windows_ram(runner),
        Platform::Other => MemoryInfo::default(),
    }
}

fn probe_macos_ram(runner: &dyn CommandRunner) -> MemoryInfo {
    let total = runner
        .run(
            "sysctl",
            &["-n", "hw.memsize"],
            PROBE_TIMEOUT,
            MAX_SYSCTL_OUTPUT,
        )
        .and_then(|text| parse_positive_u64(&text));
    MemoryInfo {
        used_bytes: None,
        total_bytes: total,
    }
}

fn parse_windows_memory(text: &str) -> MemoryInfo {
    let Some(line) = text.lines().map(str::trim).find(|line| !line.is_empty()) else {
        return MemoryInfo::default();
    };
    let Some((total_raw, free_raw)) = line.split_once('|') else {
        return MemoryInfo::default();
    };
    let Some(total_kib) = parse_positive_u64(total_raw) else {
        return MemoryInfo::default();
    };
    let Some(total_bytes) = total_kib.checked_mul(KIB) else {
        return MemoryInfo::default();
    };
    let used_bytes = parse_digits_u64(free_raw)
        .and_then(|free_kib| free_kib.checked_mul(KIB))
        .filter(|free_bytes| *free_bytes <= total_bytes)
        .map(|free_bytes| total_bytes - free_bytes);
    MemoryInfo {
        used_bytes,
        total_bytes: Some(total_bytes),
    }
}

fn probe_windows_ram(runner: &dyn CommandRunner) -> MemoryInfo {
    let args = [
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        WINDOWS_MEMORY_SCRIPT,
    ];
    runner
        .run("powershell", &args, POWERSHELL_TIMEOUT, MAX_LIST_OUTPUT)
        .map(|text| parse_windows_memory(&text))
        .unwrap_or_default()
}

fn common_backend(gpus: &[GpuEntry]) -> Option<String> {
    let first = gpus.first()?;
    if first.backend == "unknown" || gpus.iter().any(|gpu| gpu.backend != first.backend) {
        return None;
    }
    Some(first.backend.clone())
}

fn backend_for_vendor(vendor: u32) -> &'static str {
    match vendor {
        0x10de => "cuda",
        0x1002 => "hip",
        0x8086 => "sycl",
        0x106b => "metal",
        _ => "unknown",
    }
}

fn vendor_label(vendor: u32) -> &'static str {
    match vendor {
        0x10de => "NVIDIA",
        0x1002 => "AMD",
        0x8086 => "Intel",
        0x106b => "Apple",
        0x1af4 => "Virtio",
        0x15ad => "VMware",
        _ => "Unknown",
    }
}

fn backend_for_name(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("quadro")
        || lower.contains("tesla")
    {
        Some("cuda")
    } else if lower.contains("amd")
        || lower.contains("radeon")
        || lower.contains("advanced micro devices")
        || lower.contains("instinct")
    {
        Some("hip")
    } else if lower.contains("intel")
        || lower.contains("arc ")
        || lower.contains("iris")
        || lower.contains("uhd graphics")
        || lower.contains("hd graphics")
    {
        Some("sycl")
    } else if lower.contains("apple") || lower.contains("agx") || lower.contains("metal") {
        Some("metal")
    } else {
        None
    }
}

fn pnp_vendor(text: &str) -> Option<u32> {
    let upper = text.to_ascii_uppercase();
    let start = upper.find("VEN_")? + 4;
    let hex = upper.get(start..start + 4)?;
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

fn bytes_to_mib(bytes: u64) -> Option<u64> {
    let mib = bytes.checked_add(MIB - 1)? / MIB;
    (mib > 0).then_some(mib)
}

fn probe_gpus_on(platform: Platform, runner: &dyn CommandRunner) -> Vec<GpuEntry> {
    if let Some(cards) = probe_nvidia_gpus(runner) {
        return cards;
    }
    match platform {
        Platform::MacOs => probe_macos_gpus(runner),
        Platform::Linux => {
            let cards = probe_lspci_gpus(runner);
            if cards.is_empty() {
                probe_linux_sysfs_gpus()
            } else {
                cards
            }
        }
        Platform::Windows => probe_windows_gpus(runner),
        Platform::Other => Vec::new(),
    }
}

fn probe_nvidia_gpus(runner: &dyn CommandRunner) -> Option<Vec<GpuEntry>> {
    let args = [
        "--query-gpu=index,name,uuid,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ];
    let text = runner.run("nvidia-smi", &args, PROBE_TIMEOUT, MAX_PROBE_OUTPUT)?;
    let cards = crate::status::parse_nvidia_smi_csv(&text, "cuda", std::env::consts::ARCH).ok()?;
    (!cards.is_empty()).then_some(cards)
}

fn probe_macos_gpus(runner: &dyn CommandRunner) -> Vec<GpuEntry> {
    runner
        .run(
            "ioreg",
            &["-l", "-w0", "-r", "-c", "IOAccelerator"],
            IOREG_TIMEOUT,
            MAX_IOREG_OUTPUT,
        )
        .map(|text| parse_ioreg_accelerator(&text))
        .unwrap_or_default()
}

fn probe_lspci_gpus(runner: &dyn CommandRunner) -> Vec<GpuEntry> {
    runner
        .run("lspci", &["-nn"], PROBE_TIMEOUT, MAX_LIST_OUTPUT)
        .map(|text| parse_lspci_display(&text))
        .unwrap_or_default()
}

fn read_text_file(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

fn probe_linux_sysfs_gpus() -> Vec<GpuEntry> {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut cards: Vec<(u64, GpuEntry)> = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(card_number) = name.strip_prefix("card").and_then(parse_digits_u64) else {
            continue;
        };
        let device = entry.path().join("device");
        if !device.is_dir() {
            continue;
        }
        let vendor = read_text_file(&device.join("vendor")).and_then(|text| parse_hex_u32(&text));
        let device_id =
            read_text_file(&device.join("device")).and_then(|text| parse_hex_u32(&text));
        let product = read_text_file(&device.join("product_name"))
            .and_then(|text| clean_text(&text, MAX_NAME_CHARS));
        let gpu_name = product.or_else(|| {
            vendor.map(|vendor| match device_id {
                Some(device_id) => {
                    format!(
                        "{} GPU [{vendor:04x}:{device_id:04x}]",
                        vendor_label(vendor)
                    )
                }
                None => format!("{} GPU", vendor_label(vendor)),
            })
        });
        let Some(gpu_name) = gpu_name else {
            continue;
        };
        let backend = vendor
            .map(backend_for_vendor)
            .unwrap_or("unknown")
            .to_string();
        let vram_mib = read_text_file(&device.join("mem_info_vram_total"))
            .and_then(|text| parse_digits_u64(&text))
            .and_then(bytes_to_mib);
        let uuid =
            read_text_file(&device.join("uuid")).and_then(|text| clean_text(&text, MAX_UUID_CHARS));
        let index = u32::try_from(cards.len()).ok();
        let Some(index) = index else {
            break;
        };
        cards.push((
            card_number,
            GpuEntry {
                index,
                name: gpu_name,
                vram_mib,
                backend,
                uuid,
                ..GpuEntry::default()
            },
        ));
    }
    cards.sort_by_key(|(card_number, _)| *card_number);
    cards.truncate(MAX_CARDS);
    for (index, (_, gpu)) in cards.iter_mut().enumerate() {
        gpu.index = index as u32;
    }
    cards.into_iter().map(|(_, gpu)| gpu).collect()
}

fn probe_windows_gpus(runner: &dyn CommandRunner) -> Vec<GpuEntry> {
    let args = [
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        WINDOWS_GPU_SCRIPT,
    ];
    runner
        .run("powershell", &args, POWERSHELL_TIMEOUT, MAX_LIST_OUTPUT)
        .map(|text| parse_windows_video_controllers(&text))
        .unwrap_or_default()
}

fn push_ioreg_block(block: &[&str], out: &mut Vec<GpuEntry>) {
    if out.len() >= MAX_CARDS {
        return;
    }
    let Some(header) = block.first() else {
        return;
    };
    let has_accelerator_property = block.iter().any(|line| {
        line.contains("\"PerformanceStatistics\"") || line.contains("\"MetalPluginName\"")
    });
    if !header.contains("Accelerator") && !has_accelerator_property {
        return;
    }
    let Some(name) = ioreg_string_property(block, "model") else {
        return;
    };
    let vendor = ioreg_vendor_id(block);
    let backend = vendor
        .map(backend_for_vendor)
        .filter(|backend| *backend != "unknown")
        .or_else(|| backend_for_name(&name))
        .unwrap_or("unknown");
    out.push(GpuEntry {
        index: out.len() as u32,
        name,
        vram_mib: None,
        backend: backend.to_string(),
        ..GpuEntry::default()
    });
}

fn ioreg_string_property(block: &[&str], key: &str) -> Option<String> {
    let marker = format!("\"{key}\" = ");
    for line in block {
        let Some(position) = line.find(&marker) else {
            continue;
        };
        let mut value = line[position + marker.len()..].trim();
        if let Some(stripped) = value.strip_prefix('<') {
            value = stripped.trim();
        }
        if let Some(stripped) = value.strip_suffix('>') {
            value = stripped.trim();
        }
        let Some(value) = value.strip_prefix('"') else {
            continue;
        };
        let Some(value) = value.split('"').next() else {
            continue;
        };
        if let Some(cleaned) = clean_text(value, MAX_NAME_CHARS) {
            return Some(cleaned);
        }
    }
    None
}

fn ioreg_vendor_id(block: &[&str]) -> Option<u32> {
    let marker = "\"vendor-id\" = <";
    for line in block {
        let Some(position) = line.find(marker) else {
            continue;
        };
        let rest = &line[position + marker.len()..];
        let Some(end) = rest.find('>') else {
            continue;
        };
        let hex = rest[..end].trim();
        if hex.len() != 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let mut bytes = [0u8; 4];
        let mut valid = true;
        for (index, slot) in bytes.iter_mut().enumerate() {
            let start = index * 2;
            match u8::from_str_radix(&hex[start..start + 2], 16) {
                Ok(byte) => *slot = byte,
                Err(_) => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            return Some(u32::from_le_bytes(bytes));
        }
    }
    None
}

/// Parse macOS `ioreg -l -w0 -r -c IOAccelerator` output.
///
/// Only accelerator objects with a `model` property become cards. Apple
/// unified-memory GPUs get `vram_mib = None`, matching the status model's
/// "unified memory" representation.
pub fn parse_ioreg_accelerator(text: &str) -> Vec<GpuEntry> {
    let mut out = Vec::new();
    let mut block = Vec::new();
    for line in text.lines() {
        if line.starts_with("+-o ") {
            push_ioreg_block(&block, &mut out);
            block.clear();
            block.push(line);
        } else if !block.is_empty() {
            block.push(line);
        }
    }
    push_ioreg_block(&block, &mut out);
    out.truncate(MAX_CARDS);
    out
}

fn parse_lspci_line(line: &str) -> Option<(u32, &str)> {
    let end = line.rfind(']')?;
    let start = line[..end].rfind('[')?;
    let token = &line[start + 1..end];
    let (vendor, device) = token.split_once(':')?;
    if vendor.len() != 4
        || device.len() != 4
        || !vendor.bytes().all(|b| b.is_ascii_hexdigit())
        || !device.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    let vendor = u32::from_str_radix(vendor, 16).ok()?;
    let description_start = line.find("]: ")? + 3;
    if description_start > start {
        return None;
    }
    Some((vendor, line[description_start..start].trim()))
}

/// Parse `lspci -nn` display-controller rows.
///
/// Rows for VGA, 3D and display controllers are kept; other PCI devices are
/// ignored. The vendor id selects the backend and the PCI description becomes
/// the card name.
pub fn parse_lspci_display(text: &str) -> Vec<GpuEntry> {
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= MAX_CARDS {
            break;
        }
        let line = line.trim();
        if !(line.contains("VGA compatible controller")
            || line.contains("3D controller")
            || line.contains("Display controller"))
        {
            continue;
        }
        let Some((vendor, description)) = parse_lspci_line(line) else {
            continue;
        };
        let Some(name) = clean_text(description, MAX_NAME_CHARS) else {
            continue;
        };
        out.push(GpuEntry {
            index: out.len() as u32,
            name,
            vram_mib: None,
            backend: backend_for_vendor(vendor).to_string(),
            ..GpuEntry::default()
        });
    }
    out
}

/// Parse the pipe-separated `Win32_VideoController` rows used by the Windows
/// fallback (`Name|PNPDeviceID|DriverVersion`).
///
/// Basic display adapters and rows with no recognizable GPU vendor are
/// ignored.
pub fn parse_windows_video_controllers(text: &str) -> Vec<GpuEntry> {
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= MAX_CARDS {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.rsplitn(3, '|');
        let driver = parts.next();
        let Some(pnp) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            continue;
        };
        let Some(name) = clean_text(name_raw, MAX_NAME_CHARS) else {
            continue;
        };
        if name
            .to_ascii_lowercase()
            .starts_with("microsoft basic display")
        {
            continue;
        }
        let vendor = pnp_vendor(pnp);
        let backend = vendor
            .map(backend_for_vendor)
            .filter(|backend| *backend != "unknown")
            .or_else(|| backend_for_name(&name))
            .unwrap_or("unknown");
        if backend == "unknown" {
            continue;
        }
        let driver_version = driver.and_then(|value| clean_text(value, MAX_DRIVER_CHARS));
        out.push(GpuEntry {
            index: out.len() as u32,
            name,
            vram_mib: None,
            backend: backend.to_string(),
            driver_version,
            ..GpuEntry::default()
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    type Responder = Box<dyn Fn(&str, &[&str]) -> Option<String>>;

    struct FakeRunner {
        respond: Responder,
        calls: RefCell<Vec<String>>,
    }

    impl FakeRunner {
        fn new<F>(respond: F) -> Self
        where
            F: Fn(&str, &[&str]) -> Option<String> + 'static,
        {
            Self {
                respond: Box::new(respond),
                calls: RefCell::new(Vec::new()),
            }
        }
    }

    impl CommandRunner for FakeRunner {
        fn run(
            &self,
            program: &str,
            args: &[&str],
            _timeout: Duration,
            _max_output: usize,
        ) -> Option<String> {
            self.calls
                .borrow_mut()
                .push(format!("{program} {}", args.join(" ")));
            (self.respond)(program, args)
        }
    }

    const NVIDIA_CSV: &str = "0, RTX 6000 test 0, GPU-test-0, 49140, 580.95\n\
1, RTX 6000 test 1, GPU-test-1, 49140, 580.95\n";

    const IOREG_FIXTURE: &str = r#"
+-o AGXAcceleratorG18G  <class AGXAcceleratorG18G, id 0x1, registered, matched, active, busy 0, retain 67>
  | {
  |   "vendor-id" = <6b100000>
  |   "MetalPluginName" = "AGXMetalG18G"
  |   "model" = "Apple M6"
  |   "IOClass" = "AGXAcceleratorG18G"
  | }
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x2>
  |   {
  |     "AppUsage" = ()
  |   }
+-o AMDRadeonX6000  <class AMDRadeonX6000, id 0x3, registered, matched, active, busy 0, retain 5>
  | {
  |   "vendor-id" = <02100000>
  |   "PerformanceStatistics" = {"Device Utilization %"=1}
  |   "model" = "AMD Radeon Pro 5500M"
  | }
"#;

    const LSPCI_FIXTURE: &str = "00:02.0 VGA compatible controller [0300]: Intel Corporation Alder Lake-P Integrated Graphics Controller [8086:46a6] (rev 0c)\n\
01:00.0 3D controller [0302]: NVIDIA Corporation AD102 [GeForce RTX 4090] [10de:2684] (rev a1)\n\
02:00.0 Ethernet controller [0200]: Intel Corporation Ethernet [8086:125c]\n\
03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX] [1002:744c]\n";

    const WINDOWS_GPUS: &str =
        "NVIDIA GeForce RTX 4090|PCI\\VEN_10DE&DEV_2684&SUBSYS_00000000|31.0.15.3699\n\
Intel(R) UHD Graphics 770|PCI\\VEN_8086&DEV_4680|31.0.101.4502\n\
Microsoft Basic Display Adapter|ROOT\\BASICDISPLAY\\0000|10.0.19041.1\n";

    const CPUINFO_FIXTURE: &str = "processor\t: 0\n\
vendor_id\t: AuthenticAMD\n\
model name\t: Test CPU 9000\n\
physical id\t: 0\n\
core id\t\t: 0\n\
cpu cores\t: 2\n\
\n\
processor\t: 1\n\
vendor_id\t: AuthenticAMD\n\
model name\t: Test CPU 9000\n\
physical id\t: 0\n\
core id\t\t: 1\n\
cpu cores\t: 2\n\
\n\
processor\t: 2\n\
vendor_id\t: AuthenticAMD\n\
model name\t: Test CPU 9000\n\
physical id\t: 0\n\
core id\t\t: 0\n\
cpu cores\t: 2\n\
\n\
processor\t: 3\n\
vendor_id\t: AuthenticAMD\n\
model name\t: Test CPU 9000\n\
physical id\t: 0\n\
core id\t\t: 1\n\
cpu cores\t: 2\n";

    #[test]
    fn parses_proc_cpuinfo_threads_cores_sockets_and_name() {
        let cpu = parse_proc_cpuinfo(CPUINFO_FIXTURE);
        assert_eq!(cpu.name.as_deref(), Some("Test CPU 9000"));
        assert_eq!(cpu.threads, Some(4));
        assert_eq!(cpu.cores, Some(2));
        assert_eq!(cpu.sockets, Some(1));
        assert_eq!(cpu.numa_nodes, None);

        let arm = parse_proc_cpuinfo(
            "processor : 0\nHardware : ARMv8 Processor rev 1\n\nprocessor : 1\nHardware : ARMv8 Processor rev 1\n",
        );
        assert_eq!(arm.name.as_deref(), Some("ARMv8 Processor rev 1"));
        assert_eq!(arm.threads, Some(2));
        assert_eq!(arm.cores, None);
        assert_eq!(arm.sockets, None);

        assert_eq!(parse_proc_cpuinfo(""), CpuInfo::default());
    }

    #[test]
    fn parses_proc_meminfo_and_ignores_incomplete_values() {
        let ram = parse_proc_meminfo(
            "MemTotal:       32768 kB\n\
MemFree:         4096 kB\n\
MemAvailable:    8192 kB\n\
Buffers:          512 kB\n",
        );
        assert_eq!(ram.total_bytes, Some(32768 * 1024));
        assert_eq!(ram.used_bytes, Some((32768 - 8192) * 1024));

        let no_available = parse_proc_meminfo("MemTotal: 1024 kB\n");
        assert_eq!(no_available.total_bytes, Some(1024 * 1024));
        assert_eq!(no_available.used_bytes, None);

        let bad = parse_proc_meminfo("MemTotal: nope kB\nMemAvailable: 12 kB\n");
        assert_eq!(bad, MemoryInfo::default());

        let zero = parse_proc_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n");
        assert_eq!(zero, MemoryInfo::default());

        let inconsistent = parse_proc_meminfo("MemTotal: 10 kB\nMemAvailable: 20 kB\n");
        assert_eq!(inconsistent.total_bytes, Some(10 * 1024));
        assert_eq!(inconsistent.used_bytes, None);

        let wrong_unit = parse_proc_meminfo("MemTotal: 10 MB\nMemAvailable: 5 kB\n");
        assert_eq!(wrong_unit, MemoryInfo::default());
    }

    #[test]
    fn parses_sysctl_numbers_and_one_line_models() {
        assert_eq!(parse_sysctl_u64("34359738368\n"), Some(34_359_738_368));
        assert_eq!(parse_sysctl_u64(" 12 \n"), Some(12));
        assert_eq!(parse_sysctl_u64("0\n"), None);
        assert_eq!(parse_sysctl_u64("-1\n"), None);
        assert_eq!(parse_sysctl_u64("12.5\n"), None);
        assert_eq!(parse_sysctl_u64("12\n13\n"), None);
        assert_eq!(parse_sysctl_u64(""), None);

        assert_eq!(
            parse_cpu_model_line("\n  Apple M6  \n"),
            Some("Apple M6".to_string())
        );
        assert_eq!(parse_cpu_model_line("\n \n"), None);
        assert_eq!(
            parse_cpu_model_line("Bad\u{1b}Name"),
            Some("Bad Name".to_string())
        );
    }

    #[test]
    fn parses_ioreg_accelerators_as_platform_gpu_fallback() {
        let gpus = parse_ioreg_accelerator(IOREG_FIXTURE);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "Apple M6");
        assert_eq!(gpus[0].backend, "metal");
        assert_eq!(gpus[0].vram_mib, None);
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].name, "AMD Radeon Pro 5500M");
        assert_eq!(gpus[1].backend, "hip");
        assert_eq!(gpus[1].vram_mib, None);

        assert!(parse_ioreg_accelerator("not registry output").is_empty());
        assert!(parse_ioreg_accelerator(
            "+-o Device <class Device>\n  | \"model\" = \"Not GPU\"\n"
        )
        .is_empty());
    }

    #[test]
    fn parses_lspci_display_rows_only() {
        let gpus = parse_lspci_display(LSPCI_FIXTURE);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(
            gpus[0].name,
            "Intel Corporation Alder Lake-P Integrated Graphics Controller"
        );
        assert_eq!(gpus[0].backend, "sycl");
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].name, "NVIDIA Corporation AD102 [GeForce RTX 4090]");
        assert_eq!(gpus[1].backend, "cuda");
        assert_eq!(gpus[2].index, 2);
        assert_eq!(gpus[2].backend, "hip");
        assert!(gpus.iter().all(|gpu| gpu.vram_mib.is_none()));

        assert!(
            parse_lspci_display("02:00.0 Ethernet controller [0200]: Intel [8086:125c]").is_empty()
        );
        assert!(parse_lspci_display("").is_empty());
    }

    #[test]
    fn parses_windows_video_controller_rows() {
        let gpus = parse_windows_video_controllers(WINDOWS_GPUS);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].backend, "cuda");
        assert_eq!(gpus[0].driver_version.as_deref(), Some("31.0.15.3699"));
        assert_eq!(gpus[1].name, "Intel(R) UHD Graphics 770");
        assert_eq!(gpus[1].backend, "sycl");
        assert_eq!(gpus[1].vram_mib, None);

        assert!(parse_windows_video_controllers("not a display row").is_empty());
        assert!(parse_windows_video_controllers(
            "Microsoft Basic Display Adapter|ROOT\\BASICDISPLAY\\0000|10.0.1"
        )
        .is_empty());
    }

    #[test]
    fn macos_probes_use_sysctl_and_ioreg_injection() {
        let runner = FakeRunner::new(|program, args| match program {
            "sysctl" => match args.last().copied() {
                Some("machdep.cpu.brand_string") => Some("Apple M6\n".to_string()),
                Some("hw.packages") => Some("12\n12\n1\n".to_string()),
                Some("hw.memsize") => Some("34359738368\n".to_string()),
                _ => None,
            },
            "ioreg" => Some(IOREG_FIXTURE.to_string()),
            _ => None,
        });

        let cpu = probe_cpu_on(Platform::MacOs, &runner);
        assert_eq!(cpu.name.as_deref(), Some("Apple M6"));
        assert_eq!(cpu.threads, Some(12));
        assert_eq!(cpu.cores, Some(12));
        assert_eq!(cpu.sockets, Some(1));
        assert_eq!(cpu.numa_nodes, None);

        let ram = probe_ram_on(Platform::MacOs, &runner);
        assert_eq!(ram.total_bytes, Some(34_359_738_368));
        assert_eq!(ram.used_bytes, None);

        let gpus = probe_gpus_on(Platform::MacOs, &runner);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "Apple M6");
        assert_eq!(gpus[0].backend, "metal");

        let calls = runner.calls.borrow();
        assert!(calls.iter().any(|call| call.starts_with("nvidia-smi ")));
        assert!(calls.iter().any(|call| call.starts_with("ioreg ")));
    }

    #[test]
    fn linux_falls_back_to_lspci_when_nvidia_smi_is_missing() {
        let runner = FakeRunner::new(|program, _args| match program {
            "nvidia-smi" => None,
            "lspci" => Some(LSPCI_FIXTURE.to_string()),
            _ => None,
        });

        let gpus = probe_gpus_on(Platform::Linux, &runner);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[1].name, "NVIDIA Corporation AD102 [GeForce RTX 4090]");
        assert_eq!(gpus[1].backend, "cuda");
        let calls = runner.calls.borrow();
        assert!(calls.iter().any(|call| call.starts_with("nvidia-smi ")));
        assert!(calls.iter().any(|call| call.starts_with("lspci ")));
    }

    #[test]
    fn nvidia_smi_is_primary_and_invalid_output_falls_back() {
        let runner = FakeRunner::new(|program, _args| match program {
            "nvidia-smi" => Some(NVIDIA_CSV.to_string()),
            _ => None,
        });
        let gpus = probe_gpus_on(Platform::Linux, &runner);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].backend, "cuda");
        assert_eq!(gpus[1].index, 1);
        assert_eq!(runner.calls.borrow().len(), 1);

        let invalid = FakeRunner::new(|program, _args| match program {
            "nvidia-smi" => Some("not a card list".to_string()),
            "lspci" => Some(LSPCI_FIXTURE.to_string()),
            _ => None,
        });
        let gpus = probe_gpus_on(Platform::Linux, &invalid);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[1].backend, "cuda");
        let calls = invalid.calls.borrow();
        assert!(calls.iter().any(|call| call.starts_with("nvidia-smi ")));
        assert!(calls.iter().any(|call| call.starts_with("lspci ")));
    }

    #[test]
    fn windows_probes_use_powershell_fixture_rows() {
        let runner = FakeRunner::new(|program, _args| match program {
            "nvidia-smi" => None,
            "powershell" => Some(
                "AMD EPYC 7763 64-Core Processor|64|128\n\
AMD EPYC 7763 64-Core Processor|64|128\n"
                    .to_string(),
            ),
            _ => None,
        });

        let cpu = probe_cpu_on(Platform::Windows, &runner);
        assert_eq!(cpu.name.as_deref(), Some("AMD EPYC 7763 64-Core Processor"));
        assert_eq!(cpu.cores, Some(128));
        assert_eq!(cpu.threads, Some(256));
        assert_eq!(cpu.sockets, Some(2));

        let memory_runner = FakeRunner::new(|program, args| {
            if program == "powershell" && args.iter().any(|arg| arg.contains("OperatingSystem")) {
                Some("67108864|4194304\n".to_string())
            } else {
                None
            }
        });
        let ram = probe_ram_on(Platform::Windows, &memory_runner);
        assert_eq!(ram.total_bytes, Some(67108864 * 1024));
        assert_eq!(ram.used_bytes, Some((67108864 - 4194304) * 1024));

        let gpu_runner = FakeRunner::new(|program, _args| match program {
            "nvidia-smi" => None,
            "powershell" => Some(WINDOWS_GPUS.to_string()),
            _ => None,
        });
        let gpus = probe_gpus_on(Platform::Windows, &gpu_runner);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].backend, "cuda");
        assert_eq!(gpus[1].backend, "sycl");
    }

    #[test]
    fn missing_executables_and_timeouts_return_none() {
        let missing = format!(
            "/definitely/not/a/real/bitinf-probe-binary-{}",
            std::process::id()
        );
        assert_eq!(
            run_command(&missing, &[], Duration::from_millis(100), 64),
            None
        );

        #[cfg(unix)]
        {
            let started = Instant::now();
            let output = run_command(
                "/bin/sh",
                &["-c", "while :; do :; done"],
                Duration::from_millis(100),
                1024,
            );
            assert_eq!(output, None);
            assert!(started.elapsed() < Duration::from_secs(2));

            assert_eq!(
                run_command(
                    "/bin/sh",
                    &["-c", "printf abcdefghijklmnopqrstuvwxyz"],
                    Duration::from_secs(2),
                    8,
                ),
                None
            );
            assert_eq!(
                run_command(
                    "/bin/sh",
                    &["-c", "printf probe-ok"],
                    Duration::from_secs(2),
                    64,
                )
                .as_deref(),
                Some("probe-ok")
            );
        }
    }

    #[test]
    #[ignore = "reads the live host hardware"]
    fn live_hardware_smoke() {
        let hardware = probe_hardware();
        eprintln!("{hardware:#?}");
        if let Some(threads) = hardware.cpu.threads {
            assert!(threads > 0);
        }
        if let Some(total) = hardware.ram.total_bytes {
            assert!(total > 0);
        }
        assert!(hardware.gpus.iter().all(|gpu| !gpu.name.is_empty()));
    }
}
