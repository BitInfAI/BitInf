//! `bitinf drafting`: inspect or fetch DFlash2 drafter files.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/drafting_cmd.py`
//! (`legacy_control/drafting.py::MODES`, `drafting_fetch.py::plan`).
//! `plan`/`inspect` resolve the drafting mode from `--mode` or a run config,
//! then scan the model data folder for drafter files (names containing
//! `dflash`, `drafter` or `mtp`). `fetch` downloads explicit pinned entries
//! from `--manifest FILE` or `--url URL` with the ported downloader into
//! `dflash2/`; the signed feed acquisition and `refresh` are not ported.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::{self, Platform};
use bitinf_control::download::{safe_destination, FileSpec};
use bitinf_control::downloader::{CancellationToken, DownloadConfig, DownloadRequest, Downloader};
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};

const MODES: &[&str] = &["auto", "mtp", "dflash2", "off"];
const MAX_SCAN_ENTRIES: usize = 512;
const MAX_SCAN_DEPTH: usize = 3;

#[derive(Debug, Args)]
#[command(about = "Inspect the DFlash2 drafter files for a model data folder (read-only, offline)")]
#[command(
    after_help = "plan/inspect are offline. fetch downloads explicit --manifest/--url/--feed entries (optional --signature with shipped keys) into dflash2/. refresh --check without a feed checks the --mtp runtime's dense.bin/source stamp/retry window like the legacy drafter_source; with --feed it compares/downloads the pinned dflash2/ drafter."
)]
pub struct DraftingArgs {
    #[command(subcommand)]
    command: DraftingCommand,
    /// Model data folder (default: the parent of the component folder)
    #[arg(long, value_name = "DIR", global = true)]
    data_dir: Option<PathBuf>,
    /// A model's run config: its data folder and drafting choice decide what is needed
    #[arg(long, value_name = "FILE", global = true)]
    config: Option<PathBuf>,
    /// Model family when there is no run config yet
    #[arg(long, value_name = "NAME", global = true)]
    family: Option<String>,
    /// Model name/size when there is no run config yet
    #[arg(long, value_name = "NAME", global = true)]
    model: Option<String>,
    /// Drafting choice to decide for (default: the run config's own, else auto)
    #[arg(long, value_enum, global = true)]
    mode: Option<ModeArg>,
    /// Decide without the all-cards split engine
    #[arg(long, global = true)]
    no_split: bool,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Auto,
    Mtp,
    Dflash2,
    Off,
}

impl ModeArg {
    fn as_str(self) -> &'static str {
        match self {
            ModeArg::Auto => "auto",
            ModeArg::Mtp => "mtp",
            ModeArg::Dflash2 => "dflash2",
            ModeArg::Off => "off",
        }
    }
}

#[derive(Debug, Subcommand)]
enum DraftingCommand {
    /// Say what the drafter decision is and which files exist; nothing changes
    Plan,
    /// List drafter files found in the model data folder
    Inspect,
    /// Live action: download the pinned drafter (not implemented offline)
    Fetch {
        /// Download only when the choice would use the drafter and it is missing
        #[arg(long)]
        if_needed: bool,
        /// Skip the feed for 12 hours after a miss
        #[arg(long)]
        throttle: bool,
        /// Pinned drafter/verifier manifest JSON (files with url/size/sha256, or a feed drafters member)
        #[arg(long, value_name = "FILE")]
        manifest: Option<PathBuf>,
        /// One drafter file URL (with --name)
        #[arg(long, value_name = "URL")]
        url: Option<String>,
        /// File name for --url (default: the URL's last path segment)
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Expected SHA-256 for --url
        #[arg(long, value_name = "HEX")]
        sha256: Option<String>,
        /// Local feed JSON document with pinned drafter packages
        #[arg(long, value_name = "FILE")]
        feed: Option<PathBuf>,
        /// Detached Ed25519 signature file for --feed (verified with the shipped legacy keys)
        #[arg(long, value_name = "FILE")]
        signature: Option<PathBuf>,
    },
    /// Refresh the pinned feed drafter (compare --check, or download/verify it)
    Refresh {
        /// Model run config
        #[arg(long, value_name = "FILE")]
        config: PathBuf,
        /// Only say whether a refresh is needed; nothing is changed
        #[arg(long)]
        check: bool,
        /// Local feed JSON document with pinned drafter packages
        #[arg(long, value_name = "FILE")]
        feed: Option<PathBuf>,
        /// Detached Ed25519 signature file for --feed (verified with the shipped legacy keys)
        #[arg(long, value_name = "FILE")]
        signature: Option<PathBuf>,
        /// Drafter package name to select (default: first matching --backend, else first)
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Backend preference when selecting a drafter package
        #[arg(long, value_name = "NAME")]
        backend: Option<String>,
    },
}

fn default_data_dir(platform: &Platform) -> PathBuf {
    let components = discovery::components_dir(platform);
    components
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(components)
}

fn config_value(path: &Path) -> CmdResult<Value> {
    let (value, _) = read_json_file(path, "run config")?;
    Ok(value)
}

fn collect_drafter_files(root: &Path) -> Vec<(String, u64)> {
    fn walk(
        root: &Path,
        dir: &Path,
        depth: usize,
        budget: &mut usize,
        out: &mut Vec<(String, u64)>,
    ) {
        if depth > MAX_SCAN_DEPTH || *budget == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        for path in paths {
            if *budget == 0 {
                return;
            }
            *budget -= 1;
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.starts_with('.') {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                walk(root, &path, depth + 1, budget, out);
            } else if meta.is_file()
                && (name.contains("dflash") || name.contains("drafter") || name.contains("mtp"))
            {
                let relative = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .components()
                    .map(|component| component.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push((relative, meta.len()));
            }
        }
    }
    let mut out = Vec::new();
    let mut budget = MAX_SCAN_ENTRIES;
    walk(root, root, 0, &mut budget, &mut out);
    out.sort();
    out
}

struct ResolvedDrafting {
    data_dir: PathBuf,
    mode: String,
    model_name: Option<String>,
    family: Option<String>,
    source: &'static str,
}

fn resolve_drafting(platform: &Platform, args: &DraftingArgs) -> CmdResult<ResolvedDrafting> {
    let mut data_dir = args
        .data_dir
        .clone()
        .unwrap_or_else(|| default_data_dir(platform));
    let mut config_mode: Option<String> = None;
    let mut model_name = args.model.clone();
    let mut family = args.family.clone();
    let mut source = "flags";
    if let Some(config_path) = &args.config {
        let value = config_value(config_path)?;
        source = "config";
        if let Some(dir) = value.get("data_dir").and_then(Value::as_str) {
            if args.data_dir.is_none() {
                data_dir = discovery::expand_tilde(Path::new(dir), platform);
            }
        }
        if let Some(mode) = value.get("drafting").and_then(Value::as_str) {
            config_mode = Some(mode.to_string());
        }
        if model_name.is_none() {
            model_name = value
                .get("model_name")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if family.is_none() {
            family = value
                .get("family")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
    }
    let mode = match &args.mode {
        Some(mode) => mode.as_str().to_string(),
        None => config_mode.unwrap_or_else(|| "auto".to_string()),
    };
    if !MODES.contains(&mode.as_str()) {
        return Err(CmdError::input(format!(
            "unknown drafting mode {mode:?}; expected one of {}",
            MODES.join(", ")
        )));
    }
    Ok(ResolvedDrafting {
        data_dir,
        mode,
        model_name,
        family,
        source,
    })
}

fn fetch_entries(
    manifest: Option<&Path>,
    url: Option<&str>,
    name: Option<&str>,
    sha256: Option<&str>,
    data_dir: &Path,
) -> CmdResult<Vec<(FileSpec, String, PathBuf)>> {
    let mut entries: Vec<(FileSpec, String, PathBuf)> = Vec::new();
    if let Some(manifest_path) = manifest {
        let (manifest, _) = read_json_file(manifest_path, "drafter manifest")?;
        let base_url = manifest
            .get("base_url")
            .and_then(Value::as_str)
            .map(str::to_string);
        let rows = if let Some(files) = manifest.get("files").and_then(Value::as_array) {
            files.clone()
        } else if let Some(drafters) = manifest.get("drafters") {
            if let Some(packages) = drafters.get("packages").and_then(Value::as_array) {
                packages.clone()
            } else if let Some(packages) = drafters.as_array() {
                packages.clone()
            } else {
                return Err(CmdError::input(
                    "drafter manifest drafters member has no packages array",
                ));
            }
        } else if manifest.get("url").is_some() {
            vec![manifest]
        } else {
            return Err(CmdError::input(
                "drafter manifest needs files, drafters.packages, drafters or a single drafter entry",
            ));
        };
        for row in rows {
            let file_name = row
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| CmdError::input("drafter manifest entry has no name"))?
                .to_string();
            let entry_url = row
                .get("url")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    base_url
                        .as_ref()
                        .map(|base| format!("{}/{}", base.trim_end_matches('/'), file_name))
                })
                .ok_or_else(|| CmdError::input(format!("drafter {} has no url", file_name)))?;
            let bytes = row
                .get("bytes")
                .or_else(|| row.get("size"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let sha = row
                .get("sha256")
                .and_then(Value::as_str)
                .map(str::to_string)
                .filter(|text| !text.is_empty());
            let to = row
                .get("to")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("dflash2").join(&file_name));
            let file = FileSpec {
                name: file_name,
                to: Some(to.clone()),
                bytes,
                sha256: sha,
                alt_sha256: Vec::new(),
                key: row.get("key").and_then(Value::as_str).map(str::to_string),
                role: row.get("role").and_then(Value::as_str).map(str::to_string),
            };
            entries.push((file, entry_url, to));
        }
    } else if let Some(entry_url) = url {
        let derived = name
            .map(str::to_string)
            .or_else(|| {
                entry_url
                    .rsplit('/')
                    .next()
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
            })
            .ok_or_else(|| CmdError::input("--url needs --name (the URL has no file name)"))?;
        let to = PathBuf::from("dflash2").join(&derived);
        let file = FileSpec {
            name: derived,
            to: Some(to.clone()),
            bytes: 0,
            sha256: sha256.map(str::to_string),
            alt_sha256: Vec::new(),
            key: None,
            role: None,
        };
        entries.push((file, entry_url.to_string(), to));
    } else {
        return Err(CmdError::input(
            "drafting fetch needs --manifest FILE (pinned drafter/verifier entries) or --url URL; the signed feed acquisition path is not ported",
        ));
    }
    // Validate every destination against the model data folder up front.
    for (file, _, to) in &entries {
        safe_destination(data_dir, to).map_err(|error| {
            CmdError::data(format!("unsafe drafter destination {}: {error}", file.name))
        })?;
    }
    Ok(entries)
}

fn feed_entries(
    feed_path: &Path,
    signature: Option<&Path>,
    name: Option<&str>,
) -> CmdResult<Vec<(FileSpec, String, PathBuf)>> {
    let bytes = fs::read(feed_path).map_err(|error| {
        CmdError::data(format!(
            "could not read feed {}: {error}",
            feed_path.display()
        ))
    })?;
    if let Some(signature_path) = signature {
        let signature_bytes = fs::read(signature_path).map_err(|error| {
            CmdError::data(format!(
                "could not read feed signature {}: {error}",
                signature_path.display()
            ))
        })?;
        let verifier = bitinf_control::feed_verify::Ed25519FeedVerifier::bitinf_shipped();
        verifier
            .verify_bytes(&bytes, &signature_bytes)
            .map_err(|error| {
                CmdError::input(format!("feed signature verification failed: {error}"))
            })?;
    }
    let feed = bitinf_control::feed::Feed::parse(&bytes, &feed_path.to_string_lossy(), "")
        .map_err(|error| CmdError::input(format!("feed document is invalid: {error}")))?;
    let base = feed_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut entries = Vec::new();
    for drafter in &feed.drafters {
        if let Some(wanted) = name {
            if drafter.name != wanted {
                continue;
            }
        }
        if drafter.name.is_empty() || drafter.url.is_empty() || drafter.size == 0 {
            return Err(CmdError::data(format!(
                "feed drafter {} is missing name/url/size",
                drafter.name
            )));
        }
        if drafter.sha256.len() != 64 || !drafter.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CmdError::data(format!(
                "feed drafter {} has no pinned sha256",
                drafter.name
            )));
        }
        let url = if drafter.url.contains("://") {
            drafter.url.clone()
        } else {
            base.join(&drafter.url).to_string_lossy().into_owned()
        };
        let to = PathBuf::from("dflash2").join(&drafter.name);
        let file = FileSpec {
            name: drafter.name.clone(),
            to: Some(to.clone()),
            bytes: drafter.size,
            sha256: Some(drafter.sha256.clone()),
            alt_sha256: Vec::new(),
            key: None,
            role: None,
        };
        entries.push((file, url, to));
    }
    if entries.is_empty() {
        return Err(CmdError::data(match name {
            Some(wanted) => format!("feed lists no drafter named {wanted}"),
            None => "feed lists no drafter packages".to_string(),
        }));
    }
    Ok(entries)
}

fn config_flag<'a>(args: &'a Value, flag: &str) -> Option<&'a str> {
    let items = args.as_array()?;
    for (index, item) in items.iter().enumerate() {
        if item.as_str() == Some(flag) {
            if let Some(next) = items.get(index + 1).and_then(Value::as_str) {
                if !next.starts_with("--") {
                    return Some(next);
                }
            }
        }
    }
    None
}

/// Closer port of `drafter_source.refresh_needed`: drafting must be on, no
/// explicit sidecar, not Metal/own files, the --mtp runtime must look
/// setup-made (dense.bin + .legacy-drafter-source.json stamp), its recorded
/// source must not already be the current pinned revision, and a failed
/// rebuild must not be within RETRY_AFTER_S (1800s).
fn refresh_heuristic(
    cfg: &Value,
    config_dir: &Path,
    fallback_data_dir: &Path,
) -> (bool, String, Option<PathBuf>) {
    let args = cfg.get("args").cloned().unwrap_or_else(|| json!([]));
    let drafting = cfg
        .get("drafting")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .to_lowercase();
    if drafting == "off" || cfg.get("mtp").and_then(Value::as_str) == Some("off") {
        return (false, "drafting is off in the run config".to_string(), None);
    }
    let backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_lowercase();
    if backend == "metal" || cfg.get("own_gguf_dir").is_some() {
        return (
            false,
            "a Mac draft layer or the person's own files are not rebuilt by refresh".to_string(),
            None,
        );
    }
    if cfg
        .get("mtp_sidecar")
        .is_some_and(|value| !value.is_null() && value != &Value::Bool(false))
        || cfg
            .get("mtp_sidecar_path")
            .is_some_and(|value| !value.is_null() && value != &Value::Bool(false))
    {
        return (
            false,
            "an explicit user-chosen sidecar is never overwritten by auto-refresh".to_string(),
            None,
        );
    }
    let mtp = config_flag(&args, "--mtp")
        .or_else(|| cfg.get("mtp").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    if mtp.is_empty() {
        return (
            false,
            "the run config names no draft-layer runtime (--mtp)".to_string(),
            None,
        );
    }
    let mut runtime = PathBuf::from(&mtp);
    if !runtime.is_absolute() {
        runtime = config_dir.join(&runtime);
    }
    if !runtime.join("dense.bin").is_file() {
        return (
            false,
            "the runtime has no dense.bin (missing or not setup-made)".to_string(),
            Some(runtime),
        );
    }
    let stamp = runtime.join(crate::a5_common::legacy_dot("drafter-source.json"));
    let Ok((value, _)) = read_json_file(&stamp, "drafter source stamp") else {
        return (
            false,
            "the runtime has no setup source stamp (treated as the person's own)".to_string(),
            Some(runtime),
        );
    };
    let source = value.get("source").and_then(Value::as_str).unwrap_or("");
    if source.contains("2026-12-07") {
        return (
            false,
            "the runtime's source stamp already names the current draft layer".to_string(),
            Some(runtime),
        );
    }
    let retry = if runtime.is_dir() {
        runtime.join(crate::a5_common::legacy_dot("drafter-retry.json"))
    } else {
        runtime.with_file_name(format!(
            "{}.retry.json",
            runtime
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("runtime")
        ))
    };
    if let Ok((retry_value, _)) = read_json_file(&retry, "drafter retry stamp") {
        if let Some(at) = retry_value.get("at").and_then(Value::as_f64) {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_secs_f64())
                .unwrap_or(0.0);
            let age = now - at;
            if (0.0..1800.0).contains(&age) {
                return (
                    false,
                    "a failed rebuild was retried less than 1800 seconds ago".to_string(),
                    Some(runtime),
                );
            }
        }
    }
    let _ = fallback_data_dir;
    (
        true,
        "the runtime was built from earlier draft-layer weights".to_string(),
        Some(runtime),
    )
}

fn execute(
    platform: &Platform,
    args: DraftingArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        let resolved = resolve_drafting(platform, &args)?;
        let data_dir = resolved.data_dir;
        let mode = resolved.mode;
        let model_name = resolved.model_name;
        let family = resolved.family;
        let source = resolved.source;
        if let DraftingCommand::Refresh {
            config,
            check,
            feed,
            signature,
            name,
            backend,
        } = &args.command
        {
            let (cfg, _) = read_json_file(config, "run config")?;
            let data_dir = args
                .data_dir
                .clone()
                .or_else(|| {
                    cfg.get("data_dir")
                        .and_then(Value::as_str)
                        .map(|dir| discovery::expand_tilde(Path::new(dir), platform))
                })
                .unwrap_or_else(|| default_data_dir(platform));
            let drafting = cfg
                .get("drafting")
                .and_then(Value::as_str)
                .unwrap_or("auto")
                .to_lowercase();
            if drafting == "off" || cfg.get("mtp").and_then(Value::as_str) == Some("off") {
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "drafting_refresh_check",
                    "refresh": false,
                    "needed": false,
                    "reason": "drafting is off in the run config",
                    "data_dir": data_dir.to_string_lossy(),
                });
                return match output {
                    OutputFormat::Human => Ok("nothing to do: drafting is off".to_string()),
                    OutputFormat::Json => serde_json::to_string(&value).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                };
            }
            let config_dir = config.parent().unwrap_or_else(|| Path::new("."));
            let (heuristic_needed, heuristic_reason, runtime) =
                refresh_heuristic(&cfg, config_dir, &data_dir);
            let feed_path = match feed.as_deref() {
                Some(path) => path,
                None => {
                    if *check {
                        let value = json!({
                            "schema_version": 1,
                            "ok": true,
                            "kind": "drafting_refresh_check",
                            "refresh": heuristic_needed,
                            "needed": heuristic_needed,
                            "heuristic": true,
                            "reason": heuristic_reason,
                            "runtime": runtime.as_ref().map(|p| p.to_string_lossy()),
                            "data_dir": data_dir.to_string_lossy(),
                            "note": "no feed supplied: checked the run config's draft-layer source stamp and retry window only",
                        });
                        return match output {
                            OutputFormat::Human => Ok(if heuristic_needed {
                                format!("refresh needed: {heuristic_reason}")
                            } else {
                                format!("nothing to do: {heuristic_reason}")
                            }),
                            OutputFormat::Json => serde_json::to_string(&value).map_err(|error| {
                                CmdError::new(2, format!("could not encode JSON: {error}"))
                            }),
                        };
                    }
                    return Err(CmdError::input(
                        "drafting refresh needs --feed FILE (pinned drafter feed with optional --signature) unless --check is used",
                    ));
                }
            };
            let entries = feed_entries(feed_path, signature.as_deref(), name.as_deref())?;
            let wanted_backend = backend.as_ref().map(|value| value.to_lowercase());
            let selected = if let Some(backend_name) = wanted_backend {
                // Re-read the feed to filter by backend preference.
                let bytes = fs::read(feed_path).map_err(|error| {
                    CmdError::data(format!(
                        "could not read feed {}: {error}",
                        feed_path.display()
                    ))
                })?;
                let parsed =
                    bitinf_control::feed::Feed::parse(&bytes, &feed_path.to_string_lossy(), "")
                        .map_err(|error| {
                            CmdError::input(format!("feed document is invalid: {error}"))
                        })?;
                let chosen = parsed
                    .drafters
                    .iter()
                    .find(|drafter| {
                        name.as_ref().map(|n| n == &drafter.name).unwrap_or(true)
                            && drafter
                                .backends
                                .iter()
                                .any(|item| item.eq_ignore_ascii_case(&backend_name))
                    })
                    .ok_or_else(|| {
                        CmdError::data(format!("feed lists no drafter for backend {backend_name}"))
                    })?;
                entries
                    .into_iter()
                    .find(|(file, _, _)| file.name == chosen.name)
                    .ok_or_else(|| CmdError::data("selected drafter entry disappeared"))?
            } else {
                entries
                    .into_iter()
                    .next()
                    .ok_or_else(|| CmdError::data("feed lists no drafter packages"))?
            };
            let (file, entry_url, to) = selected;
            let destination = safe_destination(&data_dir, &to)
                .map_err(|error| CmdError::data(format!("unsafe drafter destination: {error}")))?;
            let local_sha = fs::read(&destination)
                .ok()
                .map(|bytes| bitinf_control::feed_fetch::sha256_hex(&bytes));
            let up_to_date = local_sha
                .as_deref()
                .zip(file.sha256.as_deref())
                .is_some_and(|(local, pinned)| local.eq_ignore_ascii_case(pinned));
            if *check {
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "drafting_refresh_check",
                    "refresh": !up_to_date,
                    "needed": !up_to_date,
                    "drafter": file.name,
                    "data_dir": data_dir.to_string_lossy(),
                    "destination": destination.to_string_lossy(),
                    "local_present": local_sha.is_some(),
                    "local_sha256": local_sha,
                    "pinned_sha256": file.sha256,
                    "size": file.bytes,
                    "heuristic_refresh": heuristic_needed,
                    "heuristic_reason": heuristic_reason,
                });
                return match output {
                    OutputFormat::Human => Ok(if up_to_date {
                        "nothing to do: the pinned drafter is already present".to_string()
                    } else {
                        "refresh needed: the pinned drafter is missing or differs".to_string()
                    }),
                    OutputFormat::Json => serde_json::to_string(&value).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                };
            }
            if up_to_date {
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "drafting_refresh",
                    "refreshed": false,
                    "needed": false,
                    "drafter": file.name,
                    "destination": destination.to_string_lossy(),
                    "note": "the pinned drafter is already present with the pinned sha256",
                });
                return match output {
                    OutputFormat::Human => {
                        Ok("The drafter is up to date (pinned sha256 matches).".to_string())
                    }
                    OutputFormat::Json => serde_json::to_string(&value).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                };
            }
            if let Some(parent) = destination.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", parent.display()))
                })?;
            }
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| {
                    CmdError::new(2, format!("could not start async runtime: {error}"))
                })?;
            let token = CancellationToken::new();
            let outcome = runtime
                .block_on(async {
                    let downloader = Downloader::new(DownloadConfig::default())?;
                    downloader
                        .download(
                            DownloadRequest {
                                url: entry_url,
                                root: data_dir.clone(),
                                file: file.clone(),
                            },
                            &token,
                            |_event| {},
                        )
                        .await
                })
                .map_err(|error| {
                    CmdError::data(format!("could not refresh drafter {}: {error}", file.name))
                })?;
            let value = json!({
                "schema_version": 1,
                "ok": true,
                "kind": "drafting_refresh",
                "refreshed": true,
                "needed": true,
                "drafter": file.name,
                "data_dir": data_dir.to_string_lossy(),
                "destination": outcome.destination.to_string_lossy(),
                "bytes": outcome.bytes,
                "attempts": outcome.attempts,
                "pinned_sha256": file.sha256,
                "note": "downloaded the feed's pinned drafter and verified its sha256",
            });
            return match output {
                OutputFormat::Human => Ok(format!(
                    "refreshed {} ({} bytes, pinned sha256 verified)",
                    outcome.destination.display(),
                    outcome.bytes
                )),
                OutputFormat::Json => serde_json::to_string(&value)
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
            };
        }
        if let DraftingCommand::Fetch {
            if_needed,
            throttle,
            manifest,
            url,
            name,
            sha256,
            feed,
            signature,
        } = &args.command
        {
            let files_before = collect_drafter_files(&data_dir);
            let has_drafter = files_before
                .iter()
                .any(|(name, _)| name.to_ascii_lowercase().contains("dflash"));
            let needed = mode == "dflash2" && !has_drafter;
            if mode == "off" || (*if_needed && !needed) {
                let human = if mode == "off" {
                    "Drafting is off; nothing fetched.".to_string()
                } else {
                    format!("No drafter download needed (mode {mode}).")
                };
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "drafting_fetch",
                    "data_dir": data_dir.to_string_lossy(),
                    "mode": mode,
                    "needed": needed,
                    "fetched": false,
                    "skipped": true,
                    "files": [],
                });
                return match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&value).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                };
            }
            let _ = throttle;
            let entries = if let Some(feed_path) = feed {
                feed_entries(feed_path, signature.as_deref(), name.as_deref())?
            } else {
                fetch_entries(
                    manifest.as_deref(),
                    url.as_deref(),
                    name.as_deref(),
                    sha256.as_deref(),
                    &data_dir,
                )?
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| {
                    CmdError::new(2, format!("could not start async runtime: {error}"))
                })?;
            let mut fetched = Vec::new();
            for (file, entry_url, to) in entries {
                let destination = safe_destination(&data_dir, &to).map_err(|error| {
                    CmdError::data(format!("unsafe drafter destination: {error}"))
                })?;
                if let Some(parent) = destination.parent() {
                    fs::create_dir_all(parent).map_err(|error| {
                        CmdError::data(format!(
                            "could not create drafter folder {}: {error}",
                            parent.display()
                        ))
                    })?;
                }
                let request = DownloadRequest {
                    url: entry_url,
                    root: data_dir.clone(),
                    file,
                };
                let token = CancellationToken::new();
                let outcome = runtime
                    .block_on(async {
                        let downloader = Downloader::new(DownloadConfig::default())?;
                        downloader.download(request, &token, |_event| {}).await
                    })
                    .map_err(|error| {
                        CmdError::data(format!(
                            "could not fetch drafter {}: {error}",
                            destination.display()
                        ))
                    })?;
                fetched.push(json!({
                    "name": destination.file_name().and_then(|name| name.to_str()).unwrap_or(""),
                    "destination": outcome.destination.to_string_lossy(),
                    "bytes": outcome.bytes,
                    "resumed_from": outcome.resumed_from,
                    "attempts": outcome.attempts,
                }));
            }
            let human = fetched
                .iter()
                .map(|row| {
                    format!(
                        "fetched {} ({} bytes)",
                        row["destination"].as_str().unwrap_or("?"),
                        row["bytes"].as_u64().unwrap_or(0)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            let value = json!({
                "schema_version": 1,
                "ok": true,
                "kind": "drafting_fetch",
                "data_dir": data_dir.to_string_lossy(),
                "mode": mode,
                "needed": needed,
                "fetched": true,
                "skipped": false,
                "files": fetched,
                "note": "files came from the explicit manifest/url; the signed feed pinning path is not ported",
            });
            return match output {
                OutputFormat::Human => Ok(human),
                OutputFormat::Json => serde_json::to_string(&value)
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
            };
        }
        let files = collect_drafter_files(&data_dir);
        let has_drafter = files
            .iter()
            .any(|(name, _)| name.to_ascii_lowercase().contains("dflash"));
        let needed = mode == "dflash2" && !has_drafter;
        let human = if files.is_empty() {
            format!(
                "No drafter files found under {} (mode {mode}, needed: {}).",
                data_dir.display(),
                if needed { "yes" } else { "no" }
            )
        } else {
            let mut lines = vec![format!(
                "Drafting files under {} (mode {mode}, needed: {}):",
                data_dir.display(),
                if needed { "yes" } else { "no" }
            )];
            for (name, bytes) in &files {
                lines.push(format!("  {name}  {bytes} bytes"));
            }
            lines.join("\n")
        };
        let file_rows: Vec<Value> = files
            .iter()
            .map(|(name, bytes)| json!({"path": name, "bytes": bytes}))
            .collect();
        let value = json!({
            "schema_version": 1,
            "ok": true,
            "kind": "drafting_plan",
            "source": source,
            "data_dir": data_dir.to_string_lossy(),
            "mode": mode,
            "model": model_name,
            "family": family,
            "no_split": args.no_split,
            "needed": needed,
            "drafter_present": has_drafter,
            "files": file_rows,
            "note": "offline decision from local files only; the feed download plan is not ported",
        });
        match output {
            OutputFormat::Human => Ok(human),
            OutputFormat::Json => serde_json::to_string(&value)
                .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: DraftingArgs) -> ExitCode {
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

    fn base_args(
        data_dir: PathBuf,
        command: DraftingCommand,
        output: OutputFormat,
    ) -> DraftingArgs {
        DraftingArgs {
            command,
            data_dir: Some(data_dir),
            config: None,
            family: None,
            model: None,
            mode: None,
            no_split: false,
            output,
        }
    }

    fn run_on(platform: &Platform, args: DraftingArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn plan_finds_drafter_files_under_data_dir() {
        let root = std::env::temp_dir().join(format!("bitinf-a6-drafting-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("mtp")).unwrap();
        fs::write(root.join("mtp").join("dflash2-drafter.gguf"), b"drafter").unwrap();
        let args = DraftingArgs {
            mode: Some(ModeArg::Dflash2),
            ..base_args(root.clone(), DraftingCommand::Plan, OutputFormat::Json)
        };
        let (code, out, _) = run_on(&platform(), args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["mode"], "dflash2");
        assert_eq!(value["drafter_present"], true);
        assert_eq!(value["needed"], false);
        assert_eq!(value["files"][0]["path"], "mtp/dflash2-drafter.gguf");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn config_supplies_mode_and_data_dir() {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-drafting-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let data = root.join("data");
        fs::create_dir_all(&data).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/bin/engine", "tokenizer": "/tmp/tok", "args": [],
                "data_dir": data.to_string_lossy(), "drafting": "dflash2", "model_name": "Demo"
            }))
            .unwrap(),
        )
        .unwrap();
        let mut args = base_args(data, DraftingCommand::Inspect, OutputFormat::Json);
        args.config = Some(config);
        args.data_dir = None;
        let (code, out, _) = run_on(&platform(), args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["mode"], "dflash2");
        assert_eq!(value["model"], "Demo");
        assert_eq!(value["needed"], true);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn fetch_reports_skipped_when_not_dflash2() {
        let args = DraftingArgs {
            command: DraftingCommand::Fetch {
                if_needed: true,
                throttle: false,
                manifest: None,
                url: None,
                name: None,
                sha256: None,
                feed: None,
                signature: None,
            },
            data_dir: None,
            config: None,
            family: None,
            model: None,
            mode: Some(ModeArg::Mtp),
            no_split: false,
            output: OutputFormat::Json,
        };
        let (code, out, _) = run_on(&platform(), args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["skipped"], true);
        assert_eq!(value["fetched"], false);
    }

    #[test]
    fn fetch_downloads_manifest_file_from_localhost() {
        use std::io::{Read, Write};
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
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(5)));
                        let mut buffer = [0u8; 4096];
                        let _ = stream.read(&mut buffer);
                        let body = b"drafter-bytes";
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                        let _ = stream.flush();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        struct ServerGuard {
            stop: Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for ServerGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::SeqCst);
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
            }
        }
        let guard = ServerGuard {
            stop,
            handle: Some(server),
        };
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-drafting-fetch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let manifest = root.join("drafter.json");
        fs::write(
            &manifest,
            serde_json::to_string(&json!({
                "files": [{"name": "dflash2-demo.gguf", "url": format!("http://{addr}/dflash2-demo.gguf"), "bytes": 13, "sha256": "e".repeat(64)}]
            }))
            .unwrap(),
        )
        .unwrap();
        // Use a real hash of the served bytes so verification passes.
        let digest = bitinf_control::feed_fetch::sha256_hex(b"drafter-bytes");
        fs::write(
            &manifest,
            serde_json::to_string(&json!({
                "files": [{"name": "dflash2-demo.gguf", "url": format!("http://{addr}/dflash2-demo.gguf"), "bytes": 13, "sha256": digest}]
            }))
            .unwrap(),
        )
        .unwrap();
        let args = DraftingArgs {
            command: DraftingCommand::Fetch {
                if_needed: false,
                throttle: false,
                manifest: Some(manifest),
                url: None,
                name: None,
                sha256: None,
                feed: None,
                signature: None,
            },
            data_dir: Some(root.join("data")),
            config: None,
            family: None,
            model: None,
            mode: Some(ModeArg::Dflash2),
            no_split: false,
            output: OutputFormat::Json,
        };
        let (code, out, _) = run_on(&platform(), args);
        assert_eq!(code, 0, "{out}");
        drop(guard);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["fetched"], true);
        assert_eq!(value["files"][0]["bytes"], 13);
        assert_eq!(
            fs::read(root.join("data").join("dflash2").join("dflash2-demo.gguf")).unwrap(),
            b"drafter-bytes"
        );
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn fetch_uses_feed_drafter_pin_and_verifies_sha256() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let body = b"drafter-bytes";
        let digest = bitinf_control::feed_fetch::sha256_hex(body);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let server = std::thread::spawn(move || {
            while !stop_thread.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let mut buffer = [0u8; 4096];
                        let _ = stream.read(&mut buffer);
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                        let _ = stream.flush();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-drafting-feed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let feed = root.join("feed.json");
        fs::write(
            &feed,
            serde_json::to_string(&json!({
                "schema_version": 1, "feed": crate::a5_common::legacy_dash("updates"), "channel": "stable", "sequence": 1,
                "generated_at": "2026-11-06T00:00:00Z", "expires_at": null,
                "drafters": {"packages": [{
                    "name": "dflash2-demo.gguf", "version": "1",
                    "url": format!("http://{addr}/dflash2-demo.gguf"),
                    "size": body.len(), "sha256": digest,
                    "backends": ["cpu"], "notes": ""
                }]}
            }))
            .unwrap(),
        )
        .unwrap();
        let args = DraftingArgs {
            command: DraftingCommand::Fetch {
                if_needed: false,
                throttle: false,
                manifest: None,
                url: None,
                name: Some("dflash2-demo.gguf".into()),
                sha256: None,
                feed: Some(feed),
                signature: None,
            },
            data_dir: Some(root.join("data")),
            config: None,
            family: None,
            model: None,
            mode: Some(ModeArg::Dflash2),
            no_split: false,
            output: OutputFormat::Json,
        };
        let (code, out, _) = run_on(&platform(), args);
        stop.store(true, Ordering::SeqCst);
        let _ = server.join();
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["fetched"], true);
        assert_eq!(
            fs::read(root.join("data").join("dflash2").join("dflash2-demo.gguf")).unwrap(),
            body
        );
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn refresh_checks_and_downloads_pinned_feed_drafter() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let body = b"refreshed-drafter";
        let digest = bitinf_control::feed_fetch::sha256_hex(body);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let server = std::thread::spawn(move || {
            while !stop_thread.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let mut buffer = [0u8; 4096];
                        let _ = stream.read(&mut buffer);
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                        let _ = stream.flush();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-drafting-refresh-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let data = root.join("data");
        let feed = root.join("feed.json");
        fs::write(
            &feed,
            serde_json::to_string(&json!({
                "schema_version": 1, "feed": crate::a5_common::legacy_dash("updates"), "channel": "stable", "sequence": 1,
                "generated_at": "2026-11-06T00:00:00Z", "expires_at": null,
                "drafters": {"packages": [{
                    "name": "dflash2-demo.gguf", "version": "1",
                    "url": format!("http://{addr}/dflash2-demo.gguf"),
                    "size": body.len(), "sha256": digest,
                    "backends": ["cpu"], "notes": ""
                }]}
            }))
            .unwrap(),
        )
        .unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/x/engine", "tokenizer": "/x/tok", "args": [],
                "drafting": "mtp", "data_dir": data.to_string_lossy()
            }))
            .unwrap(),
        )
        .unwrap();
        let make_args = |check: bool| DraftingArgs {
            command: DraftingCommand::Refresh {
                config: config.clone(),
                check,
                feed: Some(feed.clone()),
                signature: None,
                name: Some("dflash2-demo.gguf".into()),
                backend: None,
            },
            data_dir: None,
            config: None,
            family: None,
            model: None,
            mode: None,
            no_split: false,
            output: OutputFormat::Json,
        };
        let (code, out, _) = run_on(&platform(), make_args(true));
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refresh"], true);
        assert_eq!(value["local_present"], false);

        let (code, out, _) = run_on(&platform(), make_args(false));
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refreshed"], true);
        assert_eq!(
            fs::read(data.join("dflash2").join("dflash2-demo.gguf")).unwrap(),
            body
        );

        let (code, out, _) = run_on(&platform(), make_args(true));
        assert_eq!(code, 0, "{out}");
        assert_eq!(
            serde_json::from_str::<Value>(&out).unwrap()["refresh"],
            false
        );
        stop.store(true, Ordering::SeqCst);
        let _ = server.join();
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn refresh_check_without_feed_uses_source_stamp_heuristic() {
        let root = std::env::temp_dir().join(format!(
            "bitinf-p0-drafting-heuristic-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let runtime = root.join("mtp-rt");
        fs::create_dir_all(&runtime).unwrap();
        fs::write(runtime.join("dense.bin"), b"dense").unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/x/engine", "tokenizer": "/x/tok",
                "args": ["--mtp", runtime.to_string_lossy()],
                "drafting": "mtp"
            }))
            .unwrap(),
        )
        .unwrap();
        let make_args = || DraftingArgs {
            command: DraftingCommand::Refresh {
                config: config.clone(),
                check: true,
                feed: None,
                signature: None,
                name: None,
                backend: None,
            },
            data_dir: Some(root.join("data")),
            config: None,
            family: None,
            model: None,
            mode: None,
            no_split: false,
            output: OutputFormat::Json,
        };
        // No stamp: treated as the person's own runtime.
        let (code, out, _) = run_on(&platform(), make_args());
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refresh"], false);
        assert!(value["reason"]
            .as_str()
            .unwrap()
            .contains("no setup source stamp"));

        // A stamp from earlier weights asks for refresh.
        fs::write(
            runtime.join(crate::a5_common::legacy_dot("drafter-source.json")),
            r#"{"source":"qwen4-bf16:2026-12-04"}"#,
        )
        .unwrap();
        let (code, out, _) = run_on(&platform(), make_args());
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refresh"], true);
        assert_eq!(value["heuristic"], true);

        // A recent failed-retry stamp blocks the refresh for 1800 seconds.
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        fs::write(
            runtime.join(crate::a5_common::legacy_dot("drafter-retry.json")),
            serde_json::to_string(&json!({"at": now, "why": "failed"})).unwrap(),
        )
        .unwrap();
        let (code, out, _) = run_on(&platform(), make_args());
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refresh"], false);
        assert!(value["reason"].as_str().unwrap().contains("1800"));

        // The current revision stamp is already up to date.
        let _ = fs::remove_file(runtime.join(crate::a5_common::legacy_dot("drafter-retry.json")));
        fs::write(
            runtime.join(crate::a5_common::legacy_dot("drafter-source.json")),
            r#"{"source":"qwen4-bf16:2026-12-07"}"#,
        )
        .unwrap();
        let (code, out, _) = run_on(&platform(), make_args());
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["refresh"], false);
        assert!(value["reason"].as_str().unwrap().contains("current"));
        let _ = fs::remove_dir_all(root);
    }
}
