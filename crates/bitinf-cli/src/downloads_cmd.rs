//! `bitinf downloads`: the background download queue (state file, add, pause,
//! resume, cancel, clear) plus offline manifest planning.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/downloads_cmd.py` and
//! `legacy_control/download_service.py` (queue at `<state_base>/downloads/
//! queue.json`), `download_files.py` (`plan_downloads`) and the ported
//! `bitinf_control::download_queue` / `downloader`.
//!
//! Live actions run the queue in this process: `add` and `resume` create a
//! `DownloadQueue`, wait for their items to reach a terminal state, and write
//! every progress snapshot back to the queue JSON. legacy's detached worker
//! process is not ported, so a command blocks until its transfer finishes.
//! `add` accepts either a download manifest JSON (files with explicit URL or
//! a shared `base_url`) or a scanned model folder plus `--base-url URL` for
//! the missing files. The ported `model_scan` has no catalog URLs, so a scan
//! without `--base-url` cannot name a source.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::{self, Platform};
use bitinf_control::download::{
    atomic_write_text, plan_downloads, read_download_spec, safe_destination, FileSpec, VerifyMode,
};
use bitinf_control::download_queue::{
    DownloadQueue, DownloadQueueConfig, DownloadSnapshot, QueueStatus,
};
use bitinf_control::downloader::{part_path, DownloadConfig, DownloadRequest, Downloader};
use bitinf_control::model_scan::{self, ScanOptions};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, CmdError, CmdResult, OutputFormat};

#[derive(Debug, Args)]
#[command(
    about = "List, add and control saved downloads (offline manifest planning plus a foreground queue)"
)]
#[command(
    after_help = "A foreground queue: add/resume run the ported DownloadQueue in this process and persist the queue JSON. The detached background worker (background ownership, `worker`) is not ported."
)]
pub struct DownloadsArgs {
    #[command(subcommand)]
    command: Option<DownloadsCommand>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
    /// Saved queue JSON (default: legacy_DOWNLOADS_STATE or <state_base>/downloads/queue.json)
    #[arg(long, value_name = "FILE", global = true)]
    state: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum DownloadsCommand {
    /// List every saved download item
    List,
    /// Show one saved download item by id
    Show {
        /// Download id
        id: String,
    },
    /// Show which files of a manifest are missing under --root (nothing is downloaded)
    Plan {
        /// Download manifest/spec JSON
        spec: PathBuf,
        /// Folder the manifest's relative destinations are resolved against
        #[arg(long, value_name = "DIR")]
        root: PathBuf,
        /// Also hash present files and compare their SHA-256
        #[arg(long)]
        verify_hash: bool,
    },
    /// Queue the missing files of a manifest JSON or a scanned model folder, then download them
    Add {
        /// Scanned model folder/file, or a download manifest JSON
        path: PathBuf,
        /// Where the files go (default: the manifest's root, else the scan's folder)
        #[arg(long, value_name = "DIR")]
        dest: Option<PathBuf>,
        /// Which build of the manifest/scan (default: the first)
        #[arg(long, default_value_t = 0)]
        build: usize,
        /// Also the optional files (accepted for legacy parity; this offline scan has no optional catalog)
        #[arg(long)]
        optional: bool,
        /// Stop the downloads when this process ends (accepted for parity; the queue is foreground)
        #[arg(long)]
        owner_pid: Option<i64>,
        /// Base URL for files that carry no explicit URL (joined with the file name)
        #[arg(long, value_name = "URL")]
        base_url: Option<String>,
    },
    /// Pause one download (queued -> paused; the partial `.part` stays)
    Pause {
        /// Download id
        id: String,
    },
    /// Resume a paused, failed or cancelled download and run it to completion
    Resume {
        /// Download id
        id: String,
        /// Stop the downloads when this process ends (accepted for parity)
        #[arg(long)]
        owner_pid: Option<i64>,
    },
    /// Cancel one download (--discard also removes its half-downloaded `.part` files)
    Cancel {
        /// Download id
        id: String,
        /// Also remove the half-downloaded pieces
        #[arg(long)]
        discard: bool,
    },
    /// Take finished (done, failed, cancelled) downloads off the list
    Clear,
}

/// legacy `paths.state_base()`: per-user state folder for downloads, tuning
/// and time-skip records.
pub(crate) fn state_base(platform: &Platform) -> PathBuf {
    if platform.windows {
        let local = platform
            .env_value("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join("AppData").join("Local"));
        local.join(crate::a5_common::legacy_title())
    } else {
        let base = platform
            .env_value("XDG_STATE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join(".local").join("state"));
        base.join(crate::a5_common::legacy_name())
    }
}

fn queue_path(platform: &Platform, explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("DOWNLOADS_STATE")) {
        return discovery::expand_tilde(Path::new(path), platform);
    }
    state_base(platform).join("downloads").join("queue.json")
}

fn read_queue(platform: &Platform, explicit: Option<&Path>) -> CmdResult<(Value, PathBuf)> {
    let path = queue_path(platform, explicit);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((
                json!({"schema_version": 1, "next_id": 1, "items": []}),
                path,
            ));
        }
        Err(error) => {
            return Err(CmdError::data(format!(
                "could not read download state {}: {error}",
                path.display()
            )))
        }
    };
    let mut value: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|error| {
            CmdError::data(format!(
                "download state {} is not valid JSON: {error}",
                path.display()
            ))
        })?;
    if !value.is_object() {
        return Err(CmdError::data(format!(
            "download state {} must contain a JSON object",
            path.display()
        )));
    }
    if !value.get("items").is_some_and(Value::is_array) {
        value["items"] = json!([]);
    }
    Ok((value, path))
}

fn save_queue(path: &Path, queue: &Value) -> CmdResult<()> {
    let mut text = serde_json::to_string_pretty(queue)
        .map_err(|error| CmdError::new(2, format!("could not encode queue JSON: {error}")))?;
    text.push('\n');
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CmdError::data(format!(
                    "could not create download state folder {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    atomic_write_text(path, &text).map_err(|error| {
        CmdError::data(format!(
            "could not write download state {}: {error}",
            path.display()
        ))
    })
}

fn items(queue: &Value) -> Vec<Value> {
    queue
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn id_of(item: &Value) -> String {
    match item.get("id") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    }
}

fn find_item<'a>(queue: &'a Value, id: &str) -> Option<&'a Value> {
    queue
        .get("items")
        .and_then(Value::as_array)?
        .iter()
        .find(|item| id_of(item) == id)
}

fn item_mut<'a>(queue: &'a mut Value, id: &str) -> Option<&'a mut Value> {
    queue
        .get_mut("items")
        .and_then(Value::as_array_mut)
        .and_then(|rows| rows.iter_mut().find(|item| id_of(item) == id))
}

fn gb(n: f64) -> String {
    if n >= 1e8 {
        format!("{:.1} GB", n / 1e9)
    } else {
        format!("{:.0} MB", n / 1e6)
    }
}

fn words(item: &Value) -> String {
    let state = item
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let percent = item.get("percent").and_then(Value::as_f64).unwrap_or(0.0) as i64;
    let done = item
        .get("done_bytes")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let total = item
        .get("total_bytes")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let title = item.get("title").and_then(Value::as_str).unwrap_or("");
    let mut line = format!(
        "{}  {:<9} {:>3}%  {} / {}  {}",
        id_of(item),
        state,
        percent,
        gb(done),
        gb(total),
        title
    );
    if matches!(state.as_str(), "running" | "verifying") {
        if item.get("phase").and_then(Value::as_str) == Some("verifying") {
            let current = item.get("current").and_then(Value::as_str).unwrap_or("");
            let vp = item
                .get("verify_percent")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            line.push_str(&format!("  Verifying {current} {vp:.0}%"));
        } else {
            let speed = item.get("speed_bps").and_then(Value::as_f64).unwrap_or(0.0);
            let eta = item.get("eta_s").and_then(Value::as_f64).unwrap_or(0.0);
            line.push_str(&format!("  {}/s", gb(speed)));
            if eta > 0.0 {
                line.push_str(&format!("  {:.0} min", (eta / 60.0).ceil()));
            }
        }
    }
    if let Some(error) = item.get("error").and_then(Value::as_str) {
        if !error.is_empty() {
            line.push_str(&format!("  ({error})"));
        }
    }
    line
}

fn encode(output: OutputFormat, value: Value, human: String) -> CmdResult<String> {
    match output {
        OutputFormat::Human => Ok(human),
        OutputFormat::Json => serde_json::to_string(&value)
            .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn new_item_id(queue: &Value) -> String {
    let base = format!("d{}", now_secs());
    let mut ident = base.clone();
    let mut suffix = 0u64;
    while find_item(queue, &ident).is_some() {
        suffix += 1;
        ident = format!("{base}-{suffix}");
    }
    ident
}

fn apply_rows(item: &mut Value, rows: &[&DownloadSnapshot]) {
    if rows.is_empty() {
        return;
    }
    let done: u64 = rows.iter().map(|row| row.downloaded_bytes).sum();
    let total: u64 = rows.iter().map(|row| row.total_bytes.unwrap_or(0)).sum();
    let all_done = rows.iter().all(|row| row.status == QueueStatus::Done);
    let state = if rows.iter().any(|row| row.status == QueueStatus::Failed) {
        "failed"
    } else if rows.iter().any(|row| row.status == QueueStatus::Cancelled) {
        "cancelled"
    } else if rows.iter().any(|row| row.status == QueueStatus::Running) {
        "running"
    } else if rows.iter().any(|row| row.status == QueueStatus::Queued) {
        "queued"
    } else if rows.iter().any(|row| row.status == QueueStatus::Paused) {
        "paused"
    } else if all_done {
        "done"
    } else {
        "queued"
    };
    item["state"] = json!(state);
    item["done_bytes"] = json!(done);
    if total > 0 {
        item["total_bytes"] = json!(total);
    }
    let item_total = item
        .get("total_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(total);
    let percent = if all_done {
        100
    } else if item_total > 0 {
        done.min(item_total)
            .saturating_mul(100)
            .checked_div(item_total)
            .unwrap_or(0)
            .min(99)
    } else {
        0
    };
    item["percent"] = json!(percent);
    item["attempts"] = json!(rows.iter().map(|row| row.attempts).sum::<usize>());
    item["error"] = rows
        .iter()
        .find_map(|row| row.error.clone())
        .map(|error| json!(error))
        .unwrap_or(Value::Null);
    if state != "running" {
        item["speed_bps"] = json!(0);
        item["eta_s"] = Value::Null;
    }
}

fn parse_stored_request(request: &Value) -> CmdResult<DownloadRequest> {
    let url = request
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| CmdError::data("stored download request has no url"))?
        .to_string();
    let root = request
        .get("root")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| CmdError::data("stored download request has no root"))?;
    let file_value = request
        .get("file")
        .cloned()
        .ok_or_else(|| CmdError::data("stored download request has no file"))?;
    let file: FileSpec = serde_json::from_value(file_value)
        .map_err(|error| CmdError::data(format!("stored download file is invalid: {error}")))?;
    Ok(DownloadRequest { url, root, file })
}

fn stored_requests(item: &Value) -> CmdResult<Vec<DownloadRequest>> {
    if let Some(rows) = item.get("requests").and_then(Value::as_array) {
        if rows.is_empty() {
            return Err(CmdError::data(format!(
                "download {} has no stored requests; it cannot be resumed",
                id_of(item)
            )));
        }
        return rows.iter().map(parse_stored_request).collect();
    }
    if let Some(request) = item.get("request") {
        return Ok(vec![parse_stored_request(request)?]);
    }
    Err(CmdError::data(format!(
        "download {} has no stored request (recorded by another tool); it cannot be resumed",
        id_of(item)
    )))
}

fn ensure_request_dirs(request: &DownloadRequest) -> CmdResult<()> {
    let target = request
        .file
        .to
        .clone()
        .unwrap_or_else(|| PathBuf::from(&request.file.name));
    let destination = safe_destination(&request.root, &target).map_err(|error| {
        CmdError::data(format!(
            "unsafe destination for {}: {error}",
            request.file.name
        ))
    })?;
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CmdError::data(format!(
                    "could not create download folder {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    Ok(())
}

fn state_of(item: &Value) -> &str {
    item.get("state").and_then(Value::as_str).unwrap_or("")
}

/// Run `requests` through the ported queue in this process, writing every
/// progress snapshot into the persisted queue JSON.
fn run_queue(
    path: &Path,
    queue: &Arc<Mutex<Value>>,
    requests: Vec<(String, DownloadRequest)>,
) -> CmdResult<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| CmdError::new(2, format!("could not start async runtime: {error}")))?;
    let mapping: Arc<Mutex<HashMap<u64, String>>> = Arc::new(Mutex::new(HashMap::new()));
    let callback_state = queue.clone();
    let callback_mapping = mapping.clone();
    let callback_path = path.to_path_buf();
    let outcome: CmdResult<()> = runtime.block_on(async {
        let downloader = Downloader::new(DownloadConfig::default())
            .map_err(|error| CmdError::data(format!("could not build the downloader: {error}")))?;
        let worker_queue = DownloadQueue::new(
            DownloadQueueConfig::default(),
            downloader,
            move |snapshot| {
                let Ok(mut values) = callback_state.lock() else {
                    return;
                };
                let Ok(map) = callback_mapping.lock() else {
                    return;
                };
                let mut grouped: std::collections::BTreeMap<String, Vec<&DownloadSnapshot>> =
                    std::collections::BTreeMap::new();
                for row in &snapshot.items {
                    if let Some(id) = map.get(&row.id) {
                        grouped.entry(id.clone()).or_default().push(row);
                    }
                }
                for (id, rows) in grouped {
                    if let Some(item) = item_mut(&mut values, &id) {
                        apply_rows(item, &rows);
                    }
                }
                let _ = save_queue(&callback_path, &values);
            },
        );
        let mut queue_ids = Vec::new();
        for (persistent_id, request) in requests {
            let queue_id = worker_queue
                .add(request)
                .map_err(|error| CmdError::data(format!("could not queue download: {error}")))?;
            if let Ok(mut map) = mapping.lock() {
                map.insert(queue_id, persistent_id);
            }
            queue_ids.push(queue_id);
        }
        for queue_id in queue_ids {
            worker_queue
                .wait_for_status(
                    queue_id,
                    &[
                        QueueStatus::Done,
                        QueueStatus::Failed,
                        QueueStatus::Cancelled,
                        QueueStatus::Paused,
                    ],
                )
                .await
                .map_err(|error| CmdError::data(format!("download queue failed: {error}")))?;
        }
        let _ = worker_queue.shutdown().await;
        Ok(())
    });
    outcome?;
    let values = queue
        .lock()
        .map_err(|_| CmdError::data("download state lock was poisoned"))?;
    save_queue(path, &values)
}

fn url_join(base: &str, name: &str) -> String {
    format!("{}/{}", base.trim_end_matches('/'), name)
}

struct AddPayload {
    root: PathBuf,
    title: String,
    files: Vec<(FileSpec, String)>,
    family: Option<String>,
    model: Option<String>,
}

fn parse_manifest(
    platform: &Platform,
    manifest_path: &Path,
    add: &AddInputs,
) -> CmdResult<AddPayload> {
    let (manifest, _) = crate::a5_common::read_json_file(manifest_path, "download manifest")?;
    let base_url = add.base_url.clone().or_else(|| {
        manifest
            .get("base_url")
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    let (title, files_value) =
        if let Some(builds) = manifest.get("builds").and_then(Value::as_array) {
            if builds.is_empty() {
                (
                    manifest.get("title").cloned(),
                    manifest.get("files").cloned(),
                )
            } else {
                let build = builds.get(add.build).ok_or_else(|| {
                    CmdError::input(format!(
                        "manifest has {} build(s); --build {} is out of range",
                        builds.len(),
                        add.build
                    ))
                })?;
                (
                    build
                        .get("title")
                        .cloned()
                        .or_else(|| manifest.get("title").cloned()),
                    build.get("files").cloned(),
                )
            }
        } else {
            (
                manifest.get("title").cloned(),
                manifest.get("files").cloned(),
            )
        };
    let files_value = files_value
        .and_then(|value| value.as_array().cloned())
        .ok_or_else(|| CmdError::input("download manifest needs a files array"))?;
    let root = match &add.dest {
        Some(dest) => discovery::expand_tilde(dest, platform),
        None => manifest
            .get("root")
            .and_then(Value::as_str)
            .map(|raw| {
                let raw_path = Path::new(raw);
                if raw_path.is_absolute() {
                    raw_path.to_path_buf()
                } else {
                    manifest_path
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(raw_path)
                }
            })
            .ok_or_else(|| {
                CmdError::input("download manifest needs root or --dest DIR (where the files go)")
            })?,
    };
    let mut files = Vec::new();
    for entry in &files_value {
        let file: FileSpec = serde_json::from_value(entry.clone())
            .map_err(|error| CmdError::input(format!("manifest file entry is invalid: {error}")))?;
        let url = entry
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| base_url.as_ref().map(|base| url_join(base, &file.name)))
            .ok_or_else(|| {
                CmdError::input(format!(
                    "manifest file {} has no url and no --base-url was given",
                    file.name
                ))
            })?;
        files.push((file, url));
    }
    if files.is_empty() {
        return Err(CmdError::input("download manifest lists no files"));
    }
    let title = title
        .and_then(|value| value.as_str().map(str::to_string))
        .or_else(|| {
            manifest
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| files[0].0.name.clone());
    Ok(AddPayload {
        root,
        title,
        files,
        family: manifest
            .get("family")
            .and_then(Value::as_str)
            .map(str::to_string),
        model: manifest
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

fn scanned_payload(platform: &Platform, add: &AddInputs) -> CmdResult<AddPayload> {
    let options = ScanOptions {
        verify: model_scan::VerifyMode::Size,
        dest: add.dest.clone(),
    };
    let scan = model_scan::scan_with_options(&add.path, &options);
    if !scan.ok {
        let message = scan
            .issues
            .iter()
            .map(|issue| issue.message.clone())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(CmdError::data(if message.is_empty() {
            "nothing to download".to_string()
        } else {
            message
        }));
    }
    if scan.missing.is_empty() {
        return Err(CmdError::data(
            "nothing to download: the scan found no missing files",
        ));
    }
    let base_url = add.base_url.clone().ok_or_else(|| {
        CmdError::input(
            "the ported model scan carries no catalog URLs; pass --base-url URL (joined with each missing file name) or use --manifest FILE",
        )
    })?;
    let root = match &add.dest {
        Some(dest) => discovery::expand_tilde(dest, platform),
        None => scan
            .write_to
            .clone()
            .or_else(|| scan.folder.clone())
            .unwrap_or_else(|| add.path.clone()),
    };
    let mut files = Vec::new();
    for missing in &scan.missing {
        let file = FileSpec {
            name: missing.name.clone(),
            to: Some(PathBuf::from(&missing.name)),
            bytes: missing.bytes.unwrap_or(0),
            sha256: None,
            alt_sha256: Vec::new(),
            key: None,
            role: Some(missing.role.words().to_string()),
        };
        let url = url_join(&base_url, &missing.name);
        files.push((file, url));
    }
    let name = add
        .path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model")
        .to_string();
    Ok(AddPayload {
        root,
        title: format!("missing files for {name}"),
        files,
        family: None,
        model: None,
    })
}

struct AddInputs {
    path: PathBuf,
    dest: Option<PathBuf>,
    build: usize,
    base_url: Option<String>,
}

fn build_add_payload(platform: &Platform, add: &AddInputs) -> CmdResult<AddPayload> {
    let is_manifest = add
        .path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    if is_manifest {
        parse_manifest(platform, &add.path, add)
    } else {
        scanned_payload(platform, add)
    }
}

fn add_items(
    _platform: &Platform,
    queue: &Arc<Mutex<Value>>,
    payload: AddPayload,
) -> CmdResult<(String, Vec<(String, DownloadRequest)>)> {
    let files: Vec<FileSpec> = payload.files.iter().map(|(file, _)| file.clone()).collect();
    let plan = plan_downloads(&payload.root, &files, VerifyMode::Size)
        .map_err(|error| CmdError::data(format!("could not plan downloads: {error}")))?;
    if plan.is_complete() {
        return Err(CmdError::data(format!(
            "nothing to download: all {} files are already present under {}",
            files.len(),
            payload.root.display()
        )));
    }
    let missing_names: Vec<String> = plan
        .missing
        .iter()
        .map(|entry| entry.file.name.clone())
        .collect();
    let mut values = queue
        .lock()
        .map_err(|_| CmdError::data("download state lock was poisoned"))?;
    if !values.get("items").is_some_and(Value::is_array) {
        values["items"] = json!([]);
    }
    let id = new_item_id(&values);
    let mut requests = Vec::new();
    let mut requests_json = Vec::new();
    for (file, url) in &payload.files {
        if !missing_names.contains(&file.name) {
            continue;
        }
        let target = file.to.clone().unwrap_or_else(|| PathBuf::from(&file.name));
        let destination = safe_destination(&payload.root, &target).map_err(|error| {
            CmdError::data(format!("unsafe destination for {}: {error}", file.name))
        })?;
        let request = DownloadRequest {
            url: url.clone(),
            root: payload.root.clone(),
            file: file.clone(),
        };
        requests_json.push(json!({
            "url": &request.url,
            "root": request.root.to_string_lossy(),
            "file": serde_json::to_value(&request.file)
                .map_err(|error| CmdError::new(2, format!("could not encode file spec: {error}")))?,
        }));
        let _ = destination;
        ensure_request_dirs(&request)?;
        requests.push((id.clone(), request));
    }
    let total: u64 = payload
        .files
        .iter()
        .filter(|(file, _)| missing_names.contains(&file.name))
        .map(|(file, _)| file.bytes)
        .sum();
    let item_files: Vec<Value> = payload
        .files
        .iter()
        .filter(|(file, _)| missing_names.contains(&file.name))
        .map(|(file, _)| {
            let target = file.to.clone().unwrap_or_else(|| PathBuf::from(&file.name));
            let destination = safe_destination(&payload.root, &target).ok();
            json!({
                "name": file.name,
                "to": destination.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "bytes": file.bytes,
                "sha256": file.sha256,
                "state": "queued",
                "done_bytes": 0,
                "total_bytes": file.bytes,
                "phase": null,
                "verify_done": 0,
            })
        })
        .collect();
    let first_request = requests_json.first().cloned().unwrap_or(Value::Null);
    let item = json!({
        "id": id,
        "title": payload.title,
        "state": "queued",
        "created": now_secs() as f64,
        "family": payload.family,
        "model": payload.model,
        "files": item_files,
        "requests": requests_json,
        "request": first_request,
        "done_bytes": 0,
        "total_bytes": total,
        "speed_bps": 0,
        "eta_s": null,
        "percent": 0,
        "phase": null,
        "current": null,
        "error": null,
        "attempts": 0,
    });
    values["items"]
        .as_array_mut()
        .expect("items checked above")
        .push(item);
    let next = values
        .get("next_id")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    values["next_id"] = json!(next + 1);
    drop(values);
    Ok((id, requests))
}

fn execute(
    platform: &Platform,
    args: DownloadsArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        match args.command.unwrap_or(DownloadsCommand::List) {
            DownloadsCommand::List => {
                let (queue, path) = read_queue(platform, args.state.as_deref())?;
                let rows: Vec<Value> = items(&queue);
                let human = if rows.is_empty() {
                    "No downloads.".to_string()
                } else {
                    rows.iter().map(words).collect::<Vec<_>>().join("\n")
                };
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "downloads",
                        "queue": path.to_string_lossy(),
                        "items": rows,
                    }),
                    human,
                )
            }
            DownloadsCommand::Show { id } => {
                let (queue, path) = read_queue(platform, args.state.as_deref())?;
                let item = find_item(&queue, &id)
                    .ok_or_else(|| CmdError::data(format!("no download {id}")))?;
                let human = match output {
                    OutputFormat::Human => words(item),
                    OutputFormat::Json => String::new(),
                };
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download",
                        "queue": path.to_string_lossy(),
                        "item": item,
                    }),
                    human,
                )
            }
            DownloadsCommand::Plan {
                spec,
                root,
                verify_hash,
            } => {
                let spec_label = spec.display().to_string();
                let spec = read_download_spec(&spec).map_err(|error| {
                    CmdError::data(format!(
                        "could not read download spec {spec_label}: {error}"
                    ))
                })?;
                let verify = if verify_hash {
                    VerifyMode::Sha256
                } else {
                    VerifyMode::Size
                };
                let plan = plan_downloads(&root, &spec.files, verify).map_err(|error| {
                    CmdError::data(format!(
                        "could not plan downloads under {}: {error}",
                        root.display()
                    ))
                })?;
                let missing: Vec<Value> = plan
                    .missing
                    .iter()
                    .map(|entry| {
                        json!({
                            "name": entry.file.name,
                            "to": entry.file.to.as_ref().map(|p| p.to_string_lossy().into_owned()),
                            "destination": entry.destination.to_string_lossy(),
                            "bytes": entry.file.bytes,
                            "reason": format!("{:?}", entry.reason),
                        })
                    })
                    .collect();
                let human = if plan.is_complete() {
                    format!(
                        "All {} files present under {}.",
                        plan.present.len(),
                        root.display()
                    )
                } else {
                    let mut lines = Vec::new();
                    for entry in &plan.missing {
                        lines.push(format!(
                            "missing  {}  {} bytes  {}",
                            entry.file.name,
                            entry.file.bytes,
                            entry.destination.display()
                        ));
                    }
                    lines.push(format!(
                        "{} missing file(s), {} bytes total",
                        plan.missing.len(),
                        plan.total_missing_bytes
                    ));
                    lines.join("\n")
                };
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_plan",
                        "root": root.to_string_lossy(),
                        "present": plan.present,
                        "missing": missing,
                        "total_missing_bytes": plan.total_missing_bytes,
                        "complete": plan.is_complete(),
                    }),
                    human,
                )
            }
            DownloadsCommand::Add {
                path,
                dest,
                build,
                optional,
                owner_pid,
                base_url,
            } => {
                let _ = (optional, owner_pid);
                let (queue, queue_path) = read_queue(platform, args.state.as_deref())?;
                let inputs = AddInputs {
                    path,
                    dest,
                    build,
                    base_url,
                };
                let payload = build_add_payload(platform, &inputs)?;
                let root_display = payload.root.clone();
                let shared = Arc::new(Mutex::new(queue));
                let (id, requests) = add_items(platform, &shared, payload)?;
                {
                    let values = shared
                        .lock()
                        .map_err(|_| CmdError::data("download state lock was poisoned"))?;
                    save_queue(&queue_path, &values)?;
                }
                run_queue(&queue_path, &shared, requests)?;
                let values = shared
                    .lock()
                    .map_err(|_| CmdError::data("download state lock was poisoned"))?;
                let item = find_item(&values, &id)
                    .cloned()
                    .ok_or_else(|| CmdError::data("queued download disappeared from state"))?;
                let human = format!(
                    "Queued {}: {} bytes to {} ({})",
                    item["title"].as_str().unwrap_or(&id),
                    item["total_bytes"].as_u64().unwrap_or(0),
                    root_display.display(),
                    item["state"].as_str().unwrap_or("?")
                );
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_add",
                        "queue": queue_path.to_string_lossy(),
                        "item": item,
                    }),
                    human,
                )
            }
            DownloadsCommand::Pause { id } => {
                let (mut queue, path) = read_queue(platform, args.state.as_deref())?;
                let item = item_mut(&mut queue, &id)
                    .ok_or_else(|| CmdError::data(format!("no download {id}")))?;
                match state_of(item) {
                    "queued" | "running" => {
                        item["state"] = json!("paused");
                        item["speed_bps"] = json!(0);
                        item["eta_s"] = Value::Null;
                    }
                    other => {
                        return Err(CmdError::data(format!(
                            "download {id} is {other} and cannot be paused"
                        )))
                    }
                }
                let item = item.clone();
                save_queue(&path, &queue)?;
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_pause",
                        "queue": path.to_string_lossy(),
                        "item": item,
                    }),
                    words(&item),
                )
            }
            DownloadsCommand::Resume { id, owner_pid } => {
                let _ = owner_pid;
                let (queue, path) = read_queue(platform, args.state.as_deref())?;
                let item = find_item(&queue, &id)
                    .cloned()
                    .ok_or_else(|| CmdError::data(format!("no download {id}")))?;
                let state = state_of(&item).to_string();
                if !matches!(state.as_str(), "paused" | "failed" | "cancelled") {
                    return Err(CmdError::data(format!(
                        "download {id} is {state} and cannot be resumed"
                    )));
                }
                let requests = stored_requests(&item)?;
                for request in &requests {
                    ensure_request_dirs(request)?;
                }
                let shared = Arc::new(Mutex::new(queue));
                {
                    let mut values = shared
                        .lock()
                        .map_err(|_| CmdError::data("download state lock was poisoned"))?;
                    if let Some(target) = item_mut(&mut values, &id) {
                        target["state"] = json!("queued");
                        target["error"] = Value::Null;
                    }
                    save_queue(&path, &values)?;
                }
                let batch = requests
                    .into_iter()
                    .map(|request| (id.clone(), request))
                    .collect();
                run_queue(&path, &shared, batch)?;
                let values = shared
                    .lock()
                    .map_err(|_| CmdError::data("download state lock was poisoned"))?;
                let item = find_item(&values, &id)
                    .cloned()
                    .ok_or_else(|| CmdError::data(format!("no download {id}")))?;
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_resume",
                        "queue": path.to_string_lossy(),
                        "item": item,
                    }),
                    format!("{id}: {}", item["state"].as_str().unwrap_or("?")),
                )
            }
            DownloadsCommand::Cancel { id, discard } => {
                let (mut queue, path) = read_queue(platform, args.state.as_deref())?;
                let item_before = find_item(&queue, &id)
                    .cloned()
                    .ok_or_else(|| CmdError::data(format!("no download {id}")))?;
                match state_of(&item_before) {
                    "queued" | "paused" | "running" | "failed" => {}
                    other => {
                        return Err(CmdError::data(format!(
                            "download {id} is {other} and cannot be cancelled"
                        )))
                    }
                }
                let requests = stored_requests(&item_before).unwrap_or_default();
                {
                    let item = item_mut(&mut queue, &id).expect("found above");
                    item["state"] = json!("cancelled");
                    item["speed_bps"] = json!(0);
                    item["eta_s"] = Value::Null;
                }
                let mut discarded = Vec::new();
                if discard {
                    for request in &requests {
                        let target = request
                            .file
                            .to
                            .clone()
                            .unwrap_or_else(|| PathBuf::from(&request.file.name));
                        if let Ok(destination) = safe_destination(&request.root, &target) {
                            if let Ok(part) = part_path(&destination) {
                                if fs::symlink_metadata(&part).is_ok() {
                                    fs::remove_file(&part).map_err(|error| {
                                        CmdError::data(format!(
                                            "could not remove {}: {error}",
                                            part.display()
                                        ))
                                    })?;
                                    discarded.push(part.to_string_lossy().into_owned());
                                }
                            }
                        }
                    }
                }
                let item = item_mut(&mut queue, &id).expect("found above").clone();
                save_queue(&path, &queue)?;
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_cancel",
                        "queue": path.to_string_lossy(),
                        "item": item,
                        "discarded": discarded,
                    }),
                    format!("{id}: cancelled"),
                )
            }
            DownloadsCommand::Clear => {
                let (mut queue, path) = read_queue(platform, args.state.as_deref())?;
                let rows = queue
                    .get_mut("items")
                    .and_then(Value::as_array_mut)
                    .ok_or_else(|| CmdError::data("download state has no items array"))?;
                let before = rows.len();
                rows.retain(|item| !matches!(state_of(item), "done" | "failed" | "cancelled"));
                let cleared = before - rows.len();
                save_queue(&path, &queue)?;
                encode(
                    output,
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "download_clear",
                        "queue": path.to_string_lossy(),
                        "cleared": cleared,
                    }),
                    format!("Removed {cleared} finished downloads from the list."),
                )
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: DownloadsArgs) -> ExitCode {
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
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::JoinHandle;

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_on(platform: &Platform, args: DownloadsArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn temp(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "bitinf-a6-downloads-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    struct MockServer {
        url: String,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockServer {
        fn start(body: &'static [u8]) -> Self {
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
            Self {
                url: format!("http://{addr}"),
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn missing_queue_lists_no_downloads() {
        let root = temp("empty");
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::List),
                output: OutputFormat::Human,
                state: Some(root.join("queue.json")),
            },
        );
        assert_eq!(code, 0);
        assert_eq!(out.trim(), "No downloads.");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn list_and_show_read_saved_queue() {
        let root = temp("list");
        let queue = root.join("queue.json");
        fs::write(
            &queue,
            r#"{"schema_version":1,"items":[{"id":"d7","state":"done","percent":100,"done_bytes":2000000,"total_bytes":2000000,"title":"Demo"}]}"#,
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::List),
                output: OutputFormat::Human,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0);
        assert!(out.contains("d7  done"), "{out}");
        assert!(out.contains("2 MB / 2 MB  Demo"), "{out}");
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Show { id: "d7".into() }),
                output: OutputFormat::Json,
                state: Some(queue),
            },
        );
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["id"], "d7");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn unknown_id_is_a_data_error() {
        let root = temp("unknown");
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Show { id: "9".into() }),
                output: OutputFormat::Json,
                state: Some(root.join("queue.json")),
            },
        );
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no download 9"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn plan_reports_missing_files_only() {
        let root = temp("plan");
        let spec = root.join("spec.json");
        let data = root.join("data");
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("have.bin"), b"abc").unwrap();
        fs::write(
            &spec,
            r#"{"files":[{"name":"have.bin","bytes":3},{"name":"need.bin","bytes":10}]}"#,
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Plan {
                    spec,
                    root: data,
                    verify_hash: false,
                }),
                output: OutputFormat::Json,
                state: None,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["present"], json!(["have.bin"]));
        assert_eq!(value["missing"][0]["name"], "need.bin");
        assert_eq!(value["total_missing_bytes"], 10);
        assert_eq!(value["complete"], false);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn add_downloads_manifest_file_from_localhost_and_persists_done() {
        let server = MockServer::start(b"hello");
        let root = temp("add");
        let manifest = root.join("manifest.json");
        let dest = root.join("data");
        fs::write(
            &manifest,
            serde_json::to_string(&json!({
                "title": "Demo download",
                "files": [{"name": "a.bin", "bytes": 5, "url": format!("{}/a.bin", server.url)}]
            }))
            .unwrap(),
        )
        .unwrap();
        let queue = root.join("queue.json");
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Add {
                    path: manifest,
                    dest: Some(dest.clone()),
                    build: 0,
                    optional: false,
                    owner_pid: None,
                    base_url: None,
                }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["state"], "done", "{out}");
        assert_eq!(value["item"]["percent"], 100);
        assert_eq!(fs::read(dest.join("a.bin")).unwrap(), b"hello");
        let saved: Value = serde_json::from_str(&fs::read_to_string(&queue).unwrap()).unwrap();
        assert_eq!(saved["items"][0]["state"], "done");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn pause_resume_cancel_discard_and_clear() {
        let server = MockServer::start(b"resumed");
        let root = temp("live");
        let data = root.join("data");
        let queue = root.join("queue.json");
        let request = json!({
            "url": format!("{}/r.bin", server.url),
            "root": data.to_string_lossy(),
            "file": {"name": "r.bin", "bytes": 7}
        });
        fs::write(
            &queue,
            serde_json::to_string(&json!({
                "schema_version": 1, "next_id": 4,
                "items": [
                    {"id":"d1","title":"paused one","state":"paused","request":request,
                     "done_bytes":0,"total_bytes":7,"percent":0},
                    {"id":"d2","title":"cancelled one","state":"queued","request":request,
                     "done_bytes":0,"total_bytes":7,"percent":0}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Resume {
                    id: "d1".into(),
                    owner_pid: None,
                }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["state"], "done");
        assert_eq!(fs::read(data.join("r.bin")).unwrap(), b"resumed");

        // A queued item can be paused; a done item cannot.
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Pause { id: "d2".into() }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["state"], "paused");
        let (code, _, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Pause { id: "d1".into() }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 5);

        // Cancel --discard removes the half-downloaded `.part`.
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("r.bin.part"), b"half").unwrap();
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Cancel {
                    id: "d2".into(),
                    discard: true,
                }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["state"], "cancelled");
        assert_eq!(value["discarded"].as_array().unwrap().len(), 1);
        assert!(!data.join("r.bin.part").exists());

        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Clear),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["cleared"], 2);
        let saved: Value = serde_json::from_str(&fs::read_to_string(&queue).unwrap()).unwrap();
        assert_eq!(saved["items"].as_array().unwrap().len(), 0);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn unreadable_target_file_fails_and_is_persisted() {
        let server = MockServer::start(b"hello");
        let root = temp("fail");
        let manifest = root.join("manifest.json");
        fs::write(
            &manifest,
            serde_json::to_string(&json!({
                "files": [{"name": "a.bin", "bytes": 5, "sha256": "0".repeat(64), "url": format!("{}/a.bin", server.url)}]
            }))
            .unwrap(),
        )
        .unwrap();
        let queue = root.join("queue.json");
        let (code, out, _) = run_on(
            &platform(),
            DownloadsArgs {
                command: Some(DownloadsCommand::Add {
                    path: manifest,
                    dest: Some(root.join("data")),
                    build: 0,
                    optional: false,
                    owner_pid: None,
                    base_url: None,
                }),
                output: OutputFormat::Json,
                state: Some(queue.clone()),
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["item"]["state"], "failed", "{out}");
        assert!(value["item"]["error"].as_str().is_some());
        let _ = fs::remove_dir_all(root);
    }
}
