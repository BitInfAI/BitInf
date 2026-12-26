//! `bitinf update`: fetch a release feed, print the update plan, and
//! optionally stage offered packages into an explicit directory.
//!
//! The default is safe: fetch + plan only. `--dry-run` forces that mode even
//! when `--download-dir` is also supplied. Staging uses the resumable,
//! checksum-verifying downloader from `bitinf_control::downloader`; nothing is
//! unpacked, replaced, or installed.

use std::fmt;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::download::{DownloadError, FileSpec};
use bitinf_control::downloader::{
    CancellationToken, DownloadConfig, DownloadRequest, Downloader, DownloaderError,
};
use bitinf_control::feed::{version_key, FeedError};
use bitinf_control::feed_fetch::{
    fetch_feed, plan_update, FeedFetchError, FeedVerifier, FetchOptions, InstalledEngine,
    UpdateContext, UpdatePlan, UpdateStatus, VerificationOutcome,
};
use bitinf_control::feed_verify::Ed25519FeedVerifier;
use bitinf_control::inspect_extra::{
    read_component_package, scan_component_packages, BITINF_ENGINE_COMPONENT_ID,
};
use bitinf_control::installer::{
    self, InstallContext, InstallError, InstallErrorKind, InstallPlan, InstallStatus,
    InstallerState, StepStatus,
};
use clap::Args;
use serde_json::Value;

/// Arguments for `bitinf update`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct UpdateArgs {
    /// Feed URL, or a directory-style source (https, or loopback http)
    #[arg(long, value_name = "URL")]
    pub feed: String,
    /// Print the update plan only; never download (the default)
    #[arg(long)]
    pub dry_run: bool,
    /// Stage offered packages into DIR with size/SHA-256 verification; nothing is installed
    #[arg(long, value_name = "DIR")]
    pub download_dir: Option<PathBuf>,
    /// Component folder used for local version detection and --apply (required with --apply)
    #[arg(long, value_name = "DIR")]
    pub components_dir: Option<PathBuf>,
    /// Apply the offered engine package with bitinf_control::installer (requires --components-dir)
    #[arg(long, requires = "components_dir")]
    pub apply: bool,
    /// Accept a feed without a verified Ed25519 signature (local testing only)
    #[arg(long)]
    pub accept_unverified: bool,
}

#[derive(Debug)]
enum UpdateCommandError {
    Fetch(FeedFetchError),
    Plan(FeedError),
    CreateDir {
        path: PathBuf,
        source: io::Error,
    },
    Output(io::Error),
    DownloaderCreate(DownloaderError),
    MissingChecksum {
        item: String,
    },
    Downloader {
        item: String,
        source: DownloaderError,
    },
    Install {
        phase: &'static str,
        source: InstallError,
    },
}

fn install_exit_code(error: &InstallError) -> u8 {
    match &error.kind {
        InstallErrorKind::InvalidPlan(_)
        | InstallErrorKind::UnsupportedArchive(_)
        | InstallErrorKind::UnsafeArchive(_)
        | InstallErrorKind::Verification(_)
        | InstallErrorKind::Manifest(_)
        | InstallErrorKind::Integrity(_)
        | InstallErrorKind::Mismatch { .. }
        | InstallErrorKind::InvalidRequest(_)
        | InstallErrorKind::RollbackUnavailable(_) => 5,
        InstallErrorKind::Busy(_)
        | InstallErrorKind::InvalidState(_)
        | InstallErrorKind::Io { .. }
        | InstallErrorKind::Download(_)
        | InstallErrorKind::TestStart(_) => 6,
    }
}

impl UpdateCommandError {
    fn exit_code(&self) -> u8 {
        match self {
            Self::Fetch(error) => u8::try_from(error.exit_code()).unwrap_or(5),
            Self::Plan(error) => u8::try_from(error.exit_code()).unwrap_or(5),
            Self::DownloaderCreate(_) => 6,
            Self::MissingChecksum { .. } => 5,
            Self::Downloader { source, .. } => downloader_exit_code(source),
            Self::Install { source, .. } => install_exit_code(source),
            Self::CreateDir { .. } => 6,
            Self::Output(_) => 2,
        }
    }
}

fn downloader_exit_code(error: &DownloaderError) -> u8 {
    match error {
        DownloaderError::Download(
            DownloadError::InvalidSpec(_)
            | DownloadError::UnsafePath(_)
            | DownloadError::SizeMismatch { .. }
            | DownloadError::Checksum { .. },
        ) => 5,
        DownloaderError::Download(DownloadError::Io(_))
        | DownloaderError::Http(_)
        | DownloaderError::HttpStatus { .. }
        | DownloaderError::InvalidResponse(_)
        | DownloaderError::Cancelled
        | DownloaderError::RetriesExhausted { .. }
        | DownloaderError::VerificationTask(_) => 6,
    }
}

impl fmt::Display for UpdateCommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fetch(error)
                if matches!(
                    error,
                    FeedFetchError::Verification(_) | FeedFetchError::MissingSignature { .. }
                ) =>
            {
                write!(f, "update feed verification failed: {error}")
            }
            Self::Fetch(error) => write!(f, "could not read update feed: {error}"),
            Self::Plan(error) => write!(f, "could not build update plan: {}", error.message()),
            Self::CreateDir { path, source } => {
                write!(
                    f,
                    "could not create staging directory {}: {source}",
                    path.display()
                )
            }
            Self::Output(error) => write!(f, "could not write output: {error}"),
            Self::DownloaderCreate(error) => {
                write!(f, "could not prepare downloader: {error}")
            }
            Self::MissingChecksum { item } => {
                write!(
                    f,
                    "refusing to stage {item}: the feed has no SHA-256 for it"
                )
            }
            Self::Downloader { item, source } => {
                write!(f, "could not stage {item}: {source}")
            }
            Self::Install { phase, source } => {
                write!(f, "installer {phase} failed: {source}")
            }
        }
    }
}

impl std::error::Error for UpdateCommandError {}

fn status_word(status: UpdateStatus) -> &'static str {
    match status {
        UpdateStatus::NotInFeed => "not-in-feed",
        UpdateStatus::NoneForThisPc => "none-for-this-pc",
        UpdateStatus::Install => "install",
        UpdateStatus::Current => "current",
        UpdateStatus::Available => "available",
        UpdateStatus::UnknownInstalled => "unknown-installed",
    }
}

fn verification_text(verification: &VerificationOutcome) -> String {
    match verification {
        VerificationOutcome::Verified { method, key_id } => {
            format!("verified ({method:?}, key_id {key_id})")
        }
        VerificationOutcome::Unverified { reason } => format!("unverified ({reason})"),
    }
}

fn installed_versions_text(context: &UpdateContext) -> String {
    let mut parts = Vec::new();
    match &context.installed_engine {
        Some(engine) => parts.push(format!("engine {}", engine.version)),
        None => parts.push("engine not detected".to_string()),
    }
    match &context.installed_control {
        Some(control) => parts.push(format!("Control {control}")),
        None => parts.push("Control not detected".to_string()),
    }
    match &context.installed_app {
        Some(app) => parts.push(format!("app {app}")),
        None => parts.push("app not detected".to_string()),
    }
    if let Some(runtime) = &context.runtime_version {
        parts.push(format!("runtime {runtime}"));
    }
    parts.join(", ")
}

struct PlanDisplay<'a> {
    verification: &'a VerificationOutcome,
    payload_bytes: usize,
    signature_bytes: Option<usize>,
    will_stage: bool,
    download_dir: Option<&'a Path>,
    apply_components_dir: Option<&'a Path>,
    apply_dry_run: bool,
}

/// Render the human update plan. This is a pure function of the feed plan,
/// local context, verification outcome and chosen action.
fn format_update_plan(
    plan: &UpdatePlan,
    context: &UpdateContext,
    display: PlanDisplay<'_>,
) -> String {
    let verification = display.verification;
    let payload_bytes = display.payload_bytes;
    let signature_bytes = display.signature_bytes;
    let will_stage = display.will_stage;
    let download_dir = display.download_dir;
    let apply_components_dir = display.apply_components_dir;
    let apply_dry_run = display.apply_dry_run;
    let mut out = String::new();
    out.push_str("Update plan\n");
    let _ = writeln!(out, "  source: {}", plan.source);
    let _ = writeln!(
        out,
        "  channel: {} | sequence: {} | generated: {}",
        plan.channel, plan.feed_sequence, plan.generated_at
    );
    let _ = writeln!(
        out,
        "  feed verification: {} | payload: {} bytes | signature: {}",
        verification_text(verification),
        payload_bytes,
        signature_bytes
            .map(|bytes| format!("{bytes} bytes"))
            .unwrap_or_else(|| "none".to_string())
    );
    let _ = writeln!(
        out,
        "  local context: platform={} | backend={} | installed versions: {}",
        context.platform,
        context.backend,
        installed_versions_text(context)
    );

    let _ = writeln!(out, "  engine: {}", status_word(plan.engine.status));
    match &plan.engine.installed {
        Some(installed) => {
            let _ = writeln!(
                out,
                "    installed: {} ({}-{}-{})",
                installed.version, installed.platform, installed.backend, installed.variant
            );
        }
        None => out.push_str("    installed: none\n"),
    }
    if let Some(offered) = &plan.engine.offered {
        let _ = writeln!(out, "    offered: {}", offered.label());
        let _ = writeln!(out, "    download: {} bytes", plan.engine.download_bytes);
    } else {
        out.push_str("    offered: none\n");
    }
    if let Some(note) = &plan.engine.note {
        let _ = writeln!(out, "    note: {note}");
    }
    for reason in &plan.engine.reasons {
        let _ = writeln!(out, "    skipped: {reason}");
    }

    let _ = writeln!(out, "  control: {}", status_word(plan.control.status));
    let _ = writeln!(
        out,
        "    installed: {}",
        plan.control.installed.as_deref().unwrap_or("none")
    );
    if let Some(offered) = &plan.control.offered {
        let _ = writeln!(out, "    offered: {}", offered.label());
        let _ = writeln!(out, "    download: {} bytes", plan.control.download_bytes);
    } else {
        out.push_str("    offered: none\n");
    }

    let _ = writeln!(out, "  app: {}", status_word(plan.app.status));
    let _ = writeln!(
        out,
        "    installed: {}",
        plan.app.installed.as_deref().unwrap_or("none")
    );
    let _ = writeln!(
        out,
        "    offered: {}",
        plan.app.offered_version.as_deref().unwrap_or("none")
    );
    if let Some(entry) = &plan.app.entry {
        let _ = writeln!(
            out,
            "    download: {} bytes ({})",
            plan.app.download_bytes, entry.url
        );
    }
    if !plan.app.notes.is_empty() {
        let _ = writeln!(out, "    notes: {}", plan.app.notes);
    }

    if plan.pending_changes.is_empty() {
        out.push_str("  pending changes: none\n");
    } else {
        out.push_str("  pending changes:\n");
        for change in &plan.pending_changes {
            let _ = writeln!(out, "    - {change}");
        }
    }

    if let Some(dir) = apply_components_dir {
        let dry_run_word = if apply_dry_run { "yes" } else { "no" };
        if matches!(
            plan.engine.status,
            UpdateStatus::Install | UpdateStatus::Available
        ) {
            if let Some(offered) = &plan.engine.offered {
                let _ = writeln!(
                    out,
                    "  apply: engine {} via installer into {} (dry-run: {dry_run_word})",
                    offered.version,
                    dir.display()
                );
            }
        } else {
            let _ = writeln!(
                out,
                "  apply: no engine package to install (engine status: {}; dry-run: {dry_run_word})",
                status_word(plan.engine.status)
            );
        }
    }
    if will_stage {
        let dir = download_dir
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "?".to_string());
        if apply_components_dir.is_some() {
            let _ = writeln!(
                out,
                "  staging: download packages into {dir} (no installation)"
            );
        } else {
            let _ = writeln!(out, "  mode: stage downloads into {dir} (no installation)");
        }
    } else if apply_components_dir.is_some() {
        // The apply line already states the mode and whether it is a dry run.
    } else if download_dir.is_some() {
        out.push_str("  mode: dry-run (no files written or downloaded)\n");
    } else {
        out.push_str("  mode: dry-run (the default; pass --download-dir DIR to stage packages)\n");
    }
    out
}

/// Resolve a package URL found in `feed_source` against the feed document URL.
fn resolve_asset_url(feed_source: &str, location: &str) -> String {
    let location = location.trim();
    if location.contains("://") {
        return location.to_string();
    }
    let Some(scheme_end) = feed_source.find("://") else {
        return location.to_string();
    };
    let after_scheme = &feed_source[scheme_end + 3..];
    let host_end = after_scheme
        .find('/')
        .map(|index| scheme_end + 3 + index)
        .unwrap_or(feed_source.len());
    if let Some(rest) = location.strip_prefix("//") {
        return format!("{}://{rest}", &feed_source[..scheme_end]);
    }
    if location.starts_with('/') {
        return format!("{}{location}", &feed_source[..host_end]);
    }
    let path = &feed_source[host_end..];
    let dir = match path.rfind('/') {
        Some(index) => &path[..index],
        None => "",
    };
    format!("{}{dir}/{location}", &feed_source[..host_end])
}

fn sanitize_token(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn staged_file_name(kind: &str, location: &str, version: &str, format_hint: &str) -> String {
    let path_part = location.split(['?', '#']).next().unwrap_or("");
    let tail = path_part.rsplit('/').next().unwrap_or("");
    let sanitized_tail = sanitize_token(tail);
    let mut clean = sanitized_tail.trim_matches('.').to_string();
    if clean.is_empty() {
        let sanitized_version = sanitize_token(version);
        let mut fallback = sanitized_version.trim_matches('.').to_string();
        let extension = format_hint.trim_start_matches('.').trim();
        if !extension.is_empty() {
            if !fallback.is_empty() {
                fallback.push('.');
            }
            fallback.push_str(&sanitize_token(extension));
        }
        clean = if fallback.is_empty() {
            "package".to_string()
        } else {
            fallback
        };
    }
    format!("{kind}-{clean}")
}

struct DownloadItem {
    kind: &'static str,
    version: String,
    url: String,
    file_name: String,
    bytes: u64,
    sha256: String,
}

fn staged_items(plan: &UpdatePlan, feed_source: &str) -> Vec<DownloadItem> {
    let mut items = Vec::new();
    if matches!(
        plan.engine.status,
        UpdateStatus::Install | UpdateStatus::Available
    ) {
        if let Some(pkg) = &plan.engine.offered {
            items.push(DownloadItem {
                kind: "engine",
                version: pkg.version.clone(),
                url: resolve_asset_url(feed_source, &pkg.url),
                file_name: staged_file_name("engine", &pkg.url, &pkg.version, &pkg.format),
                bytes: pkg.size,
                sha256: pkg.sha256.clone(),
            });
        }
    }
    if plan.control.status == UpdateStatus::Available {
        if let Some(pkg) = &plan.control.offered {
            items.push(DownloadItem {
                kind: "control",
                version: pkg.version.clone(),
                url: resolve_asset_url(feed_source, &pkg.url),
                file_name: staged_file_name("control", &pkg.url, &pkg.version, &pkg.format),
                bytes: pkg.size,
                sha256: pkg.sha256.clone(),
            });
        }
    }
    if plan.app.status == UpdateStatus::Available {
        if let Some(entry) = &plan.app.entry {
            let version = plan.app.offered_version.clone().unwrap_or_default();
            items.push(DownloadItem {
                kind: "app",
                version,
                url: resolve_asset_url(feed_source, &entry.url),
                file_name: staged_file_name("app", &entry.url, "", ""),
                bytes: entry.size.max(0) as u64,
                sha256: entry.sha256.clone(),
            });
        }
    }
    items
}

async fn stage_downloads<W: Write>(
    plan: &UpdatePlan,
    feed_source: &str,
    directory: &Path,
    stdout: &mut W,
) -> Result<(), UpdateCommandError> {
    fs::create_dir_all(directory).map_err(|source| UpdateCommandError::CreateDir {
        path: directory.to_path_buf(),
        source,
    })?;
    let items = staged_items(plan, feed_source);
    if items.is_empty() {
        writeln!(stdout, "  staging: nothing to download").map_err(UpdateCommandError::Output)?;
        return Ok(());
    }
    let downloader =
        Downloader::new(DownloadConfig::default()).map_err(UpdateCommandError::DownloaderCreate)?;
    for item in items {
        let label = format!("{} {}", item.kind, item.version);
        if item.sha256.trim().is_empty() {
            return Err(UpdateCommandError::MissingChecksum { item: label });
        }
        let request = DownloadRequest::new(
            item.url,
            directory,
            FileSpec {
                name: item.file_name,
                to: None,
                bytes: item.bytes,
                sha256: Some(item.sha256),
                alt_sha256: Vec::new(),
                key: None,
                role: Some(item.kind.to_string()),
            },
        );
        let cancellation = CancellationToken::new();
        let outcome = downloader
            .download(request, &cancellation, |_| {})
            .await
            .map_err(|source| UpdateCommandError::Downloader {
                item: label.clone(),
                source,
            })?;
        writeln!(
            stdout,
            "  staged {label} -> {} ({} bytes, hash verified: {})",
            outcome.destination.display(),
            outcome.bytes,
            if outcome.hash_verified { "yes" } else { "no" }
        )
        .map_err(UpdateCommandError::Output)?;
    }
    Ok(())
}

/// Locally detected legacy component versions. Every field is `None` when
/// there is no readable local evidence; nothing is guessed.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct LocalVersions {
    engine: Option<InstalledEngine>,
    control: Option<String>,
    app: Option<String>,
}

fn safe_child_name(path: &Path) -> bool {
    let mut components = path.components();
    matches!(components.next(), Some(std::path::Component::Normal(_)))
        && components.next().is_none()
}

fn engine_from_installer_state(
    root: &Path,
    platform: &str,
    backend: &str,
) -> Option<InstalledEngine> {
    let context = InstallContext::new(root);
    let state = InstallerState::load(&context).ok()?;
    let folder_name = state.active_folder("engine")?;
    let folder_path = Path::new(folder_name);
    if !safe_child_name(folder_path) {
        return None;
    }
    let package = read_component_package(
        &root.join("engine").join(folder_path),
        BITINF_ENGINE_COMPONENT_ID,
    )
    .ok()?;
    if package.platform != platform || package.backend != backend {
        return None;
    }
    Some(InstalledEngine {
        version: package.version,
        platform: package.platform,
        backend: package.backend,
        variant: package.variant,
    })
}

fn engine_from_component_scan(
    root: &Path,
    platform: &str,
    backend: &str,
) -> Option<InstalledEngine> {
    let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
    let mut candidates: Vec<_> = scan
        .packages
        .into_iter()
        .filter(|package| package.platform == platform && package.backend == backend)
        .collect();
    candidates.sort_by(|left, right| {
        let left_key = version_key(&left.version).unwrap_or([0; 4]);
        let right_key = version_key(&right.version).unwrap_or([0; 4]);
        right_key
            .cmp(&left_key)
            .then_with(|| left.root.cmp(&right.root))
    });
    candidates
        .into_iter()
        .next()
        .map(|package| InstalledEngine {
            version: package.version,
            platform: package.platform,
            backend: package.backend,
            variant: package.variant,
        })
}

fn detect_installed_engine(root: &Path, platform: &str, backend: &str) -> Option<InstalledEngine> {
    engine_from_installer_state(root, platform, backend)
        .or_else(|| engine_from_component_scan(root, platform, backend))
}

fn active_control_version(root: &Path) -> Option<String> {
    let control_dir = root.join("control");
    let bytes = fs::read(control_dir.join("active.json")).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let object = value.as_object()?;
    let version = object
        .get("version")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())?;
    let folder = object
        .get("folder")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())?;
    let folder_path = Path::new(folder);
    if !safe_child_name(folder_path) || !control_dir.join(folder_path).is_dir() {
        return None;
    }
    Some(version.to_string())
}

fn newest_control_version(root: &Path) -> Option<String> {
    let entries = fs::read_dir(root.join("control")).ok()?;
    let mut versions: Vec<(String, [u64; 4])> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_dir() {
                return None;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let key = version_key(&name).ok()?;
            Some((name, key))
        })
        .collect();
    versions.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    versions.into_iter().next().map(|(name, _)| name)
}

fn detect_installed_control(root: &Path) -> Option<String> {
    active_control_version(root).or_else(|| newest_control_version(root))
}

fn detect_local_versions(
    root: &Path,
    platform: &str,
    backend: &str,
    app_version: Option<&str>,
) -> LocalVersions {
    LocalVersions {
        engine: detect_installed_engine(root, platform, backend),
        control: detect_installed_control(root),
        app: app_version
            .filter(|version| !version.is_empty())
            .map(str::to_string),
    }
}

fn install_status_word(status: InstallStatus) -> &'static str {
    match status {
        InstallStatus::Installed => "installed",
        InstallStatus::UpToDate => "up-to-date",
        InstallStatus::RolledBack => "rolled-back",
        InstallStatus::Pinned => "pinned",
        InstallStatus::Unpinned => "unpinned",
        InstallStatus::DryRun => "dry-run",
    }
}

fn step_status_word(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Planned => "planned",
        StepStatus::Completed => "completed",
        StepStatus::Skipped => "skipped",
        StepStatus::Failed => "failed",
    }
}

async fn apply_engine<W: Write>(
    plan: &UpdatePlan,
    feed_source: &str,
    components_dir: &Path,
    dry_run: bool,
    stdout: &mut W,
) -> Result<(), UpdateCommandError> {
    if !matches!(
        plan.engine.status,
        UpdateStatus::Install | UpdateStatus::Available
    ) {
        writeln!(
            stdout,
            "  installer: no engine package to apply (engine status: {})",
            status_word(plan.engine.status)
        )
        .map_err(UpdateCommandError::Output)?;
        return Ok(());
    }
    let Some(mut package) = plan.engine.offered.clone() else {
        writeln!(
            stdout,
            "  installer: no engine package to apply (none offered)"
        )
        .map_err(UpdateCommandError::Output)?;
        return Ok(());
    };
    package.url = resolve_asset_url(feed_source, &package.url);
    let install_plan = InstallPlan::from_engine_package(&package).map_err(|source| {
        UpdateCommandError::Install {
            phase: "plan",
            source,
        }
    })?;
    let context = InstallContext::new(components_dir).with_dry_run(dry_run);
    let result = installer::install(&context, &install_plan)
        .await
        .map_err(|source| UpdateCommandError::Install {
            phase: "apply",
            source,
        })?;
    writeln!(
        stdout,
        "  installer: engine {} status {} | changed {} | dry-run {}",
        result.version,
        install_status_word(result.status),
        result.changed,
        result.dry_run
    )
    .map_err(UpdateCommandError::Output)?;
    let steps: Vec<String> = result
        .steps
        .iter()
        .map(|step| format!("{}={}", step.kind.as_str(), step_status_word(step.status)))
        .collect();
    writeln!(stdout, "    steps: {}", steps.join(" ")).map_err(UpdateCommandError::Output)?;
    if let Some(active_folder) = &result.active_folder {
        writeln!(stdout, "    active folder: {active_folder}")
            .map_err(UpdateCommandError::Output)?;
    }
    if let Some(note) = &result.note {
        writeln!(stdout, "    note: {note}").map_err(UpdateCommandError::Output)?;
    }
    Ok(())
}

struct FeedTrust<'a> {
    verifier: Option<&'a dyn FeedVerifier>,
    options: FetchOptions,
}

struct ExecuteOptions<'a> {
    dry_run: bool,
    download_dir: Option<&'a Path>,
    apply_components_dir: Option<&'a Path>,
}

async fn execute_with_verifier<W: Write, E: Write>(
    source: &str,
    context: &UpdateContext,
    options: &ExecuteOptions<'_>,
    trust: &FeedTrust<'_>,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let dry_run = options.dry_run;
    let download_dir = options.download_dir;
    let apply_components_dir = options.apply_components_dir;
    let result: Result<(), UpdateCommandError> = async {
        let fetched = fetch_feed(
            source,
            Some(context.platform.as_str()),
            trust.verifier,
            &trust.options,
        )
        .await
        .map_err(UpdateCommandError::Fetch)?;
        let plan = plan_update(&fetched.feed, context).map_err(UpdateCommandError::Plan)?;
        let will_stage = !dry_run && download_dir.is_some();
        let report = format_update_plan(
            &plan,
            context,
            PlanDisplay {
                verification: &fetched.verification,
                payload_bytes: fetched.payload_bytes,
                signature_bytes: fetched.signature_bytes,
                will_stage,
                download_dir,
                apply_components_dir,
                apply_dry_run: dry_run,
            },
        );
        writeln!(stdout, "{report}").map_err(UpdateCommandError::Output)?;
        if will_stage {
            let directory = download_dir.expect("will_stage implies a directory");
            stage_downloads(&plan, &fetched.feed.source, directory, stdout).await?;
        }
        if let Some(components_dir) = apply_components_dir {
            apply_engine(&plan, &fetched.feed.source, components_dir, dry_run, stdout).await?;
        }
        stdout.flush().map_err(UpdateCommandError::Output)?;
        Ok(())
    }
    .await;
    match result {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(stderr, "bitinf: update: {error}");
            error.exit_code()
        }
    }
}

async fn execute_with_context<W: Write, E: Write>(
    source: &str,
    context: &UpdateContext,
    options: &ExecuteOptions<'_>,
    accept_unverified: bool,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let verifier = if accept_unverified {
        None
    } else {
        Some(Ed25519FeedVerifier::bitinf_shipped())
    };
    let trust = FeedTrust {
        verifier: verifier
            .as_ref()
            .map(|verifier| verifier as &dyn FeedVerifier),
        options: FetchOptions {
            require_signature: !accept_unverified,
            ..FetchOptions::default()
        },
    };
    execute_with_verifier(source, context, options, &trust, stdout, stderr).await
}

fn host_platform() -> String {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-arm64".to_string()
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "macos-x86_64".to_string()
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "linux-x86_64".to_string()
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "linux-aarch64".to_string()
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x86_64".to_string()
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64")
    )))]
    {
        format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
    }
}

fn host_backend(platform: &str) -> String {
    if platform.starts_with("macos") {
        "metal".to_string()
    } else {
        "cpu".to_string()
    }
}

fn host_update_context(components_dir: Option<&Path>) -> UpdateContext {
    let platform = host_platform();
    let backend = host_backend(&platform);
    let platform_view = Platform::current();
    let root = match components_dir {
        Some(path) => discovery::expand_tilde(path, &platform_view),
        None => discovery::expand_tilde(&discovery::components_dir(&platform_view), &platform_view),
    };
    let app_version = platform_view.env_value(&crate::a5_common::legacy_env("APP_VERSION"));
    let local = detect_local_versions(&root, &platform, &backend, app_version);
    UpdateContext {
        platform,
        backend,
        installed_engine: local.engine,
        installed_control: local.control.clone(),
        installed_app: local.app,
        runtime_version: local.control,
        nvidia_driver: None,
    }
}

/// Run `bitinf update`. Exit codes: 0 success, 2 output/runtime failure,
/// 5 validation or verification failure, 6 network/transport/staging failure.
pub fn run(args: UpdateArgs) -> ExitCode {
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("bitinf: update: could not start runtime: {error}");
            return ExitCode::from(2);
        }
    };
    let context = host_update_context(args.components_dir.as_deref());
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    let apply_components_dir = if args.apply {
        args.components_dir.as_deref()
    } else {
        None
    };
    let options = ExecuteOptions {
        dry_run: args.dry_run,
        download_dir: args.download_dir.as_deref(),
        apply_components_dir,
    };
    let code = runtime.block_on(execute_with_context(
        &args.feed,
        &context,
        &options,
        args.accept_unverified,
        &mut stdout,
        &mut stderr,
    ));
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bitinf_control::feed::Feed;
    use bitinf_control::feed_fetch::sha256_hex;
    use bitinf_control::feed_fetch::{InstalledEngine, VerificationMethod};
    use bitinf_control::feed_verify::{Ed25519FeedVerifier, PinnedKeys};
    use clap::{Parser, Subcommand};
    use serde_json::{json, Value};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("bitinf-update-test-{}-{id}", process::id()));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        command: TestCommand,
    }

    #[derive(Subcommand)]
    enum TestCommand {
        Update(UpdateArgs),
    }

    #[test]
    fn parses_update_flags_like_the_root_cli() {
        let cli = TestCli::try_parse_from([
            "bitinf",
            "update",
            "--feed",
            "https://example.test/feed.json",
        ])
        .unwrap();
        let TestCommand::Update(args) = cli.command;
        assert_eq!(args.feed, "https://example.test/feed.json");
        assert!(!args.dry_run);
        assert_eq!(args.download_dir, None);
        assert_eq!(args.components_dir, None);
        assert!(!args.apply);
        assert!(!args.accept_unverified);

        let cli = TestCli::try_parse_from([
            "bitinf",
            "update",
            "--feed",
            "http://127.0.0.1:9000",
            "--dry-run",
            "--download-dir",
            "stage",
        ])
        .unwrap();
        let TestCommand::Update(args) = cli.command;
        assert_eq!(args.feed, "http://127.0.0.1:9000");
        assert!(args.dry_run);
        assert_eq!(args.download_dir.as_deref(), Some(Path::new("stage")));
        assert!(!args.apply);
        assert!(!args.accept_unverified);

        let cli = TestCli::try_parse_from([
            "bitinf",
            "update",
            "--feed",
            "http://127.0.0.1:9000",
            "--apply",
            "--components-dir",
            "components",
            "--dry-run",
        ])
        .unwrap();
        let TestCommand::Update(args) = cli.command;
        assert!(args.apply);
        assert_eq!(
            args.components_dir.as_deref(),
            Some(Path::new("components"))
        );
        assert!(args.dry_run);
        assert!(
            TestCli::try_parse_from(["bitinf", "update", "--feed", "x", "--apply"]).is_err(),
            "--apply requires an explicit --components-dir"
        );

        let cli = TestCli::try_parse_from([
            "bitinf",
            "update",
            "--feed",
            "http://127.0.0.1:9000",
            "--accept-unverified",
        ])
        .unwrap();
        let TestCommand::Update(args) = cli.command;
        assert!(args.accept_unverified);

        assert!(TestCli::try_parse_from(["bitinf", "update"]).is_err());
    }

    fn execute_options<'a>(
        dry_run: bool,
        download_dir: Option<&'a Path>,
        apply: Option<&'a Path>,
    ) -> ExecuteOptions<'a> {
        ExecuteOptions {
            dry_run,
            download_dir,
            apply_components_dir: apply,
        }
    }

    fn test_context() -> UpdateContext {
        UpdateContext {
            platform: "linux-x86_64".to_string(),
            backend: "cuda".to_string(),
            installed_engine: Some(InstalledEngine {
                version: "0.2.11".to_string(),
                platform: "linux-x86_64".to_string(),
                backend: "cuda".to_string(),
                variant: "cuda12".to_string(),
            }),
            installed_control: Some("0.2.8".to_string()),
            installed_app: Some("0.2.9-beta".to_string()),
            runtime_version: Some("0.2.8".to_string()),
            nvidia_driver: Some("570.0".to_string()),
        }
    }

    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    // Deterministic fixture: seed [0x42; 32], key_id 3097e2dee2cb4a34. The
    // signature covers SIGNED_FEED byte-for-byte (serde_json sorted keys).
    const TEST_KEY_ID: &str = "3097e2dee2cb4a34";
    const TEST_PUBLIC_B64: &str = "IVL40Zt5HSRFMkLhXy6rbLfP+ntqXtMAl5YOBpiB2xI=";
    fn signed_feed() -> Vec<u8> {
        let mut out = br#"{"channel":"stable","control":{"packages":[{"entry":""#.to_vec();
        out.extend_from_slice(crate::a5_common::legacy_name().as_bytes());
        out.extend_from_slice(br#".py","format":"tar.gz","installed_bytes":20,"platform":"linux-x86_64","sha256":"9d53d84b8c3865a2482f7300ba0d23b399b88548b24216c64e0821bf45fe4019","size":11,"url":"control.tar.gz"}],"version":"0.2.9"},"engine":{"packages":[{"archs":["sm_86"],"backend":"cuda","build_id":"build-0.2.12","format":"tar.gz","installed_bytes":20,"manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","min_driver":{"nvidia":"570.0"},"min_runtime":"0.1.40","notes":"","platform":"linux-x86_64","sha256":"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824","size":5,"url":"/engine.bin","variant":"cuda13","version":"0.2.12"}]},"expires_at":null,"generated_at":"2026-11-06T00:00:00Z","schema_version":1,"sequence":7}"#);
        out
    }
    const SIGNED_FEED_SIGNATURE: &[u8] = br#"{"alg":"ed25519","key_id":"3097e2dee2cb4a34","value":"zPgoYJqx4CDhUbdt3skovJN0pGEA5rGjwu1hhXIAVHtGlO1b/4yJYnvZU+9BHl9LYR/wLNyLSS3IsbxJP7HbAA=="}"#;

    fn test_verifier() -> Ed25519FeedVerifier {
        let mut keys = PinnedKeys::new();
        keys.insert_base64(TEST_KEY_ID, TEST_PUBLIC_B64).unwrap();
        Ed25519FeedVerifier::new(keys)
    }

    fn feed_value(asset_url: &str, asset_bytes: &[u8]) -> Value {
        let sha = sha256_hex(asset_bytes);
        let control_bytes = b"controldata";
        let control_sha = sha256_hex(control_bytes);
        json!({
            "schema_version": 1,
            "channel": "stable",
            "sequence": 7,
            "generated_at": "2026-11-06T00:00:00Z",
            "expires_at": null,
            "engine": {
                "packages": [{
                    "version": "0.2.12",
                    "platform": "linux-x86_64",
                    "backend": "cuda",
                    "variant": "cuda13",
                    "archs": ["sm_86"],
                    "min_driver": {"nvidia": "570.0"},
                    "min_runtime": "0.1.40",
                    "build_id": "build-0.2.12",
                    "format": "tar.gz",
                    "url": asset_url,
                    "size": asset_bytes.len(),
                    "sha256": sha,
                    "manifest_sha256": SHA_B,
                    "installed_bytes": 20,
                    "notes": ""
                }]
            },
            "control": {
                "version": "0.2.9",
                "packages": [{
                    "platform": "linux-x86_64",
                    "format": "tar.gz",
                    "url": "control.tar.gz",
                    "size": control_bytes.len(),
                    "sha256": control_sha,
                    "installed_bytes": 20,
                    "entry": "control.py"
                }]
            }
        })
    }

    fn plan_rendering_is_pure_and_reports_plan_and_dry_run() {
        let doc = feed_value("/engine.tar.gz", b"hello");
        let feed = Feed::parse(
            doc.to_string().as_bytes(),
            "http://127.0.0.1:9999/feed.json",
            "",
        )
        .unwrap();
        let context = test_context();
        let plan = plan_update(&feed, &context).unwrap();
        let verification = VerificationOutcome::Unverified {
            reason: "no feed verifier was supplied".to_string(),
        };
        let report = format_update_plan(
            &plan,
            &context,
            PlanDisplay {
                verification: &verification,
                payload_bytes: 123,
                signature_bytes: Some(45),
                will_stage: false,
                download_dir: Some(Path::new("stage")),
                apply_components_dir: None,
                apply_dry_run: false,
            },
        );
        assert!(report.contains("Update plan\n"));
        assert!(report.contains("  source: http://127.0.0.1:9999/feed.json\n"));
        assert!(report.contains("  feed verification: unverified (no feed verifier was supplied)"));
        assert!(report.contains(
            "  local context: platform=linux-x86_64 | backend=cuda | installed versions: engine 0.2.11, Control 0.2.8, app 0.2.9-beta, runtime 0.2.8"
        ));
        assert!(report.contains("  engine: available\n"));
        assert!(report.contains("    offered: 0.2.12 linux-x86_64-cuda-cuda13\n"));
        assert!(report.contains("    download: 5 bytes\n"));
        assert!(report.contains("  control: available\n"));
        assert!(report.contains("  app: not-in-feed\n"));
        assert!(report.contains("  pending changes:\n    - engine 0.2.11 -> 0.2.12\n"));
        assert!(report.contains("    - Control 0.2.8 -> 0.2.9\n"));
        assert!(report.contains("  mode: dry-run (no files written or downloaded)\n"));

        let verified = VerificationOutcome::Verified {
            method: VerificationMethod::Ed25519,
            key_id: "test-key".to_string(),
        };
        assert!(verification_text(&verified).contains("verified (Ed25519, key_id test-key)"));
    }

    #[test]
    fn asset_urls_and_staged_file_names_are_resolved_safely() {
        assert_eq!(
            resolve_asset_url("https://example.test/releases/feed.json", "engine.tar.gz"),
            "https://example.test/releases/engine.tar.gz"
        );
        assert_eq!(
            resolve_asset_url("https://example.test/feed.json", "/engine.tar.gz"),
            "https://example.test/engine.tar.gz"
        );
        assert_eq!(
            resolve_asset_url("http://127.0.0.1:9000/feed.json", "//cdn.test/e.bin"),
            "http://cdn.test/e.bin"
        );
        assert_eq!(
            resolve_asset_url("http://127.0.0.1:9000/feed.json", "https://cdn.test/e.bin"),
            "https://cdn.test/e.bin"
        );
        assert_eq!(
            staged_file_name(
                "engine",
                "https://cdn.test/path/../e.bin?x=1",
                "0.2.12",
                "tar.gz"
            ),
            "engine-e.bin"
        );
        assert_eq!(
            staged_file_name("engine", "", "0.2.12", "tar.gz"),
            "engine-0.2.12.tar.gz"
        );
        assert_eq!(
            staged_file_name("app", "https://cdn.test/", "", ""),
            "app-package"
        );
    }

    async fn start_mock(
        routes: Vec<(String, Vec<u8>)>,
        request_count: usize,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            for _ in 0..request_count {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let mut request = Vec::new();
                let mut buffer = [0u8; 1024];
                loop {
                    match socket.read(&mut buffer).await {
                        Ok(0) | Err(_) => break,
                        Ok(read) => {
                            request.extend_from_slice(&buffer[..read]);
                            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                                break;
                            }
                        }
                    }
                }
                let text = String::from_utf8_lossy(&request);
                let path = text.split_whitespace().nth(1).unwrap_or("");
                let body = routes
                    .iter()
                    .find(|(route, _)| route == path)
                    .map(|(_, body)| body.clone());
                let (status, reason, body) = match body {
                    Some(body) => (200, "OK", body),
                    None => (404, "Not Found", b"not found".to_vec()),
                };
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(&body).await;
                let _ = socket.shutdown().await;
            }
        });
        (format!("http://{address}"), handle)
    }

    #[tokio::test]
    async fn dry_run_fetches_feed_but_writes_no_files() {
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), signed_feed()),
                ("/feed.json.sig".to_string(), SIGNED_FEED_SIGNATURE.to_vec()),
            ],
            2,
        )
        .await;
        let verifier = test_verifier();
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_verifier(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(true, Some(temp.path()), None),
            &FeedTrust {
                verifier: Some(&verifier),
                options: FetchOptions::default(),
            },
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        let stdout = String::from_utf8(stdout).unwrap();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert!(stdout.contains("engine: available"));
        assert!(stdout.contains("feed verification: verified (Ed25519, key_id 3097e2dee2cb4a34)"));
        assert!(stdout.contains("mode: dry-run"));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn staging_downloads_offered_package_into_explicit_directory() {
        let asset = b"hello".to_vec();
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), signed_feed()),
                ("/feed.json.sig".to_string(), SIGNED_FEED_SIGNATURE.to_vec()),
                ("/engine.bin".to_string(), asset.clone()),
                ("/control.tar.gz".to_string(), b"controldata".to_vec()),
            ],
            4,
        )
        .await;
        let verifier = test_verifier();
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_verifier(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(false, Some(temp.path()), None),
            &FeedTrust {
                verifier: Some(&verifier),
                options: FetchOptions::default(),
            },
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        let stdout = String::from_utf8(stdout).unwrap();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stdout.contains("mode: stage downloads into"));
        assert!(stdout.contains("feed verification: verified (Ed25519, key_id 3097e2dee2cb4a34)"));
        assert!(stdout.contains("staged engine 0.2.12"));
        assert!(stdout.contains("hash verified: yes"));
        assert_eq!(
            fs::read(temp.path().join("engine-engine.bin")).unwrap(),
            asset
        );
    }

    #[tokio::test]
    async fn missing_feed_returns_network_exit_code_and_readable_error() {
        let (base, handle) = start_mock(vec![], 1).await;
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_context(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(false, None, None),
            false,
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 6);
        assert!(stdout.is_empty());
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("bitinf: update: could not read update feed"));
        assert!(stderr.contains("HTTP 404"));
    }

    #[tokio::test]
    async fn strict_default_rejects_unsigned_feed_and_writes_nothing() {
        let (base, handle) = start_mock(vec![("/feed.json".to_string(), signed_feed())], 2).await;
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_context(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(false, Some(temp.path()), None),
            false,
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 6);
        assert!(stdout.is_empty());
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("bitinf: update: update feed verification failed"));
        assert!(stderr.contains("signature file"));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn strict_default_rejects_signature_from_key_outside_shipped_set() {
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), signed_feed()),
                ("/feed.json.sig".to_string(), SIGNED_FEED_SIGNATURE.to_vec()),
            ],
            2,
        )
        .await;
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_context(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(true, Some(temp.path()), None),
            false,
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 5);
        assert!(stdout.is_empty());
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("update feed verification failed"));
        assert!(stderr.contains("this PC does not trust"));
        assert!(stderr.contains(TEST_KEY_ID));
    }

    #[tokio::test]
    async fn invalid_signature_is_rejected_with_validation_exit_code() {
        let mut bad_sig = SIGNED_FEED_SIGNATURE.to_vec();
        let marker = b"\"value\":\"z";
        let position = bad_sig
            .windows(marker.len())
            .position(|window| window == marker)
            .unwrap();
        bad_sig[position + b"\"value\":\"".len()] = b'A';
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), signed_feed()),
                ("/feed.json.sig".to_string(), bad_sig),
            ],
            2,
        )
        .await;
        let verifier = test_verifier();
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_verifier(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(false, Some(temp.path()), None),
            &FeedTrust {
                verifier: Some(&verifier),
                options: FetchOptions::default(),
            },
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 5);
        assert!(stdout.is_empty());
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("bitinf: update: update feed verification failed"));
        assert!(stderr.contains("the update feed is not trusted"));
        assert!(stderr.contains("does not match the signed content"));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn tampered_payload_under_valid_signature_is_rejected() {
        let mut tampered = signed_feed();
        let position = tampered
            .windows(b"\"sequence\":7".len())
            .position(|window| window == b"\"sequence\":7")
            .unwrap();
        tampered[position + b"\"sequence\":".len()] = b'8';
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), tampered),
                ("/feed.json.sig".to_string(), SIGNED_FEED_SIGNATURE.to_vec()),
            ],
            2,
        )
        .await;
        let verifier = test_verifier();
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_verifier(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(true, Some(temp.path()), None),
            &FeedTrust {
                verifier: Some(&verifier),
                options: FetchOptions::default(),
            },
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 5);
        assert!(stdout.is_empty());
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("update feed verification failed"));
        assert!(stderr.contains("the signature does not match the signed content"));
    }

    #[tokio::test]
    async fn accept_unverified_allows_unsigned_feed_for_local_testing() {
        let (base, handle) = start_mock(vec![("/feed.json".to_string(), signed_feed())], 2).await;
        let temp = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_context(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(true, Some(temp.path()), None),
            true,
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
        assert!(stderr.is_empty());
        let stdout = String::from_utf8(stdout).unwrap();
        assert!(stdout.contains("feed verification: unverified"));
        assert!(stdout.contains("engine: available"));
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    fn write_engine_manifest(dir: &Path, version: &str, platform: &str, backend: &str) {
        let engine = b"#!/bin/sh\necho test\n";
        let manifest = json!({
            "schema_version": 1,
            "id": crate::a5_common::legacy_dash("engine"),
            "name": crate::a5_common::legacy_dash("engine"),
            "version": version,
            "platform": platform,
            "backend": backend,
            "entrypoint": "engine",
            "files": [{
                "path": "engine",
                "bytes": engine.len(),
                "sha256": sha256_hex(engine),
            }],
        });
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("engine-component.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn detects_local_versions_from_component_state_and_active_control() {
        let temp = TempDir::new();
        let root = temp.path();
        for version in ["0.2.10", "0.2.11"] {
            write_engine_manifest(
                &root
                    .join("engine")
                    .join(format!("{version}-linux-x86_64-cpu")),
                version,
                "linux-x86_64",
                "cpu",
            );
        }

        let found = detect_local_versions(root, "linux-x86_64", "cpu", Some("0.2.9-beta"));
        assert_eq!(found.engine.as_ref().unwrap().version, "0.2.11");
        assert_eq!(found.engine.as_ref().unwrap().backend, "cpu");
        assert_eq!(found.control, None);
        assert_eq!(found.app.as_deref(), Some("0.2.9-beta"));

        // The installer state's active folder wins over the newer scan result.
        fs::create_dir_all(root.join(".updates")).unwrap();
        fs::write(
            root.join(".updates").join("state.json"),
            serde_json::to_vec(&json!({
                "schema_version": 1,
                "components": {
                    "engine": {
                        "active": "0.2.10-linux-x86_64-cpu",
                        "versions": {
                            "0.2.10-linux-x86_64-cpu": {
                                "package_id": crate::a5_common::legacy_dash("engine"),
                                "version": "0.2.10",
                                "manifest_sha256": "",
                                "artifact_sha256": "",
                                "installed_at": "",
                                "installed_bytes": 0
                            }
                        }
                    }
                },
                "history": []
            }))
            .unwrap(),
        )
        .unwrap();
        let found = detect_local_versions(root, "linux-x86_64", "cpu", None);
        assert_eq!(found.engine.as_ref().unwrap().version, "0.2.10");
        assert_eq!(found.app, None);

        // engine from another backend is not reported as this PC's engine.
        let found = detect_local_versions(root, "linux-x86_64", "cuda", None);
        assert_eq!(found.engine, None);

        // Control active.json names the active folder; the folder must exist.
        fs::create_dir_all(root.join("control").join("0.2.8")).unwrap();
        fs::write(
            root.join("control").join("active.json"),
            br#"{"version":"0.2.8","folder":"0.2.8"}"#,
        )
        .unwrap();
        let found = detect_local_versions(root, "linux-x86_64", "cpu", None);
        assert_eq!(found.control.as_deref(), Some("0.2.8"));

        // Without active.json the newest numeric control folder is used.
        fs::remove_file(root.join("control").join("active.json")).unwrap();
        fs::create_dir_all(root.join("control").join("0.2.9")).unwrap();
        let found = detect_local_versions(root, "linux-x86_64", "cpu", None);
        assert_eq!(found.control.as_deref(), Some("0.2.9"));

        let empty = TempDir::new();
        let found = detect_local_versions(empty.path(), "linux-x86_64", "cpu", None);
        assert_eq!(found, LocalVersions::default());
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn make_stored_zip(entries: &[(&str, &[u8], u32)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data, mode) in entries {
            let offset = out.len() as u32;
            let name_bytes = name.as_bytes();
            let crc = crc32(data);
            let size = data.len() as u32;
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            central.extend_from_slice(b"PK\x01\x02");
            central.extend_from_slice(&((3_u16 << 8) | 20).to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&size.to_le_bytes());
            central.extend_from_slice(&size.to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            let unix_mode: u32 = if mode & 0o111 != 0 {
                0o100755
            } else {
                0o100644
            };
            central.extend_from_slice(&(unix_mode << 16).to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out
    }

    fn engine_zip_archive(version: &str) -> (Vec<u8>, String, usize) {
        let engine = format!("#!/bin/sh\necho {version}\n");
        let engine = engine.as_bytes();
        let library = b"zip payload";
        let manifest = serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "id": crate::a5_common::legacy_dash("engine"),
            "version": version,
            "platform": "linux-x86_64",
            "backend": "cuda",
            "variant": "cuda13",
            "build_id": "build-test",
            "entrypoint": "engine",
            "files": [
                {"path": "engine", "bytes": engine.len(), "sha256": sha256_hex(engine)},
                {"path": "lib.txt", "bytes": library.len(), "sha256": sha256_hex(library)}
            ]
        }))
        .unwrap();
        let manifest_sha = sha256_hex(&manifest);
        let unpacked_size = engine.len() + library.len() + manifest.len();
        let archive = make_stored_zip(&[
            ("engine", engine, 0o755),
            ("lib.txt", library, 0o644),
            ("engine-component.json", manifest.as_slice(), 0o644),
        ]);
        (archive, manifest_sha, unpacked_size)
    }

    fn unsigned_apply_feed(version: &str, archive: &[u8], manifest_sha: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "schema_version": 1,
            "channel": "stable",
            "sequence": 1,
            "generated_at": "2026-11-06T00:00:00Z",
            "expires_at": null,
            "engine": {
                "packages": [{
                    "version": version,
                    "platform": "linux-x86_64",
                    "backend": "cuda",
                    "variant": "cuda13",
                    "archs": ["sm_86"],
                    "min_driver": {"nvidia": "570.0"},
                    "min_runtime": "0.1.40",
                    "build_id": "build-test",
                    "format": "zip",
                    "url": format!("/engine-{version}.zip"),
                    "size": archive.len(),
                    "sha256": sha256_hex(archive),
                    "manifest_sha256": manifest_sha,
                    "installed_bytes": 8192,
                    "notes": ""
                }]
            }
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn apply_dry_run_validates_installer_plan_without_writing() {
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), signed_feed()),
                ("/feed.json.sig".to_string(), SIGNED_FEED_SIGNATURE.to_vec()),
            ],
            2,
        )
        .await;
        let verifier = test_verifier();
        let components = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_verifier(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(true, None, Some(components.path())),
            &FeedTrust {
                verifier: Some(&verifier),
                options: FetchOptions::default(),
            },
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        let stdout = String::from_utf8(stdout).unwrap();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert!(stdout.contains(&format!(
            "  apply: engine 0.2.12 via installer into {} (dry-run: yes)",
            components.path().display()
        )));
        assert!(stdout
            .contains("  installer: engine 0.2.12 status dry-run | changed false | dry-run true"));
        assert!(stdout.contains("    steps: prepare=planned download=planned"));
        assert_eq!(fs::read_dir(components.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn apply_installs_engine_through_installer_from_mock_feed() {
        let version = "0.3.0";
        let (archive, manifest_sha, _) = engine_zip_archive(version);
        let feed = unsigned_apply_feed(version, &archive, &manifest_sha);
        let (base, handle) = start_mock(
            vec![
                ("/feed.json".to_string(), feed),
                (format!("/engine-{version}.zip"), archive),
            ],
            3,
        )
        .await;
        let components = TempDir::new();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_with_context(
            &format!("{base}/feed.json"),
            &test_context(),
            &execute_options(false, None, Some(components.path())),
            true,
            &mut stdout,
            &mut stderr,
        )
        .await;
        handle.abort();
        let stdout = String::from_utf8(stdout).unwrap();
        let stderr = String::from_utf8(stderr).unwrap();
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        assert!(
            stdout.contains(&format!(
                "  apply: engine {version} via installer into {} (dry-run: no)",
                components.path().display()
            )),
            "stdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(stdout
            .contains("  installer: engine 0.3.0 status installed | changed true | dry-run false"));
        let live = components
            .path()
            .join("engine")
            .join("0.3.0-linux-x86_64-cuda-cuda13");
        let entrypoint = fs::read_to_string(live.join("engine")).unwrap();
        assert!(entrypoint.contains("echo 0.3.0"), "{entrypoint}");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"zip payload");
        assert!(components
            .path()
            .join(".updates")
            .join("state.json")
            .is_file());
    }
}
