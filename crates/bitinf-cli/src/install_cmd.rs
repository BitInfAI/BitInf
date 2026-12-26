//! `bitinf install`: validate, dry-run and apply component install plans with
//! the BitInf installer APIs.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py` (`_install`, delegating
//! to `setup.py`) and the ported `bitinf_control::installer` (which follows
//! legacy's `updater.py` / `components.py`). `apply` performs the live
//! install/activation, but only with an explicit `--components-dir DIR`; it
//! never writes the default per-user component folder implicitly.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::{self, Platform};
use bitinf_control::download::{atomic_write_text, FileSpec};
use bitinf_control::downloader::{CancellationToken, DownloadConfig, DownloadRequest, Downloader};
use bitinf_control::feed::Feed;
use bitinf_control::installer::{
    install, HistoryEntry, InstallContext, InstallPlan, InstallStatus, InstallerState,
};
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};

#[derive(Debug, Args)]
#[command(about = "Validate, dry-run or apply a component install plan")]
#[command(
    after_help = "validate/plan/dry-run change nothing. apply installs an explicit InstallPlan and feed selects an engine package from a local feed document; both live paths require an explicit --components-dir DIR. Feed control/app packages are installed as generic pinned archives (zip/tar/tar.gz/tar.xz) into <components-dir>/control|app/<version>-<platform>, recorded in .updates/state.json components/history; engine packages use the component installer."
)]
pub struct InstallArgs {
    #[command(subcommand)]
    command: InstallCommand,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR", global = true)]
    components_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum InstallCommand {
    /// Validate an InstallPlan JSON against the installer's own invariants
    Validate {
        /// Install plan JSON file
        plan: PathBuf,
    },
    /// Show where a validated plan would land (dry run; no files verified)
    Plan {
        /// Install plan JSON file
        plan: PathBuf,
    },
    /// Run the installer's dry-run step machine (local inputs are verified read-only)
    DryRun {
        /// Install plan JSON file
        plan: PathBuf,
        /// Allow a plan older than the active version (dry-run bookkeeping only)
        #[arg(long)]
        force: bool,
        /// Live version folders to keep (dry-run bookkeeping only)
        #[arg(long, value_name = "N", default_value_t = 2)]
        keep_versions: usize,
    },
    /// Install and activate the package (requires an explicit --components-dir DIR)
    Apply {
        /// Install plan JSON file
        plan: PathBuf,
        /// Allow installing an older/equal version than the active one
        #[arg(long)]
        force: bool,
        /// Live version folders to keep
        #[arg(long, value_name = "N", default_value_t = 2)]
        keep_versions: usize,
    },
    /// Install an engine package selected from a local feed document (requires explicit --components-dir)
    Feed {
        /// Local feed JSON document
        feed: PathBuf,
        /// Feed member kind (control/app packages are reported as unsupported by the ported installer)
        #[arg(long, value_enum, default_value_t = FeedKind::Engine)]
        kind: FeedKind,
        /// Engine package reference (label/alias); default: first matching this platform
        #[arg(long)]
        package: Option<String>,
        /// Detached Ed25519 signature file for the feed (verified with the shipped legacy keys)
        #[arg(long, value_name = "FILE")]
        signature: Option<PathBuf>,
        /// Plan and validate without downloading/installing
        #[arg(long)]
        dry_run: bool,
        /// Allow installing an older/equal version than the active one
        #[arg(long)]
        force: bool,
        /// Live version folders to keep
        #[arg(long, value_name = "N", default_value_t = 2)]
        keep_versions: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum FeedKind {
    Engine,
    Control,
    App,
}

fn read_plan(path: &Path) -> CmdResult<InstallPlan> {
    let (value, _) = read_json_file(path, "install plan")?;
    serde_json::from_value::<InstallPlan>(value).map_err(|error| {
        CmdError::input(format!(
            "install plan {} is invalid: {error}",
            path.display()
        ))
    })
}

fn components_root(platform: &Platform, explicit: Option<&PathBuf>) -> PathBuf {
    match explicit {
        Some(path) => discovery::expand_tilde(path, platform),
        None => discovery::components_dir(platform),
    }
}

fn plan_value(plan: &InstallPlan, context: &InstallContext) -> CmdResult<Value> {
    let state = InstallerState::load(context).map_err(|error| {
        CmdError::data(format!(
            "could not read installer state under {}: {error}",
            context.updates_dir().display()
        ))
    })?;
    let record = state.component(&plan.component);
    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "kind": "install_plan",
        "component": plan.component,
        "package_id": plan.package_id,
        "version": plan.version,
        "platform": plan.platform,
        "backend": plan.backend,
        "variant": plan.variant,
        "shape": plan.shape,
        "format": plan.format,
        "source": plan.source,
        "size": plan.size,
        "sha256": plan.sha256,
        "manifest_sha256": plan.manifest_sha256,
        "installed_bytes": plan.installed_bytes,
        "folder": plan.folder_name(),
        "components_root": context.components_root.to_string_lossy(),
        "target_dir": context.live_dir(&plan.component).join(plan.folder_name()).to_string_lossy(),
        "active_folder": record.and_then(|record| record.active.clone()),
        "previous_folder": record.and_then(|record| record.previous.clone()),
        "pinned_folder": record.and_then(|record| record.pinned.clone()),
        "dry_run": true,
        "changed": false,
    }))
}

async fn dry_run(
    context: &InstallContext,
    plan: &InstallPlan,
) -> Result<bitinf_control::installer::InstallResult, String> {
    install(context, plan)
        .await
        .map_err(|error| error.to_string())
}

fn execute(
    platform: &Platform,
    args: InstallArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        let root = components_root(platform, args.components_dir.as_ref());
        let context = InstallContext::new(root);
        let listed_plan = matches!(&args.command, InstallCommand::Plan { .. });
        match args.command {
            InstallCommand::Validate { plan } | InstallCommand::Plan { plan } => {
                let plan = read_plan(&plan)?;
                plan.validate().map_err(|error| {
                    CmdError::input(format!("install plan is invalid: {error}"))
                })?;
                let payload = plan_value(&plan, &context)?;
                let human = if listed_plan {
                    format!(
                        "{} {}  component {}  folder {}  -> {}  (plan only: nothing changed)",
                        plan.package_id,
                        plan.version,
                        plan.component,
                        plan.folder_name(),
                        context
                            .live_dir(&plan.component)
                            .join(plan.folder_name())
                            .display()
                    )
                } else {
                    format!(
                        "{} {}  component {}  folder {}  -> {}  (dry run: nothing changed)",
                        plan.package_id,
                        plan.version,
                        plan.component,
                        plan.folder_name(),
                        context
                            .live_dir(&plan.component)
                            .join(plan.folder_name())
                            .display()
                    )
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                }
            }
            InstallCommand::DryRun {
                plan,
                force,
                keep_versions,
            } => {
                let plan = read_plan(&plan)?;
                plan.validate().map_err(|error| {
                    CmdError::input(format!("install plan is invalid: {error}"))
                })?;
                let context = context
                    .with_dry_run(true)
                    .with_force(force)
                    .with_keep_versions(keep_versions);
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| {
                        CmdError::new(2, format!("could not start async runtime: {error}"))
                    })?;
                let result = runtime
                    .block_on(dry_run(&context, &plan))
                    .map_err(|error| {
                        CmdError::data(format!("installer dry run failed: {error}"))
                    })?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "install_dry_run",
                    "result": result,
                    "components_root": context.components_root.to_string_lossy(),
                });
                let human = format!(
                    "{} {}: {} (dry run, changed: {})",
                    result.component,
                    result.version,
                    match result.status {
                        InstallStatus::DryRun => "dry run",
                        InstallStatus::UpToDate => "already up to date",
                        _ => "planned",
                    },
                    result.changed
                );
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                }
            }
            InstallCommand::Apply {
                plan,
                force,
                keep_versions,
            } => {
                if args.components_dir.is_none() {
                    return Err(CmdError::input(
                        "install apply requires an explicit --components-dir DIR (the default per-user component folder is not modified implicitly)",
                    ));
                }
                if keep_versions == 0 {
                    return Err(CmdError::input("--keep-versions must be at least 1"));
                }
                let plan = read_plan(&plan)?;
                plan.validate().map_err(|error| {
                    CmdError::input(format!("install plan is invalid: {error}"))
                })?;
                let context = context
                    .with_dry_run(false)
                    .with_force(force)
                    .with_keep_versions(keep_versions);
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| {
                        CmdError::new(2, format!("could not start async runtime: {error}"))
                    })?;
                let result = runtime
                    .block_on(install(&context, &plan))
                    .map_err(|error| CmdError::data(format!("install failed: {error}")))?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "install_apply",
                    "result": result,
                    "components_root": context.components_root.to_string_lossy(),
                });
                let human = format!(
                    "{} {}: {} (changed: {}, dry run: {})",
                    result.component,
                    result.version,
                    match result.status {
                        InstallStatus::Installed => "installed",
                        InstallStatus::UpToDate => "already up to date",
                        InstallStatus::RolledBack => "rolled back",
                        InstallStatus::Pinned => "pinned",
                        InstallStatus::Unpinned => "unpinned",
                        InstallStatus::DryRun => "dry run",
                    },
                    result.changed,
                    result.dry_run
                );
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                }
            }
            InstallCommand::Feed {
                feed,
                kind,
                package,
                signature,
                dry_run,
                force,
                keep_versions,
            } => {
                if args.components_dir.is_none() {
                    return Err(CmdError::input(
                        "install feed requires an explicit --components-dir DIR (the default per-user component folder is not modified implicitly)",
                    ));
                }
                if keep_versions == 0 {
                    return Err(CmdError::input("--keep-versions must be at least 1"));
                }
                let bytes = fs::read(&feed).map_err(|error| {
                    CmdError::data(format!("could not read feed {}: {error}", feed.display()))
                })?;
                let key_id = if let Some(signature_path) = &signature {
                    let signature_bytes = fs::read(signature_path).map_err(|error| {
                        CmdError::data(format!(
                            "could not read feed signature {}: {error}",
                            signature_path.display()
                        ))
                    })?;
                    let verifier =
                        bitinf_control::feed_verify::Ed25519FeedVerifier::bitinf_shipped();
                    verifier
                        .verify_bytes(&bytes, &signature_bytes)
                        .map_err(|error| {
                            CmdError::input(format!("feed signature verification failed: {error}"))
                        })?
                } else {
                    String::new()
                };
                let parsed =
                    Feed::parse(&bytes, &feed.to_string_lossy(), &key_id).map_err(|error| {
                        CmdError::input(format!("feed document is invalid: {error}"))
                    })?;
                let platform_key = crate::a5_common::platform_key();
                if !matches!(kind, FeedKind::Engine) {
                    let feed_base = feed.parent().unwrap_or_else(|| Path::new("."));
                    let resolve_url = |raw: &str| -> String {
                        if raw.contains("://") {
                            raw.to_string()
                        } else {
                            feed_base.join(raw).to_string_lossy().into_owned()
                        }
                    };
                    let (label, url, format, size, sha256, entry, version, platform_name, section) =
                        match kind {
                            FeedKind::Control => {
                                let chosen = parsed
                                    .control
                                    .iter()
                                    .find(|item| {
                                        package
                                            .as_ref()
                                            .map(|wanted| item.version == *wanted)
                                            .unwrap_or_else(|| {
                                                platform_key.is_some_and(|key| item.platform == key)
                                            })
                                    })
                                    .or_else(|| parsed.control.first())
                                    .ok_or_else(|| {
                                        CmdError::data("feed lists no control packages")
                                    })?;
                                (
                                    chosen.label(),
                                    resolve_url(&chosen.url),
                                    chosen.format.clone(),
                                    chosen.size,
                                    chosen.sha256.clone(),
                                    chosen.entry.clone(),
                                    chosen.version.clone(),
                                    chosen.platform.clone(),
                                    "control",
                                )
                            }
                            FeedKind::App => {
                                let app = parsed
                                    .app
                                    .as_ref()
                                    .ok_or_else(|| CmdError::data("feed lists no app release"))?;
                                let (platform_name, platform_entry) = platform_key
                                    .and_then(|key| app.platforms.get_key_value(key))
                                    .or_else(|| app.platforms.iter().next())
                                    .ok_or_else(|| {
                                        CmdError::data("feed app release lists no platforms")
                                    })?;
                                let format: String = if platform_entry.url.ends_with(".zip") {
                                    "zip".to_string()
                                } else if platform_entry.url.ends_with(".tar.gz")
                                    || platform_entry.url.ends_with(".tgz")
                                {
                                    "tar.gz".to_string()
                                } else if platform_entry.url.ends_with(".tar.xz") {
                                    "tar.xz".to_string()
                                } else {
                                    platform_entry
                                        .target
                                        .rsplit('.')
                                        .next()
                                        .unwrap_or("")
                                        .to_string()
                                };
                                if format == "dmg" {
                                    return Err(CmdError::data(
                                        "macOS .dmg app packages cannot be unpacked by this port (zip/tar archives are supported)",
                                    ));
                                }
                                (
                                    format!("app {} {}", app.version, platform_name),
                                    resolve_url(&platform_entry.url),
                                    format,
                                    platform_entry.size.max(0) as u64,
                                    platform_entry.sha256.clone(),
                                    platform_entry.target.clone(),
                                    app.version.clone(),
                                    platform_name.clone(),
                                    "app",
                                )
                            }
                            FeedKind::Engine => unreachable!(),
                        };
                    if !matches!(format.as_str(), "zip" | "tar" | "tar.gz" | "tar.xz") {
                        return Err(CmdError::data(format!(
                            "unsupported {section} archive format {format:?} (zip/tar/tar.gz/tar.xz are supported)"
                        )));
                    }
                    if sha256.len() != 64
                        || !sha256.bytes().all(|b| b.is_ascii_hexdigit())
                        || size == 0
                    {
                        return Err(CmdError::data(format!(
                            "{section} package has no valid pinned size/sha256"
                        )));
                    }
                    let root = context.components_root.clone();
                    let target = root
                        .join(section)
                        .join(format!("{version}-{platform_name}"));
                    if dry_run {
                        let payload = json!({
                            "schema_version": 1,
                            "ok": true,
                            "kind": format!("install_{section}"),
                            "dry_run": true,
                            "installed": false,
                            "changed": false,
                            "package": label,
                            "version": version,
                            "platform": platform_name,
                            "url": url,
                            "format": format,
                            "size": size,
                            "sha256": sha256,
                            "entry": entry,
                            "target_dir": target.to_string_lossy(),
                            "components_root": root.to_string_lossy(),
                            "note": "dry run: the archive was not downloaded or unpacked",
                        });
                        return match output {
                            OutputFormat::Human => Ok(format!(
                                "{label}: planned {section} install to {} (dry run, nothing changed)",
                                target.display()
                            )),
                            OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                                CmdError::new(2, format!("could not encode JSON: {error}"))
                            }),
                        };
                    }
                    let stamp = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|duration| duration.as_nanos())
                        .unwrap_or(0);
                    let stage = root
                        .join(".updates")
                        .join("aux-staging")
                        .join(format!("{section}-{stamp}"));
                    fs::create_dir_all(&stage).map_err(|error| {
                        CmdError::data(format!("could not create {}: {error}", stage.display()))
                    })?;
                    let archive_name = format!("{section}-{version}-{platform_name}.{format}");
                    let file = FileSpec {
                        name: archive_name.clone(),
                        to: Some(PathBuf::from(&archive_name)),
                        bytes: size,
                        sha256: Some(sha256.to_ascii_lowercase()),
                        alt_sha256: Vec::new(),
                        key: None,
                        role: None,
                    };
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
                                        url: url.clone(),
                                        root: stage.clone(),
                                        file,
                                    },
                                    &token,
                                    |_event| {},
                                )
                                .await
                        })
                        .map_err(|error| {
                            CmdError::data(format!("could not download {section} package: {error}"))
                        })?;
                    if target.exists() {
                        fs::remove_dir_all(&target).map_err(|error| {
                            CmdError::data(format!(
                                "could not replace {}: {error}",
                                target.display()
                            ))
                        })?;
                    }
                    fs::create_dir_all(&target).map_err(|error| {
                        CmdError::data(format!("could not create {}: {error}", target.display()))
                    })?;
                    let archive = outcome.destination;
                    let status = if format == "zip" {
                        Command::new("unzip")
                            .arg("-q")
                            .arg("-o")
                            .arg(&archive)
                            .arg("-d")
                            .arg(&target)
                            .status()
                    } else {
                        Command::new("tar")
                            .arg("-xf")
                            .arg(&archive)
                            .arg("-C")
                            .arg(&target)
                            .status()
                    }
                    .map_err(|error| {
                        CmdError::data(format!(
                            "could not run the archive unpacker for {format}: {error}"
                        ))
                    })?;
                    if !status.success() {
                        let _ = fs::remove_dir_all(&target);
                        return Err(CmdError::data(format!(
                            "unpacking {section} archive failed with {status}"
                        )));
                    }
                    // Also record the auxiliary component in the installer's own
                    // state.json (component active folder + bounded history), so
                    // control/app installs share the same bookkeeping file.
                    {
                        let installer_state_path = context.state_path();
                        let mut installer_state = fs::read(&installer_state_path)
                            .ok()
                            .and_then(|bytes| serde_json::from_slice::<InstallerState>(&bytes).ok())
                            .unwrap_or_default();
                        let folder_name = target
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("")
                            .to_string();
                        let record = installer_state
                            .components
                            .entry(section.to_string())
                            .or_default();
                        let previous = record.active.clone();
                        record.previous = previous.clone();
                        record.active = Some(folder_name.clone());
                        installer_state.history.push(HistoryEntry {
                            at: SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|duration| duration.as_secs())
                                .unwrap_or(0)
                                .to_string(),
                            action: format!("install-{section}"),
                            component: section.to_string(),
                            from: previous,
                            to: Some(folder_name),
                            ok: true,
                            detail: Some(label.clone()),
                        });
                        if installer_state.history.len() > 30 {
                            let excess = installer_state.history.len() - 30;
                            installer_state.history.drain(0..excess);
                        }
                        let mut installer_text = serde_json::to_string_pretty(&installer_state)
                            .map_err(|error| {
                                CmdError::new(
                                    2,
                                    format!("could not encode installer state: {error}"),
                                )
                            })?;
                        installer_text.push('\n');
                        atomic_write_text(&installer_state_path, &installer_text).map_err(
                            |error| {
                                CmdError::data(format!(
                                    "could not write {}: {error}",
                                    installer_state_path.display()
                                ))
                            },
                        )?;
                    }
                    let state_path = root.join(".updates").join("aux-state.json");
                    let mut state = fs::read(&state_path)
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                        .filter(serde_json::Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    state[section] = json!({
                        "active": target.file_name().and_then(|name| name.to_str()).unwrap_or(""),
                        "version": version,
                        "platform": platform_name,
                        "entry": entry,
                        "installed_at": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                    });
                    let mut state_text = serde_json::to_string_pretty(&state).map_err(|error| {
                        CmdError::new(2, format!("could not encode state: {error}"))
                    })?;
                    state_text.push('\n');
                    atomic_write_text(&state_path, &state_text).map_err(|error| {
                        CmdError::data(format!("could not write {}: {error}", state_path.display()))
                    })?;
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": format!("install_{section}"),
                        "dry_run": false,
                        "installed": true,
                        "changed": true,
                        "package": label,
                        "version": version,
                        "platform": platform_name,
                        "url": url,
                        "format": format,
                        "size": size,
                        "sha256": sha256,
                        "entry": entry,
                        "target_dir": target.to_string_lossy(),
                        "archive": archive.to_string_lossy(),
                        "components_root": root.to_string_lossy(),
                        "note": "generic archive install: downloaded with pinned size/sha256, unpacked with the system tar/unzip; no engine-component manifest is involved",
                    });
                    return match output {
                        OutputFormat::Human => Ok(format!(
                            "{label}: installed {section} package to {}",
                            target.display()
                        )),
                        OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                            CmdError::new(2, format!("could not encode JSON: {error}"))
                        }),
                    };
                }
                let selected = match &package {
                    Some(reference) => parsed
                        .find_engine(reference)
                        .map_err(|error| CmdError::data(error.to_string()))?,
                    None => parsed
                        .engine
                        .iter()
                        .find(|item| platform_key.is_some_and(|key| item.platform == key))
                        .or_else(|| parsed.engine.first())
                        .ok_or_else(|| CmdError::data("feed lists no engine packages"))?,
                };
                let plan = InstallPlan::from_engine_package(selected).map_err(|error| {
                    CmdError::data(format!("feed engine package is invalid: {error}"))
                })?;
                let context = InstallContext::new(context.components_root.clone())
                    .with_dry_run(dry_run)
                    .with_force(force)
                    .with_keep_versions(keep_versions);
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| {
                        CmdError::new(2, format!("could not start async runtime: {error}"))
                    })?;
                let result = runtime
                    .block_on(install(&context, &plan))
                    .map_err(|error| CmdError::data(format!("install failed: {error}")))?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "install_feed",
                    "feed": feed.to_string_lossy(),
                    "package": selected.label(),
                    "result": result,
                    "components_root": context.components_root.to_string_lossy(),
                });
                let human = format!(
                    "{} {}: {} (changed: {}, dry run: {})",
                    result.component,
                    result.version,
                    match result.status {
                        InstallStatus::Installed => "installed",
                        InstallStatus::UpToDate => "already up to date",
                        InstallStatus::RolledBack => "rolled back",
                        InstallStatus::Pinned => "pinned",
                        InstallStatus::Unpinned => "unpinned",
                        InstallStatus::DryRun => "dry run",
                    },
                    result.changed,
                    result.dry_run
                );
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

pub fn run(args: InstallArgs) -> ExitCode {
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

    fn plan_json() -> Value {
        json!({
            "component": "engine",
            "package_id": crate::a5_common::legacy_dash("engine"),
            "version": "1.2.3",
            "platform": "linux-x86_64",
            "backend": "cuda",
            "variant": "",
            "format": "tar",
            "source": {"kind": "feed", "url": "https://example.invalid/engine.tar"},
            "size": 1024,
            "sha256": "0".repeat(64),
            "manifest_sha256": "1".repeat(64),
            "installed_bytes": 2048,
            "build_id": "",
            "shape": ""
        })
    }

    fn temp(label: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-install-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn run_on(args: InstallArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(&platform(), args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn validate_accepts_a_valid_feed_plan() {
        let root = temp("valid");
        let plan = root.join("plan.json");
        std::fs::write(&plan, serde_json::to_string(&plan_json()).unwrap()).unwrap();
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Validate { plan },
            components_dir: Some(root.join("components")),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["component"], "engine");
        assert_eq!(value["folder"], "1.2.3-linux-x86_64-cuda");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn invalid_plan_is_an_input_error() {
        let root = temp("bad");
        let plan = root.join("plan.json");
        let mut value = plan_json();
        value["sha256"] = json!("not-a-hash");
        std::fs::write(&plan, serde_json::to_string(&value).unwrap()).unwrap();
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Validate { plan },
            components_dir: Some(root.join("components")),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn dry_run_does_not_create_component_folders() {
        let root = temp("dry");
        let plan = root.join("plan.json");
        std::fs::write(&plan, serde_json::to_string(&plan_json()).unwrap()).unwrap();
        let components = root.join("components");
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::DryRun {
                plan,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(components.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["result"]["status"], "dry-run");
        assert_eq!(value["result"]["changed"], false);
        assert_eq!(value["result"]["dry_run"], true);
        assert!(!components.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn apply_requires_explicit_components_dir() {
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Apply {
                plan: PathBuf::from("plan.json"),
                force: false,
                keep_versions: 2,
            },
            components_dir: None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("explicit --components-dir"));
    }

    #[cfg(unix)]
    #[test]
    fn apply_installs_a_staged_directory_with_explicit_root() {
        use bitinf_control::feed_fetch::sha256_hex;
        use std::os::unix::fs::PermissionsExt;
        let root = temp("apply");
        let package = root.join("package");
        std::fs::create_dir_all(&package).unwrap();
        let payload = b"fake engine bytes";
        std::fs::write(package.join("engine"), payload).unwrap();
        let mut permissions = std::fs::metadata(package.join("engine"))
            .unwrap()
            .permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(package.join("engine"), permissions).unwrap();
        let manifest = json!({
            "schema_version": 1,
            "id": crate::a5_common::legacy_dash("engine"),
            "version": "1.2.3",
            "platform": "linux-x86_64",
            "backend": "cpu",
            "entrypoint": "engine",
            "files": [{"path": "engine", "bytes": payload.len(), "sha256": sha256_hex(payload)}]
        });
        std::fs::write(
            package.join("engine-component.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let plan = InstallPlan::from_staged_directory(
            "engine",
            &crate::a5_common::legacy_dash("engine"),
            &package,
        )
        .unwrap();
        let plan_path = root.join("plan.json");
        std::fs::write(&plan_path, serde_json::to_string(&plan).unwrap()).unwrap();
        let components = root.join("components");
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Apply {
                plan: plan_path,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(components.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "install_apply");
        assert_eq!(value["result"]["status"], "installed");
        assert_eq!(value["result"]["changed"], true);
        let live = components
            .join("engine")
            .join("1.2.3-linux-x86_64-cpu")
            .join("engine");
        assert_eq!(std::fs::read(&live).unwrap(), payload);
        let state = components.join(".updates").join("state.json");
        assert!(state.is_file());
        let _ = std::fs::remove_dir_all(root);
    }
    #[test]
    fn feed_dry_run_selects_engine_and_control_is_reported_unsupported() {
        let Some(platform_key) = crate::a5_common::platform_key() else {
            return;
        };
        let root = temp("feed");
        let feed = root.join("feed.json");
        let doc = json!({
            "schema_version": 1, "feed": crate::a5_common::legacy_dash("updates"), "channel": "stable", "sequence": 1,
            "generated_at": "2026-11-06T00:00:00Z", "expires_at": null,
            "engine": {"packages": [{
                "version": "0.2.12", "platform": platform_key, "backend": "cpu",
                "variant": "", "archs": [], "min_driver": {}, "min_runtime": null,
                "build_id": "", "format": "tar.gz", "url": "https://example.invalid/engine.tar.gz",
                "size": 10, "sha256": "0".repeat(64), "manifest_sha256": "1".repeat(64),
                "installed_bytes": 20
            }]}
        });
        std::fs::write(&feed, serde_json::to_string(&doc).unwrap()).unwrap();
        let components = root.join("components");
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Feed {
                feed: feed.clone(),
                kind: FeedKind::Engine,
                package: None,
                signature: None,
                dry_run: true,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(components.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "install_feed");
        assert_eq!(value["result"]["status"], "dry-run");
        assert_eq!(value["result"]["changed"], false);
        assert!(!components.exists());

        // A control dry-run plans the generic archive install without downloading.
        let control_doc = root.join("control-feed.json");
        std::fs::write(
            &control_doc,
            serde_json::to_string(&json!({
                "schema_version": 1, "feed": crate::a5_common::legacy_dash("updates"), "channel": "stable", "sequence": 1,
                "generated_at": "2026-11-06T00:00:00Z", "expires_at": null,
                "control": {"version": "0.2.8", "packages": [{
                    "platform": platform_key, "format": "tar.gz", "url": "https://example.invalid/control.tar.gz",
                    "size": 10, "sha256": "2".repeat(64), "installed_bytes": 20, "entry": "control.py"
                }]}
            })).unwrap(),
        ).unwrap();
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Feed {
                feed: control_doc,
                kind: FeedKind::Control,
                package: None,
                signature: None,
                dry_run: true,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(components.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "install_control");
        assert_eq!(value["dry_run"], true);
        assert_eq!(value["installed"], false);
        assert!(!components.exists());
        let _ = std::fs::remove_dir_all(root);
    }
    #[test]
    fn feed_signature_is_verified_when_given() {
        let root = temp("signature");
        let feed = root.join("feed.json");
        std::fs::write(&feed, r#"{"schema_version":1,"feed":"legacy-updates","channel":"stable","sequence":1,"generated_at":"2026-11-06T00:00:00Z","expires_at":null}"#).unwrap();
        let signature = root.join("feed.sig");
        std::fs::write(&signature, b"not-a-signature").unwrap();
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Feed {
                feed,
                kind: FeedKind::Engine,
                package: None,
                signature: Some(signature),
                dry_run: true,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(root.join("components")),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("signature verification failed"));
        let _ = std::fs::remove_dir_all(root);
    }
    #[cfg(unix)]
    #[test]
    fn control_feed_installs_pinned_tar_archive_locally() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let Some(platform_key) = crate::a5_common::platform_key() else {
            return;
        };
        let root = temp("control-live");
        let source = root.join("src");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("control.py"), b"print('control')\n").unwrap();
        let archive = root.join("control.tar.gz");
        let status = Command::new("tar")
            .args(["-czf"])
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .arg("control.py")
            .status();
        let Ok(status) = status else { return };
        if !status.success() {
            return;
        }
        let bytes = std::fs::read(&archive).unwrap();
        let digest = bitinf_control::feed_fetch::sha256_hex(&bytes);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let body = bytes.clone();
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
                        let _ = stream.write_all(&body);
                        let _ = stream.flush();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        let feed = root.join("feed.json");
        std::fs::write(
            &feed,
            serde_json::to_string(&json!({
                "schema_version": 1, "feed": crate::a5_common::legacy_dash("updates"), "channel": "stable", "sequence": 1,
                "generated_at": "2026-11-06T00:00:00Z", "expires_at": null,
                "control": {"version": "0.2.8", "packages": [{
                    "platform": platform_key, "format": "tar.gz",
                    "url": format!("http://{addr}/control.tar.gz"),
                    "size": bytes.len(), "sha256": digest,
                    "installed_bytes": 20, "entry": "control.py"
                }]}
            }))
            .unwrap(),
        )
        .unwrap();
        let components = root.join("components");
        let (code, out, _) = run_on(InstallArgs {
            command: InstallCommand::Feed {
                feed,
                kind: FeedKind::Control,
                package: None,
                signature: None,
                dry_run: false,
                force: false,
                keep_versions: 2,
            },
            components_dir: Some(components.clone()),
            output: OutputFormat::Json,
        });
        stop.store(true, Ordering::SeqCst);
        let _ = server.join();
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "install_control");
        assert_eq!(value["installed"], true);
        let target = std::path::PathBuf::from(value["target_dir"].as_str().unwrap());
        assert!(target.join("control.py").is_file());
        assert!(components.join(".updates").join("aux-state.json").is_file());
        let _ = std::fs::remove_dir_all(root);
    }
}
