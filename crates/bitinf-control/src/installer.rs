//! File-based staged installer: install, activate, roll back and pin a
//! component package.
//!
//! Port slice of Upstream `terminal/control` at baseline `4f07a6b18`:
//! `updater.py` (`update_engine`, `_finish_engine_install`, `stage_engine`,
//! `install_engine_file`, `switch_engine`, `rollback_engine`, `new_stage`,
//! `prune_old_engines`, `folder_name`, `State`), `engine_update.py` (the flow
//! around an engine update) and `components.py` (`ComponentStore.install`,
//! `activate`, `rollback`, `safe_extract`).
//!
//! What this module owns:
//!
//! * an [`InstallPlan`] built from a feed package (the feed signature, expiry
//!   and sequence checks happen upstream in [`crate::feed_fetch`]) or from an
//!   already unpacked directory / a local archive;
//! * a fixed step state machine — `Prepare → Download → VerifyArtifact →
//!   Unpack → VerifyPackage → Backup → Activate → Prune → RecordState →
//!   Cleanup` — where every step is reported with its status in
//!   [`InstallResult::steps`] and on failures;
//! * verification of the downloaded archive (size and SHA-256), of the
//!   unpacked package (`engine-component.json` hash, identity fields, package
//!   size bound, every file's SHA-256 and size through
//!   [`crate::inspect_extra::verify_component_package`]);
//! * an immutable version-folder layout under
//!   `<components>/<component>/<version>-<platform>-<backend>[-<variant>]`
//!   with the Upstream suffix rule for a name collision, atomic directory
//!   renames from the staging folder, and a backup folder
//!   (`<components>/.updates/backups/<component>/`) that receives displaced
//!   or pruned folders;
//! * bookkeeping in `<components>/.updates/state.json` (written through the
//!   atomic temp-file + rename helper): active folder, previous folder, pinned
//!   folder, installed versions and the last 30 history entries. Rollback is
//!   the reverse state write (both folders stay immutable in place) and pins
//!   the restored version, like Upstream's `switch_engine`; a successful install
//!   clears the pin; `pin` / `unpin` change the recorded preference.
//! * a dry-run mode that performs no download, no folder creation, no swap
//!   and no state write, and still validates local staged directories and
//!   local archives (and reports the steps that would run).
//!
//! Deliberate limits, so nothing claims more than it does:
//!
//! * **Archive formats.** No compression crate is a dependency of
//!   `bitinf-control`, so DEFLATE (RFC 1951) and the gzip wrapper (RFC 1952)
//!   are implemented in this file. Supported: plain `.tar` (ustar/GNU headers
//!   without PAX/GNU long names), `.tar.gz` (single or concatenated gzip
//!   members with CRC-32 and ISIZE checked, deflate blocks stored/fixed/
//!   dynamic), `.tar.xz` (decoded through the system `liblzma` loaded with
//!   `dlopen` — `lzma_stream_buffer_decode`, no Cargo dependency — with
//!   concatenated streams and the same byte bound; when liblzma cannot be
//!   loaded the plan is refused with [`InstallErrorKind::UnsupportedArchive`]
//!   before any download or folder), and `.zip` members that are stored
//!   (method 0) or deflated (method 8), not encrypted and not ZIP64. A
//!   preflight pass refuses unsafe names, links, devices, duplicate members
//!   and oversized members before anything is written; the decompressed tar
//!   then goes through the same safe tar extraction.
//! * **Component kinds.** [`ComponentKind::Engine`] plans carry
//!   `engine-component.json` and are verified file by file. Control and App
//!   plans are plain payload trees without an engine manifest: they are
//!   anchored by the feed/local archive SHA-256 and size (or the staged
//!   tree), the tree safety checks, the optional expected `entry` file, and a
//!   recorded payload digest (sorted file paths, sizes and file SHA-256) that
//!   rollback and pin verify again. State records are normalized on load
//!   (component kind inferred, unsafe/dangling folder references dropped).
//! * **Manifest signatures.** The engine profile signature carried in the
//!   manifest is not verified here; the package is anchored by the feed's
//!   manifest SHA-256 and the per-file hashes. Feed signature verification is
//!   upstream. The manifest `archs`, `min_driver` and `min_runtime` fields are
//!   not compared against a feed package here (the package still has to parse
//!   and hash-verify completely).
//! * **Memory profile of tar.xz.** The liblzma call is single-shot: the whole
//!   `.xz` archive and the decoded tar stream (bounded by `installed_bytes +
//!   64 MiB`) are held in memory while the tar is spooled to the staging
//!   folder. `.tar.gz` and `.zip` stream instead.
//! * **Process control.** Starting/discovering the engine and the "engine is
//!   serving" gate are outside this slice; activation here is the file/state
//!   swap only. A staged package can be test-started before activation
//!   through the [`EngineTestStart`] hook configured with
//!   [`InstallContext::with_test_start`] (step `TestStart`; the request carries
//!   the verified payload's entry file, or the staging folder itself when the
//!   kind has no single entry); this slice never spawns a GPU process itself.
//!   A failed hook leaves the active version and state untouched. App release
//!   entries whose URL is an installer image (`.dmg`, `.msi`, `.exe`, ...)
//!   are refused at plan time: this installer unpacks archive payloads.
//! * **Locking.** The update lock is a `create_new` lock file under
//!   `.updates/update.lock`. It stops a second installer in this process or
//!   on the same folder, but it is not an OS advisory lock and a crashed
//!   process leaves the file behind for manual removal.
//! * `pinned` is bookkeeping for whoever resolves which folder to start; this
//!   module does not choose the running engine.

use crate::download::{verify_file_hashes, FileSpec};
use crate::download_queue::{DownloadQueue, DownloadQueueConfig, QueueStatus};
use crate::downloader::{part_path, DownloadConfig, DownloadRequest, Downloader};
use crate::feed::{version_key, AppRelease, ControlPackage, EnginePackage};
use crate::inspect_extra::{
    read_component_package, verify_component_package, PackageVerifyMode,
    BITINF_ENGINE_COMPONENT_ID, COMPONENT_MANIFEST_FILE,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Folder under the components root that holds updater bookkeeping.
pub const UPDATES_DIR: &str = ".updates";
/// Short staging folder, like Upstream's `.s` (kept short for deep Windows paths).
pub const STAGING_DIR: &str = ".s";
/// Bookkeeping file read and written by this installer.
pub const STATE_FILE: &str = "state.json";
/// Single-writer lock file.
pub const LOCK_FILE: &str = "update.lock";
/// Sub-folder of `.updates` that holds downloaded archives.
pub const DOWNLOAD_DIR: &str = "downloads";
/// Sub-folder of `.updates` that holds displaced/pruned version folders.
pub const BACKUP_DIR: &str = "backups";
/// Schema version of `state.json` written by this module.
pub const STATE_SCHEMA_VERSION: u32 = 1;
/// Maximum number of history entries kept in `state.json`.
pub const HISTORY_LIMIT: usize = 30;
/// Default number of live versions to keep (Upstream `KEEP_ENGINE_VERSIONS`).
pub const DEFAULT_KEEP_VERSIONS: usize = 2;

/// Archive formats a feed/local archive plan may name.
const KNOWN_ARCHIVE_FORMATS: [&str; 4] = ["tar.gz", "tar.xz", "zip", "tar"];

/// Fixed order of the installer state machine.
const STEP_ORDER: [InstallStepKind; 11] = [
    InstallStepKind::Prepare,
    InstallStepKind::Download,
    InstallStepKind::VerifyArtifact,
    InstallStepKind::Unpack,
    InstallStepKind::VerifyPackage,
    InstallStepKind::TestStart,
    InstallStepKind::Backup,
    InstallStepKind::Activate,
    InstallStepKind::Prune,
    InstallStepKind::RecordState,
    InstallStepKind::Cleanup,
];

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// context
// ---------------------------------------------------------------------------

/// Local wiring of one installer run. `components_root` is the folder that
/// contains the per-component live folders (`engine/`, `shapes/<shape>/engine/`)
/// and the `.updates` / `.s` bookkeeping folders, like Upstream's
/// `ctx.components`. No network client or feed is part of the context: the
/// feed was verified upstream and the plan carries the pinned hashes.
#[derive(Clone)]
pub struct InstallContext {
    pub components_root: PathBuf,
    /// Report what would happen and verify local inputs, but change nothing.
    pub dry_run: bool,
    /// Allow installing a version older than (or equal to) the active one when
    /// the active record would otherwise make the install a no-op.
    pub force: bool,
    /// Total number of live version folders to keep; the active and previous
    /// folders are always kept for rollback.
    pub keep_versions: usize,
    /// Optional engine test-start hook, run after verification and before the
    /// staged package is moved into the live folder (step `TestStart`).
    pub test_start: Option<Arc<dyn EngineTestStart>>,
}

impl fmt::Debug for InstallContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InstallContext")
            .field("components_root", &self.components_root)
            .field("dry_run", &self.dry_run)
            .field("force", &self.force)
            .field("keep_versions", &self.keep_versions)
            .field(
                "test_start",
                &self.test_start.as_ref().map(|_| "configured"),
            )
            .finish()
    }
}

/// Request handed to an engine test-start hook after the staged package has
/// passed manifest and full file verification, before anything is activated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestStartRequest {
    pub component: String,
    pub package_id: String,
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub variant: String,
    /// The fresh staging folder holding the verified package.
    pub staging_dir: PathBuf,
    /// The manifest's entrypoint inside `staging_dir`.
    pub entrypoint: PathBuf,
}

/// A hook that test-starts the staged engine (for example Upstream's saved-model
/// one-token start). It runs in the `TestStart` step after verification and
/// before the package is moved into the live folder. Returning `Err(reason)`
/// refuses the install; the active version, the state file and the backup
/// folder are untouched and the staging folder is removed. This crate never
/// spawns a GPU process itself: attach a real hook through
/// [`InstallContext::with_test_start`]; tests attach a closure. A dry run
/// never calls the hook.
pub trait EngineTestStart: Send + Sync {
    fn test_start(&self, request: &TestStartRequest) -> Result<(), String>;
}

impl<F> EngineTestStart for F
where
    F: Fn(&TestStartRequest) -> Result<(), String> + Send + Sync,
{
    fn test_start(&self, request: &TestStartRequest) -> Result<(), String> {
        self(request)
    }
}

impl InstallContext {
    /// A real run at `components_root`: `dry_run = false`, `force = false`,
    /// `keep_versions = 2`, no test-start hook.
    pub fn new(components_root: impl Into<PathBuf>) -> Self {
        Self {
            components_root: components_root.into(),
            dry_run: false,
            force: false,
            keep_versions: DEFAULT_KEEP_VERSIONS,
            test_start: None,
        }
    }

    /// Attach an engine test-start hook (step `TestStart`). It is called with
    /// the verified staging folder and entrypoint before activation.
    #[must_use]
    pub fn with_test_start(mut self, hook: Arc<dyn EngineTestStart>) -> Self {
        self.test_start = Some(hook);
        self
    }

    #[must_use]
    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }

    #[must_use]
    pub fn with_force(mut self, force: bool) -> Self {
        self.force = force;
        self
    }

    #[must_use]
    pub fn with_keep_versions(mut self, keep_versions: usize) -> Self {
        self.keep_versions = keep_versions;
        self
    }

    #[must_use]
    pub fn updates_dir(&self) -> PathBuf {
        self.components_root.join(UPDATES_DIR)
    }

    #[must_use]
    pub fn state_path(&self) -> PathBuf {
        self.updates_dir().join(STATE_FILE)
    }

    #[must_use]
    pub fn download_dir(&self) -> PathBuf {
        self.updates_dir().join(DOWNLOAD_DIR)
    }

    #[must_use]
    pub fn staging_root(&self) -> PathBuf {
        self.components_root.join(STAGING_DIR)
    }

    #[must_use]
    pub fn backups_dir(&self) -> PathBuf {
        self.updates_dir().join(BACKUP_DIR)
    }

    #[must_use]
    pub fn backup_dir_for(&self, component: &str) -> PathBuf {
        self.backups_dir().join(component)
    }

    /// Live folder of one component: `<components_root>/<component>`.
    #[must_use]
    pub fn live_dir(&self, component: &str) -> PathBuf {
        self.components_root.join(component)
    }
}

// ---------------------------------------------------------------------------
// plan and source
// ---------------------------------------------------------------------------

/// Where the package payload comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum InstallSource {
    /// Download the archive from the signed feed's URL with the queue and
    /// downloader (size and SHA-256 pinned by the plan).
    Feed { url: String },
    /// An archive the person already has on disk; it is read, never modified.
    LocalArchive { path: PathBuf },
    /// A directory that was already unpacked externally (the bytes are copied
    /// into a fresh staging folder and verified like an unpacked archive).
    StagedDirectory { path: PathBuf },
}

/// Which component slot a plan installs.
///
/// `Engine` packages carry `engine-component.json` and are verified file by
/// file against it. `Control` (the Python runtime bundle) and `App` (the
/// desktop payload) are plain payload trees without an engine manifest: they
/// are anchored by the feed artifact SHA-256/size (or the staged tree), the
/// tree safety checks, the optional expected entry file, and a recorded
/// payload digest checked again on rollback/pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentKind {
    #[default]
    Engine,
    Control,
    App,
}

impl ComponentKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::Control => "control",
            Self::App => "app",
        }
    }
}

impl fmt::Display for ComponentKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Everything the installer needs to obtain, verify and activate one package.
///
/// `component` names the live folder slot (`engine`, `control`, `app`,
/// `shapes/<shape>/engine`) and the bookkeeping section; `package_id` is the
/// identity stored with the installed version (`upstream-engine`, a shape id,
/// `upstream-control`, `upstream-app`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallPlan {
    pub component: String,
    pub package_id: String,
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub variant: String,
    /// `tar`, `zip`, `tar.gz` or `tar.xz` for archives; `dir` for a staged
    /// directory.
    pub format: String,
    pub source: InstallSource,
    /// Archive size in bytes; `0` only for a staged directory.
    pub size: u64,
    /// Archive SHA-256 (lowercase hex); empty only for a staged directory.
    pub sha256: String,
    /// SHA-256 of the package's `engine-component.json`.
    pub manifest_sha256: String,
    /// Upper bound of the unpacked size (the signed feed's `installed_bytes`).
    pub installed_bytes: u64,
    /// Expected manifest `build_id` (empty when the caller does not know it).
    #[serde(default)]
    pub build_id: String,
    /// Expected manifest `shape` (empty for the Upstream engine).
    #[serde(default)]
    pub shape: String,
    /// Which component slot this plan installs; decides payload verification
    /// and the default folder naming.
    #[serde(default)]
    pub kind: ComponentKind,
    /// Expected entry file relative to the payload: the manifest entrypoint
    /// for Engine plans, `ControlPackage.entry` for Control plans, empty when
    /// the kind has no single entry (App payloads, staged Engine plans).
    #[serde(default)]
    pub entry: String,
}

impl InstallPlan {
    /// Engine: `"{version}-{platform}-{backend}[-{variant}]"` (Upstream
    /// `folder_name`). Control/App: `"{version}-{platform}"` with the backend
    /// and variant appended only when they are set, so a control bundle keeps
    /// its platform suffix without carrying an empty backend segment.
    #[must_use]
    pub fn folder_name(&self) -> String {
        match self.kind {
            ComponentKind::Engine => {
                let mut name = format!("{}-{}-{}", self.version, self.platform, self.backend);
                if !self.variant.is_empty() {
                    name.push('-');
                    name.push_str(&self.variant);
                }
                name
            }
            ComponentKind::Control | ComponentKind::App => {
                let mut name = format!("{}-{}", self.version, self.platform);
                if !self.backend.is_empty() {
                    name.push('-');
                    name.push_str(&self.backend);
                }
                if !self.variant.is_empty() {
                    name.push('-');
                    name.push_str(&self.variant);
                }
                name
            }
        }
    }

    /// Plan for an engine package offered by an already verified feed.
    ///
    /// Signature, expiry and sequence checks of the feed are upstream
    /// (`feed_fetch::fetch_feed`); this only copies the pinned package data.
    pub fn from_engine_package(pkg: &EnginePackage) -> Result<Self, InstallError> {
        let (component, package_id) = if pkg.shape.is_empty() {
            ("engine".to_string(), BITINF_ENGINE_COMPONENT_ID.to_string())
        } else {
            (
                format!("shapes/{}/engine", pkg.shape),
                crate::feed::shape_component_id(&pkg.shape),
            )
        };
        let format = plan_format_from_url(&pkg.url, &pkg.format)?;
        let plan = Self {
            component,
            package_id,
            version: pkg.version.clone(),
            platform: pkg.platform.clone(),
            backend: pkg.backend.clone(),
            variant: pkg.variant.clone(),
            format,
            source: InstallSource::Feed {
                url: pkg.url.clone(),
            },
            size: pkg.size,
            sha256: pkg.sha256.to_ascii_lowercase(),
            manifest_sha256: pkg.manifest_sha256.to_ascii_lowercase(),
            installed_bytes: pkg.installed_bytes,
            build_id: pkg.build_id.clone(),
            shape: pkg.shape.clone(),
            kind: ComponentKind::Engine,
            entry: String::new(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Plan for a Control bundle offered by an already verified feed
    /// (`feed.control` entry). The bundle is a plain payload tree verified by
    /// the feed's archive hash, tree safety and its `entry` file.
    pub fn from_control_package(pkg: &ControlPackage) -> Result<Self, InstallError> {
        let format = plan_format_from_url(&pkg.url, &pkg.format)?;
        let plan = Self {
            component: "control".to_string(),
            package_id: crate::legacy_compat::CONTROL_ID.to_string(),
            version: pkg.version.clone(),
            platform: pkg.platform.clone(),
            backend: String::new(),
            variant: String::new(),
            format,
            source: InstallSource::Feed {
                url: pkg.url.clone(),
            },
            size: pkg.size,
            sha256: pkg.sha256.to_ascii_lowercase(),
            manifest_sha256: String::new(),
            installed_bytes: pkg.installed_bytes,
            build_id: String::new(),
            shape: String::new(),
            kind: ComponentKind::Control,
            entry: pkg.entry.trim_start_matches("./").to_string(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Plan for the desktop App release of `platform` (a key of
    /// `AppRelease.platforms`, for example `macos-arm64`). Returns `None` when
    /// the release has no entry for that platform. `installed_bytes` is the
    /// caller's unpacked-size bound (the feed entry carries only the artifact
    /// size). A release whose URL is an installer image this installer does
    /// not unpack (`.dmg`, `.msi`, `.exe`, ...) is refused with `InvalidPlan`.
    pub fn from_app_release(
        app: &AppRelease,
        platform: &str,
        installed_bytes: u64,
    ) -> Result<Option<Self>, InstallError> {
        let Some(entry) = app.for_platform(platform) else {
            return Ok(None);
        };
        let format = plan_format_from_url(&entry.url, "")?;
        if entry.size <= 0 {
            return Err(InstallError::plain(InstallErrorKind::InvalidPlan(
                "the app release entry has no positive artifact size".to_string(),
            )));
        }
        let platform = if entry.target.trim().is_empty() {
            platform.trim().to_string()
        } else {
            entry.target.trim().to_string()
        };
        let plan = Self {
            component: "app".to_string(),
            package_id: crate::legacy_compat::APP_ID.to_string(),
            version: app.version.clone(),
            platform,
            backend: String::new(),
            variant: String::new(),
            format,
            source: InstallSource::Feed {
                url: entry.url.clone(),
            },
            size: entry.size as u64,
            sha256: entry.sha256.to_ascii_lowercase(),
            manifest_sha256: String::new(),
            installed_bytes,
            build_id: String::new(),
            shape: String::new(),
            kind: ComponentKind::App,
            entry: String::new(),
        };
        plan.validate()?;
        Ok(Some(plan))
    }

    /// Plan for a Control/App (or custom) payload directory that is already
    /// unpacked. No engine manifest is read or required; attach the expected
    /// entry file with [`InstallPlan::with_entry`] when the kind has one.
    pub fn from_staged_component(
        kind: ComponentKind,
        component: impl Into<String>,
        package_id: impl Into<String>,
        version: impl Into<String>,
        platform: impl Into<String>,
        directory: impl Into<PathBuf>,
    ) -> Result<Self, InstallError> {
        let directory = directory.into();
        let total = check_tree(&directory, None).map_err(InstallError::plain)?;
        let plan = Self {
            component: component.into(),
            package_id: package_id.into(),
            version: version.into(),
            platform: platform.into(),
            backend: String::new(),
            variant: String::new(),
            format: "dir".to_string(),
            source: InstallSource::StagedDirectory { path: directory },
            size: total,
            sha256: String::new(),
            manifest_sha256: String::new(),
            installed_bytes: total,
            build_id: String::new(),
            shape: String::new(),
            kind,
            entry: String::new(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Set the expected entry file (relative to the payload), for example
    /// `upstream.py` for a Control bundle.
    #[must_use]
    pub fn with_entry(mut self, entry: impl Into<String>) -> Self {
        self.entry = entry.into();
        self
    }

    /// Plan for a directory that is already unpacked (for example by an
    /// external decompressor for a `tar.xz` feed asset). The manifest is read
    /// now to fill in the identity; every file is verified again at install
    /// time in the staging folder.
    pub fn from_staged_directory(
        component: impl Into<String>,
        package_id: impl Into<String>,
        directory: impl Into<PathBuf>,
    ) -> Result<Self, InstallError> {
        let directory = directory.into();
        let package_id = package_id.into();
        let package = read_component_package(&directory, &package_id).map_err(|problem| {
            InstallError::plain(InstallErrorKind::Manifest(format!(
                "the package manifest is invalid: {problem}"
            )))
        })?;
        let manifest_path = directory.join(COMPONENT_MANIFEST_FILE);
        let manifest_sha256 = crate::download::sha256_file(&manifest_path)
            .map_err(|error| io_err(&manifest_path, "hash the manifest", error))?;
        let total = check_tree(&directory, None).map_err(InstallError::plain)?;
        let plan = Self {
            component: component.into(),
            package_id,
            version: package.version,
            platform: package.platform,
            backend: package.backend,
            variant: package.variant,
            format: "dir".to_string(),
            source: InstallSource::StagedDirectory { path: directory },
            size: total,
            sha256: String::new(),
            manifest_sha256,
            installed_bytes: total,
            build_id: package.build_id,
            shape: package.shape.unwrap_or_default(),
            kind: ComponentKind::Engine,
            entry: String::new(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Check the plan's own invariants before any filesystem or network work.
    pub fn validate(&self) -> Result<(), InstallError> {
        self.validate_kind().map_err(InstallError::plain)
    }

    fn validate_kind(&self) -> Result<(), InstallErrorKind> {
        validate_component_path(&self.component)?;
        if self.package_id.is_empty() || self.package_id.contains('\0') {
            return Err(InstallErrorKind::InvalidPlan(
                "package_id is empty or contains a NUL byte".to_string(),
            ));
        }
        version_key(&self.version).map_err(|error| {
            InstallErrorKind::InvalidPlan(format!("version is not valid: {error}"))
        })?;
        if !valid_token(&self.platform) {
            return Err(InstallErrorKind::InvalidPlan(
                "platform must be a plain version-like token".to_string(),
            ));
        }
        match self.kind {
            ComponentKind::Engine => {
                if !valid_token(&self.backend) {
                    return Err(InstallErrorKind::InvalidPlan(
                        "an engine plan needs a plain backend token".to_string(),
                    ));
                }
            }
            ComponentKind::Control | ComponentKind::App => {
                if !self.backend.is_empty() && !valid_token(&self.backend) {
                    return Err(InstallErrorKind::InvalidPlan(
                        "backend must be empty or a plain token".to_string(),
                    ));
                }
            }
        }
        if !self.variant.is_empty() && !valid_token(&self.variant) {
            return Err(InstallErrorKind::InvalidPlan(
                "variant must be empty or a plain version-like token".to_string(),
            ));
        }
        if !self.shape.is_empty() && !valid_token(&self.shape) {
            return Err(InstallErrorKind::InvalidPlan(
                "shape must be empty or a plain token".to_string(),
            ));
        }
        if !safe_child_name(&self.folder_name()) {
            return Err(InstallErrorKind::InvalidPlan(format!(
                "the version folder name {:?} is not a safe folder name",
                self.folder_name()
            )));
        }
        match self.kind {
            ComponentKind::Engine => {
                if !is_sha256_hex(&self.manifest_sha256) {
                    return Err(InstallErrorKind::InvalidPlan(
                        "an engine plan needs a 64-hex manifest_sha256".to_string(),
                    ));
                }
            }
            ComponentKind::Control | ComponentKind::App => {
                if !self.manifest_sha256.is_empty() && !is_sha256_hex(&self.manifest_sha256) {
                    return Err(InstallErrorKind::InvalidPlan(
                        "manifest_sha256 must be empty or 64 hexadecimal characters".to_string(),
                    ));
                }
            }
        }
        if !self.entry.is_empty() {
            let entry = self.entry.trim();
            if entry != self.entry || normalize_member_name(entry).is_err() {
                return Err(InstallErrorKind::InvalidPlan(format!(
                    "entry {:?} is not a plain relative path inside the package",
                    self.entry
                )));
            }
        }
        if self.installed_bytes == 0 {
            return Err(InstallErrorKind::InvalidPlan(
                "installed_bytes must be the positive unpacked size bound".to_string(),
            ));
        }
        match &self.source {
            InstallSource::Feed { url } => {
                if url.trim().is_empty() {
                    return Err(InstallErrorKind::InvalidPlan(
                        "a feed plan needs a non-empty asset URL".to_string(),
                    ));
                }
                if let Some(detected) = archive_format_from_name(url) {
                    if detected != self.format {
                        return Err(InstallErrorKind::InvalidPlan(format!(
                            "the feed package format {:?} does not match the archive its URL names ({detected:?})",
                            self.format
                        )));
                    }
                }
                if !KNOWN_ARCHIVE_FORMATS.contains(&self.format.as_str()) {
                    return Err(InstallErrorKind::InvalidPlan(format!(
                        "unsupported archive format {:?}",
                        self.format
                    )));
                }
                if !is_sha256_hex(&self.sha256) || self.size == 0 {
                    return Err(InstallErrorKind::InvalidPlan(
                        "an archive plan needs size > 0 and a 64-hex sha256".to_string(),
                    ));
                }
            }
            InstallSource::LocalArchive { path } => {
                if path.as_os_str().is_empty() {
                    return Err(InstallErrorKind::InvalidPlan(
                        "a local archive plan needs a path".to_string(),
                    ));
                }
                if let Some(detected) = path.to_str().and_then(archive_format_from_name) {
                    if detected != self.format {
                        return Err(InstallErrorKind::InvalidPlan(format!(
                            "the local archive plan format {:?} does not match the archive its path names ({detected:?})",
                            self.format
                        )));
                    }
                }
                if !KNOWN_ARCHIVE_FORMATS.contains(&self.format.as_str()) {
                    return Err(InstallErrorKind::InvalidPlan(format!(
                        "unsupported archive format {:?}",
                        self.format
                    )));
                }
                if !is_sha256_hex(&self.sha256) || self.size == 0 {
                    return Err(InstallErrorKind::InvalidPlan(
                        "an archive plan needs size > 0 and a 64-hex sha256".to_string(),
                    ));
                }
            }
            InstallSource::StagedDirectory { path } => {
                if path.as_os_str().is_empty() {
                    return Err(InstallErrorKind::InvalidPlan(
                        "a staged-directory plan needs a path".to_string(),
                    ));
                }
                if self.format != "dir" {
                    return Err(InstallErrorKind::InvalidPlan(
                        "a staged-directory plan must use format \"dir\"".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn planned_steps_for_install(context: &InstallContext, plan: &InstallPlan) -> Vec<InstallStep> {
    let mut steps = skipped_steps();
    set_plan(
        &mut steps,
        InstallStepKind::Prepare,
        StepStatus::Planned,
        "create the update folders, take the update lock and sweep old staging folders",
    );
    match &plan.source {
        InstallSource::Feed { .. } => {
            let cached = context.download_dir().join(artifact_file_name(plan));
            if artifact_ok(&cached, plan) {
                set_plan(
                    &mut steps,
                    InstallStepKind::Download,
                    StepStatus::Skipped,
                    format!("verified artifact already present: {}", cached.display()),
                );
            } else {
                set_plan(
                    &mut steps,
                    InstallStepKind::Download,
                    StepStatus::Planned,
                    "download the archive with DownloadQueue into the updates/downloads folder",
                );
            }
            set_plan(
                &mut steps,
                InstallStepKind::VerifyArtifact,
                StepStatus::Planned,
                "check the archive size and SHA-256 against the plan",
            );
        }
        InstallSource::LocalArchive { path } => {
            set_plan(
                &mut steps,
                InstallStepKind::Download,
                StepStatus::Skipped,
                "local archive: nothing to download",
            );
            set_plan(
                &mut steps,
                InstallStepKind::VerifyArtifact,
                StepStatus::Planned,
                format!(
                    "check {} against the planned size and SHA-256",
                    path.display()
                ),
            );
        }
        InstallSource::StagedDirectory { .. } => {
            set_plan(
                &mut steps,
                InstallStepKind::Download,
                StepStatus::Skipped,
                "staged directory: nothing to download",
            );
            set_plan(
                &mut steps,
                InstallStepKind::VerifyArtifact,
                StepStatus::Skipped,
                "the staged directory is verified file by file",
            );
        }
    }
    let unpack_detail = match &plan.source {
        InstallSource::StagedDirectory { .. } => {
            "copy the staged directory into a fresh staging folder"
        }
        _ => "unpack the archive into a fresh staging folder (tar, tar.gz, tar.xz via system liblzma, or zip with stored/deflated members)",
    };
    set_plan(
        &mut steps,
        InstallStepKind::Unpack,
        StepStatus::Planned,
        unpack_detail,
    );
    set_plan(
        &mut steps,
        InstallStepKind::VerifyPackage,
        StepStatus::Planned,
        "check the manifest hash, component identity, package size and every file hash",
    );
    if context.test_start.is_some() {
        set_plan(
            &mut steps,
            InstallStepKind::TestStart,
            StepStatus::Planned,
            "run the configured test-start hook on the verified staging folder before activation",
        );
    } else {
        set_plan(
            &mut steps,
            InstallStepKind::TestStart,
            StepStatus::Skipped,
            "no test-start hook is configured",
        );
    }
    let base_exists = exists_no_follow(&context.live_dir(&plan.component).join(plan.folder_name()));
    if base_exists {
        set_plan(
            &mut steps,
            InstallStepKind::Backup,
            StepStatus::Planned,
            "move a conflicting installed folder to the backup folder if the plain name is already taken",
        );
    } else {
        set_plan(
            &mut steps,
            InstallStepKind::Backup,
            StepStatus::Skipped,
            "no installed folder with the same name",
        );
    }
    set_plan(
        &mut steps,
        InstallStepKind::Activate,
        StepStatus::Planned,
        "move the verified staging folder into the live component folder",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Prune,
        StepStatus::Planned,
        "move versions beyond the retention count to the backup folder",
    );
    set_plan(
        &mut steps,
        InstallStepKind::RecordState,
        StepStatus::Planned,
        "write state.json atomically (active, previous, pin cleared, versions, history)",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Cleanup,
        StepStatus::Planned,
        "remove the staging folder and the downloaded archive",
    );
    steps
}

fn skipped_steps() -> Vec<InstallStep> {
    STEP_ORDER
        .iter()
        .map(|&kind| InstallStep {
            kind,
            status: StepStatus::Skipped,
            detail: Some("not part of this operation".to_string()),
        })
        .collect()
}

fn set_plan(
    steps: &mut [InstallStep],
    kind: InstallStepKind,
    status: StepStatus,
    detail: impl Into<String>,
) {
    if let Some(step) = steps.iter_mut().find(|step| step.kind == kind) {
        step.status = status;
        let detail = detail.into();
        step.detail = if detail.is_empty() {
            None
        } else {
            Some(detail)
        };
    }
}

fn planned_steps_for_rollback() -> Vec<InstallStep> {
    let mut steps = skipped_steps();
    set_plan(
        &mut steps,
        InstallStepKind::Prepare,
        StepStatus::Planned,
        "take the update lock and read state.json",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Download,
        StepStatus::Skipped,
        "rollback downloads nothing",
    );
    set_plan(
        &mut steps,
        InstallStepKind::VerifyArtifact,
        StepStatus::Skipped,
        "rollback downloads nothing",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Unpack,
        StepStatus::Skipped,
        "the previous package is already unpacked in the live folder",
    );
    set_plan(
        &mut steps,
        InstallStepKind::VerifyPackage,
        StepStatus::Planned,
        "verify the previous package's manifest hash, identity and every file hash",
    );
    set_plan(
        &mut steps,
        InstallStepKind::TestStart,
        StepStatus::Skipped,
        "rollback test-starts nothing; the previous version was already installed",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Backup,
        StepStatus::Skipped,
        "version folders are immutable; no installed folder is moved aside",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Activate,
        StepStatus::Skipped,
        "the previous package already sits in the live folder; the switch is recorded in state.json",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Prune,
        StepStatus::Planned,
        "keep the new active and previous versions; move older ones to the backup folder",
    );
    set_plan(
        &mut steps,
        InstallStepKind::RecordState,
        StepStatus::Planned,
        "write state.json atomically (active, previous, pin on the restored version, history)",
    );
    set_plan(
        &mut steps,
        InstallStepKind::Cleanup,
        StepStatus::Skipped,
        "rollback stages nothing",
    );
    steps
}

fn planned_steps_for_pin(folder: &str, unpin: bool) -> Vec<InstallStep> {
    let mut steps = skipped_steps();
    set_plan(
        &mut steps,
        InstallStepKind::Prepare,
        StepStatus::Planned,
        "take the update lock and read state.json",
    );
    set_plan(
        &mut steps,
        InstallStepKind::VerifyPackage,
        StepStatus::Planned,
        format!("verify the installed package {folder} (manifest hash, identity, every file hash)"),
    );
    set_plan(
        &mut steps,
        InstallStepKind::RecordState,
        StepStatus::Planned,
        if unpin {
            "write state.json atomically (clear pin, history)"
        } else {
            "write state.json atomically (pin, history)"
        },
    );
    for step in &mut steps {
        if step.status == StepStatus::Skipped {
            step.detail = Some(
                if unpin {
                    "unpin only changes the recorded preference"
                } else {
                    "pin only changes the recorded preference"
                }
                .to_string(),
            );
        }
    }
    steps
}

// ---------------------------------------------------------------------------
// errors, steps, result
// ---------------------------------------------------------------------------

/// Why an installer operation stopped. Messages carry Upstream's wording where
/// a matching baseline exists ("the package's manifest is not the one the
/// signed feed names; not installed", "the archive contains a '..' segment").
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallErrorKind {
    InvalidPlan(String),
    Busy(String),
    InvalidState(String),
    Io {
        path: PathBuf,
        action: &'static str,
        message: String,
    },
    UnsupportedArchive(String),
    UnsafeArchive(String),
    Verification(String),
    Manifest(String),
    Integrity(String),
    Mismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    Download(String),
    RollbackUnavailable(String),
    InvalidRequest(String),
    /// The engine test-start hook refused the staged package.
    TestStart(String),
}

impl fmt::Display for InstallErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlan(message) => write!(f, "invalid install plan: {message}"),
            Self::Busy(message) => f.write_str(message),
            Self::InvalidState(message) => write!(f, "invalid installer state: {message}"),
            Self::Io {
                path,
                action,
                message,
            } => write!(f, "could not {action} {}: {message}", path.display()),
            Self::UnsupportedArchive(message) => f.write_str(message),
            Self::UnsafeArchive(message) => write!(f, "the archive was refused: {message}"),
            Self::Verification(message) => f.write_str(message),
            Self::Manifest(message) => f.write_str(message),
            Self::Integrity(message) => f.write_str(message),
            Self::Mismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "the package says something different from the signed feed ({field}: expected {expected}, got {actual}); not installed"
            ),
            Self::Download(message) => write!(f, "the download did not finish: {message}"),
            Self::RollbackUnavailable(message) => f.write_str(message),
            Self::InvalidRequest(message) => f.write_str(message),
            Self::TestStart(reason) => write!(
                f,
                "the staged engine failed its test start, so it was not installed; the current engine is unchanged ({reason})"
            ),
        }
    }
}

impl std::error::Error for InstallErrorKind {}

/// Failure with the step that failed and the state of every step at that
/// point. The live component folder is unchanged whenever the failed step is
/// before `RecordState`; failures in `RecordState` restore what the install
/// moved (best effort) before returning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallError {
    pub step: Option<InstallStepKind>,
    pub kind: InstallErrorKind,
    pub steps: Vec<InstallStep>,
}

impl InstallError {
    fn plain(kind: InstallErrorKind) -> Self {
        Self {
            step: None,
            kind,
            steps: Vec::new(),
        }
    }
}

impl fmt::Display for InstallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.step {
            Some(step) => write!(f, "{} (at step {})", self.kind, step.as_str()),
            None => write!(f, "{}", self.kind),
        }
    }
}

impl std::error::Error for InstallError {}

impl From<InstallErrorKind> for InstallError {
    fn from(kind: InstallErrorKind) -> Self {
        Self::plain(kind)
    }
}

/// The steps of the installer state machine, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InstallStepKind {
    Prepare,
    Download,
    VerifyArtifact,
    Unpack,
    VerifyPackage,
    TestStart,
    Backup,
    Activate,
    Prune,
    RecordState,
    Cleanup,
}

impl InstallStepKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::Download => "download",
            Self::VerifyArtifact => "verify-artifact",
            Self::Unpack => "unpack",
            Self::VerifyPackage => "verify-package",
            Self::TestStart => "test-start",
            Self::Backup => "backup",
            Self::Activate => "activate",
            Self::Prune => "prune",
            Self::RecordState => "record-state",
            Self::Cleanup => "cleanup",
        }
    }
}

impl fmt::Display for InstallStepKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Status of one step: planned (dry run or not reached yet), completed,
/// skipped (not needed), or failed (the error names why).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StepStatus {
    Planned,
    Completed,
    Skipped,
    Failed,
}

/// One step of an install/rollback/pin run with its status and a plain
/// detail line for logs and tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallStep {
    pub kind: InstallStepKind,
    pub status: StepStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl InstallStep {
    #[must_use]
    pub fn detail(&self, kind: InstallStepKind) -> Option<&str> {
        if self.kind == kind {
            self.detail.as_deref()
        } else {
            None
        }
    }
}

struct StepLog {
    steps: Vec<InstallStep>,
}

impl StepLog {
    fn new(steps: Vec<InstallStep>) -> Self {
        Self { steps }
    }

    fn set(&mut self, kind: InstallStepKind, status: StepStatus, detail: &str) {
        if let Some(step) = self.steps.iter_mut().find(|step| step.kind == kind) {
            step.status = status;
            step.detail = if detail.is_empty() {
                None
            } else {
                Some(detail.to_string())
            };
        }
    }

    fn complete(&mut self, kind: InstallStepKind, detail: &str) {
        self.set(kind, StepStatus::Completed, detail);
    }

    fn skip(&mut self, kind: InstallStepKind, detail: &str) {
        self.set(kind, StepStatus::Skipped, detail);
    }

    fn fail(&mut self, kind: InstallStepKind, detail: &str) {
        self.set(kind, StepStatus::Failed, detail);
    }

    fn skip_all_planned(&mut self, detail: &str) {
        for step in &mut self.steps {
            if step.status == StepStatus::Planned {
                step.status = StepStatus::Skipped;
                step.detail = Some(detail.to_string());
            }
        }
    }

    fn into_steps(self) -> Vec<InstallStep> {
        self.steps
    }

    fn error_with(
        &mut self,
        step: Option<InstallStepKind>,
        kind: InstallErrorKind,
    ) -> InstallError {
        InstallError {
            step,
            kind,
            steps: std::mem::take(&mut self.steps),
        }
    }
}

fn fail_step<T>(
    log: &mut StepLog,
    step: InstallStepKind,
    kind: InstallErrorKind,
) -> Result<T, InstallError> {
    let message = kind.to_string();
    log.fail(step, &message);
    Err(log.error_with(Some(step), kind))
}

macro_rules! attempt {
    ($log:expr, $step:ident, $expr:expr) => {
        match $expr {
            Ok(value) => value,
            Err(kind) => return fail_step(&mut $log, InstallStepKind::$step, kind),
        }
    };
}

/// What an operation did (or would do in a dry run).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InstallStatus {
    /// A new version was unpacked, verified and made the active folder.
    Installed,
    /// Nothing was installed: the active version is already this package
    /// (verified on disk), or a newer version is active and `force` is off.
    UpToDate,
    /// The active pointer went back to the previous version, which is pinned.
    RolledBack,
    /// The recorded pin now names the requested installed version.
    Pinned,
    /// The recorded pin was cleared.
    Unpinned,
    /// Dry run: nothing was changed.
    DryRun,
}

/// Result of one install, rollback, pin or unpin call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallResult {
    pub component: String,
    pub status: InstallStatus,
    /// The version the operation resulted in (or would result in in a dry run).
    pub version: String,
    pub previous_version: Option<String>,
    /// The active folder after the operation; in a dry run this is the current
    /// active folder (`None` when nothing is active yet).
    pub active_folder: Option<String>,
    pub pinned: Option<String>,
    pub changed: bool,
    pub dry_run: bool,
    /// `<components>/.updates/backups/<component>` when this call moved at
    /// least one folder there.
    pub backup_dir: Option<PathBuf>,
    pub note: Option<String>,
    pub steps: Vec<InstallStep>,
}

impl InstallResult {
    #[must_use]
    pub fn step(&self, kind: InstallStepKind) -> Option<&InstallStep> {
        self.steps.iter().find(|step| step.kind == kind)
    }
}

// ---------------------------------------------------------------------------
// persistent bookkeeping
// ---------------------------------------------------------------------------

/// One installed version folder recorded in `state.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InstalledVersion {
    /// Package id (`upstream-engine`, a shape id, `upstream-control`, `upstream-app`).
    pub package_id: String,
    pub version: String,
    /// Engine manifest SHA-256; empty for Control/App payloads.
    pub manifest_sha256: String,
    /// Archive SHA-256; empty for a staged directory.
    pub artifact_sha256: String,
    pub installed_at: String,
    pub installed_bytes: u64,
    /// SHA-256 over the installed regular files (path, size, file SHA-256);
    /// empty on legacy records written before this field existed.
    #[serde(default)]
    pub payload_sha256: String,
    /// Verified entry file relative to the folder (manifest entrypoint,
    /// Control `entry`; empty when the kind has no single entry).
    #[serde(default)]
    pub entry: String,
    /// Component kind this version was installed as (serde default Engine for
    /// records written before the field existed).
    #[serde(default)]
    pub kind: ComponentKind,
}

/// Bookkeeping of one component slot (`engine`, `control`, `app`,
/// `shapes/<shape>/engine`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComponentRecord {
    /// Folder name (under the component's live folder) a start should use.
    pub active: Option<String>,
    /// Folder name the last switch/update left behind for rollback.
    pub previous: Option<String>,
    /// Folder name a person asked for (rollback or [`pin`]); a successful
    /// install clears it, like Upstream's engine update.
    pub pinned: Option<String>,
    /// Every tracked folder with the identity it was installed with.
    pub versions: BTreeMap<String, InstalledVersion>,
    /// Kind of the component slot; serde default Engine for state written
    /// before component kinds existed.
    #[serde(default)]
    pub kind: ComponentKind,
}

impl ComponentRecord {
    /// A fresh, normalized record for one component kind.
    #[must_use]
    pub fn with_kind(kind: ComponentKind) -> Self {
        Self {
            kind,
            ..Self::default()
        }
    }

    /// Normalize a loaded record: drop folder names that cannot live inside
    /// the component folder, infer a non-engine kind from the tracked versions
    /// when the record still carries the serde default, and clear pointers
    /// (`active`, `previous`, `pinned`) that name no tracked version or that
    /// make `previous` equal to `active`.
    pub fn normalize(&mut self) {
        self.versions.retain(|folder, _| safe_child_name(folder));
        if self.kind == ComponentKind::Engine {
            let candidate = self
                .active
                .as_ref()
                .and_then(|folder| self.versions.get(folder))
                .map(|version| version.kind)
                .or_else(|| self.versions.values().next().map(|version| version.kind));
            if let Some(kind) = candidate {
                if kind != ComponentKind::Engine
                    && self.versions.values().all(|version| version.kind == kind)
                {
                    self.kind = kind;
                }
            }
        }
        if self
            .active
            .as_deref()
            .is_some_and(|folder| !self.versions.contains_key(folder))
        {
            self.active = None;
        }
        if self.previous.as_deref().is_some_and(|folder| {
            !self.versions.contains_key(folder) || Some(folder) == self.active.as_deref()
        }) {
            self.previous = None;
        }
        if self
            .pinned
            .as_deref()
            .is_some_and(|folder| !self.versions.contains_key(folder))
        {
            self.pinned = None;
        }
    }
}

/// One history line (last [`HISTORY_LIMIT`] entries are kept).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub at: String,
    pub action: String,
    pub component: String,
    pub from: Option<String>,
    pub to: Option<String>,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Contents of `<components>/.updates/state.json`. A damaged or unknown-schema
/// file reads as empty, like Upstream's `State._read` / `ComponentStore.state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InstallerState {
    pub schema_version: u32,
    pub components: BTreeMap<String, ComponentRecord>,
    pub history: Vec<HistoryEntry>,
}

impl Default for InstallerState {
    fn default() -> Self {
        Self {
            schema_version: STATE_SCHEMA_VERSION,
            components: BTreeMap::new(),
            history: Vec::new(),
        }
    }
}

impl InstallerState {
    /// Normalize every component record (see [`ComponentRecord::normalize`]).
    pub fn normalize(&mut self) {
        for record in self.components.values_mut() {
            record.normalize();
        }
    }

    /// Read `state.json` without creating anything. Missing, damaged or
    /// unknown-schema state reads as the empty default state; a loaded state
    /// is normalized (unsafe folder keys dropped, dangling pointers cleared,
    /// non-engine kind inferred from tracked versions).
    pub fn load(context: &InstallContext) -> Result<Self, InstallErrorKind> {
        let path = context.state_path();
        match fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice::<Self>(&bytes) {
                Ok(mut state) if state.schema_version == STATE_SCHEMA_VERSION => {
                    state.normalize();
                    Ok(state)
                }
                _ => Ok(Self::default()),
            },
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(InstallErrorKind::InvalidState(format!(
                "could not read {}: {error}",
                path.display()
            ))),
        }
    }

    #[must_use]
    pub fn component(&self, component: &str) -> Option<&ComponentRecord> {
        self.components.get(component)
    }

    fn section_mut(&mut self, component: &str) -> &mut ComponentRecord {
        self.components.entry(component.to_string()).or_default()
    }

    #[must_use]
    pub fn active_folder(&self, component: &str) -> Option<&str> {
        self.component(component)
            .and_then(|record| record.active.as_deref())
    }

    #[must_use]
    pub fn pinned_folder(&self, component: &str) -> Option<&str> {
        self.component(component)
            .and_then(|record| record.pinned.as_deref())
    }

    fn push_history(&mut self, entry: HistoryEntry) {
        self.history.push(entry);
        if self.history.len() > HISTORY_LIMIT {
            let excess = self.history.len() - HISTORY_LIMIT;
            self.history.drain(0..excess);
        }
    }
}

fn save_state(context: &InstallContext, state: &InstallerState) -> Result<(), InstallErrorKind> {
    let updates = context.updates_dir();
    fs::create_dir_all(&updates)
        .map_err(|error| io_err(&updates, "create the updates folder", error))?;
    let mut text = serde_json::to_string_pretty(state).map_err(|error| {
        InstallErrorKind::InvalidState(format!("could not serialize state: {error}"))
    })?;
    text.push('\n');
    let path = context.state_path();
    crate::download::atomic_write_text(&path, &text)
        .map_err(|error| io_err(&path, "write state.json", error))
}

fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

fn version_of(state: &InstallerState, component: &str, folder: Option<&String>) -> Option<String> {
    let folder = folder?;
    state
        .component(component)
        .and_then(|record| record.versions.get(folder))
        .map(|record| record.version.clone())
}

// ---------------------------------------------------------------------------
// the update lock
// ---------------------------------------------------------------------------

/// Single-writer guard: an exclusive-by-creation file under `.updates`.
struct UpdateLock {
    path: PathBuf,
}

impl UpdateLock {
    fn acquire(context: &InstallContext) -> Result<Self, InstallErrorKind> {
        let updates = context.updates_dir();
        fs::create_dir_all(&updates)
            .map_err(|error| io_err(&updates, "create the updates folder", error))?;
        let path = updates.join(LOCK_FILE);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={} at={}", std::process::id(), now_iso());
                Ok(Self { path })
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                Err(InstallErrorKind::Busy(format!(
                    "another update is already running for this component folder (lock file {})",
                    path.display()
                )))
            }
            Err(error) => Err(io_err(&path, "create the update lock", error)),
        }
    }
}

impl Drop for UpdateLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A fresh staging folder is removed when its guard drops unless disarmed.
struct StageGuard {
    path: Option<PathBuf>,
}

impl StageGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = fs::remove_dir_all(path);
        }
    }
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

fn io_err(path: &Path, action: &'static str, error: impl fmt::Display) -> InstallErrorKind {
    InstallErrorKind::Io {
        path: path.to_path_buf(),
        action,
        message: error.to_string(),
    }
}

fn exists_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

fn unique_nonce() -> String {
    let counter = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{nanos:x}{counter:x}")
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn valid_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        && value != "."
        && value != ".."
}

/// A single safe path component (a version folder or a name segment).
fn safe_child_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_' | b'+'))
}

fn validate_component_path(component: &str) -> Result<(), InstallErrorKind> {
    if component.is_empty() || component.len() > 128 || component.contains('\\') {
        return Err(InstallErrorKind::InvalidPlan(format!(
            "component {component:?} is not a safe relative component path"
        )));
    }
    let mut segments = 0;
    for segment in component.split('/') {
        segments += 1;
        if !safe_child_name(segment) {
            return Err(InstallErrorKind::InvalidPlan(format!(
                "component {component:?} is not a safe relative component path"
            )));
        }
    }
    if segments > 4 {
        return Err(InstallErrorKind::InvalidPlan(format!(
            "component {component:?} is nested too deeply"
        )));
    }
    Ok(())
}

fn validate_folder_name(folder: &str) -> Result<(), InstallErrorKind> {
    if !safe_child_name(folder) {
        return Err(InstallErrorKind::InvalidPlan(format!(
            "{folder:?} is not a safe version folder name"
        )));
    }
    Ok(())
}

fn artifact_file_name(plan: &InstallPlan) -> String {
    format!("{}.{}", &plan.sha256[..16], plan.format)
}

fn artifact_ok(path: &Path, plan: &InstallPlan) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_file())
        .unwrap_or(false)
        && verify_file_hashes(path, plan.size, &plan.sha256, &[]).is_ok()
}

fn verify_artifact_file(path: &Path, plan: &InstallPlan) -> Result<(), InstallErrorKind> {
    verify_file_hashes(path, plan.size, &plan.sha256, &[])
        .map(|_| ())
        .map_err(|error| InstallErrorKind::Verification(error.to_string()))
}

/// Recognise an archive format from a file name or URL path by suffix,
/// case-insensitively (`updater._archive_format`). Query strings and fragments
/// are ignored.
#[must_use]
pub fn archive_format_from_name(name: &str) -> Option<&'static str> {
    let path = name.split(['?', '#']).next().unwrap_or("");
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        Some("tar.gz")
    } else if lower.ends_with(".tar.xz") || lower.ends_with(".txz") {
        Some("tar.xz")
    } else if lower.ends_with(".zip") {
        Some("zip")
    } else if lower.ends_with(".tar") {
        Some("tar")
    } else {
        None
    }
}

/// Normalize a plan's archive format: use the declared format (lowercased) or
/// derive it from the URL when empty; refuse a declared format that disagrees
/// with a recognizable URL suffix.
fn plan_format_from_url(url: &str, declared: &str) -> Result<String, InstallError> {
    let detected = archive_format_from_name(url);
    let declared = declared.trim();
    if declared.is_empty() {
        detected.map(str::to_owned).ok_or_else(|| {
            InstallError::plain(InstallErrorKind::InvalidPlan(format!(
                "the package has no format and its URL does not name a known archive: {url}"
            )))
        })
    } else {
        let format = declared.to_ascii_lowercase();
        if let Some(detected) = detected {
            if detected != format {
                return Err(InstallError::plain(InstallErrorKind::InvalidPlan(format!(
                    "the package format {format:?} does not match the archive its URL names ({detected:?})"
                ))));
            }
        }
        Ok(format)
    }
}

fn format_unsupported(format: &str) -> InstallErrorKind {
    InstallErrorKind::UnsupportedArchive(match format {
        "tar.xz" => "the `tar.xz` archive needs the system liblzma (lzma_stream_buffer_decode) and it could not be loaded; unpack it with an external tool and install the unpacked folder (staged directory) or use a tar.gz/zip archive; nothing was downloaded".to_string(),
        other => format!(
            "unsupported archive format {other:?}; the formats this build unpacks are tar, tar.gz, tar.xz (system liblzma) and zip (stored or deflated members)"
        ),
    })
}

fn archive_format_supported(format: &str) -> Result<(), InstallErrorKind> {
    match format {
        "tar" | "tar.gz" | "zip" => Ok(()),
        "tar.xz" if xz_runtime::available() => Ok(()),
        other => Err(format_unsupported(other)),
    }
}

fn prepare_directories(context: &InstallContext) -> Result<(), InstallErrorKind> {
    for directory in [
        context.updates_dir(),
        context.download_dir(),
        context.backups_dir(),
        context.staging_root(),
    ] {
        fs::create_dir_all(&directory)
            .map_err(|error| io_err(&directory, "create the update folder", error))?;
    }
    let staging = context.staging_root();
    let entries = fs::read_dir(&staging)
        .map_err(|error| io_err(&staging, "read the staging folder", error))?;
    for entry in entries.flatten() {
        let path = entry.path();
        let removed = if entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        let _ = removed;
    }
    Ok(())
}

fn unique_stage(context: &InstallContext) -> Result<PathBuf, InstallErrorKind> {
    let base = context.staging_root();
    fs::create_dir_all(&base).map_err(|error| io_err(&base, "create the staging folder", error))?;
    for _ in 0..128 {
        let candidate = base.join(format!("s-{}", unique_nonce()));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_err(&candidate, "create a staging folder", error)),
        }
    }
    Err(InstallErrorKind::Io {
        path: base,
        action: "create a staging folder",
        message: "no unique staging name was found".to_string(),
    })
}

fn move_to_backup(
    context: &InstallContext,
    component: &str,
    from: &Path,
) -> Result<PathBuf, InstallErrorKind> {
    let backup_dir = context.backup_dir_for(component);
    fs::create_dir_all(&backup_dir)
        .map_err(|error| io_err(&backup_dir, "create the backup folder", error))?;
    let folder = from
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            InstallErrorKind::InvalidState(format!("{} has no usable folder name", from.display()))
        })?;
    let target = loop {
        let candidate = backup_dir.join(format!("{folder}-{}", unique_nonce()));
        if !exists_no_follow(&candidate) {
            break candidate;
        }
    };
    move_dir_into_place(from, &target)?;
    Ok(target)
}

fn restore_moves(moves: &[(PathBuf, PathBuf)]) {
    for (backup, original) in moves.iter().rev() {
        if exists_no_follow(original) {
            continue;
        }
        if let Some(parent) = original.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::rename(backup, original).is_err() {
            let _ = copy_tree_bounded(backup, original, u64::MAX);
            if exists_no_follow(original) {
                let _ = fs::remove_dir_all(backup);
            }
        }
    }
}

/// Rename a directory into place; if the rename is refused (for example a
/// different filesystem), copy beside the target and rename the copy, like
/// Upstream's `_move_dir`. `destination` must not exist.
fn move_dir_into_place(source: &Path, destination: &Path) -> Result<(), InstallErrorKind> {
    match fs::rename(source, destination) {
        Ok(()) => Ok(()),
        Err(rename_error) => {
            let parent = destination.parent().ok_or_else(|| InstallErrorKind::Io {
                path: destination.to_path_buf(),
                action: "move the package",
                message: "the destination has no parent folder".to_string(),
            })?;
            fs::create_dir_all(parent)
                .map_err(|error| io_err(parent, "create the live folder", error))?;
            let incoming = parent.join(format!(".incoming-{}", unique_nonce()));
            if let Err(copy_error) = copy_tree_bounded(source, &incoming, u64::MAX) {
                let _ = fs::remove_dir_all(&incoming);
                return Err(InstallErrorKind::Io {
                    path: destination.to_path_buf(),
                    action: "move the package",
                    message: format!(
                        "rename failed ({rename_error}); copying it did not work either ({copy_error})"
                    ),
                });
            }
            match fs::rename(&incoming, destination) {
                Ok(()) => {
                    let _ = fs::remove_dir_all(source);
                    Ok(())
                }
                Err(error) => {
                    let _ = fs::remove_dir_all(&incoming);
                    Err(io_err(destination, "move the package", error))
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// tree safety, copying and payload verification
// ---------------------------------------------------------------------------

fn check_tree(root: &Path, bound: Option<u64>) -> Result<u64, InstallErrorKind> {
    let meta =
        fs::symlink_metadata(root).map_err(|error| io_err(root, "inspect the package", error))?;
    if !meta.file_type().is_dir() {
        return Err(InstallErrorKind::Verification(format!(
            "{} is not a package folder",
            root.display()
        )));
    }
    let mut total = 0_u64;
    check_tree_dir(root, bound, &mut total)?;
    Ok(total)
}

fn check_tree_dir(dir: &Path, bound: Option<u64>, total: &mut u64) -> Result<(), InstallErrorKind> {
    let entries =
        fs::read_dir(dir).map_err(|error| io_err(dir, "read the package folder", error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io_err(dir, "read the package folder", error))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|error| io_err(&path, "inspect the package entry", error))?;
        if file_type.is_dir() {
            check_tree_dir(&path, bound, total)?;
        } else if file_type.is_file() {
            let length = entry
                .metadata()
                .map_err(|error| io_err(&path, "inspect the package file", error))?
                .len();
            *total = total.checked_add(length).ok_or_else(|| {
                InstallErrorKind::Verification("the package size overflows".to_string())
            })?;
            if let Some(limit) = bound {
                if *total > limit {
                    return Err(InstallErrorKind::Verification(format!(
                        "the package holds {total} bytes, the plan allows {limit}; not unpacked"
                    )));
                }
            }
        } else {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the package contains a link or special file: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn copy_tree_bounded(
    source: &Path,
    destination: &Path,
    bound: u64,
) -> Result<u64, InstallErrorKind> {
    let meta = fs::symlink_metadata(source)
        .map_err(|error| io_err(source, "inspect the staged package", error))?;
    if !meta.file_type().is_dir() {
        return Err(InstallErrorKind::Verification(format!(
            "{} is not a directory",
            source.display()
        )));
    }
    fs::create_dir_all(destination)
        .map_err(|error| io_err(destination, "create the staging folder", error))?;
    let mut total = 0_u64;
    copy_tree_dir(source, destination, bound, &mut total)?;
    Ok(total)
}

fn copy_tree_dir(
    source: &Path,
    destination: &Path,
    bound: u64,
    total: &mut u64,
) -> Result<(), InstallErrorKind> {
    let entries =
        fs::read_dir(source).map_err(|error| io_err(source, "read the package folder", error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io_err(source, "read the package folder", error))?;
        let from = entry.path();
        let to = destination.join(entry.file_name());
        let file_type = entry
            .file_type()
            .map_err(|error| io_err(&from, "inspect the package entry", error))?;
        if file_type.is_dir() {
            fs::create_dir_all(&to)
                .map_err(|error| io_err(&to, "create a package folder", error))?;
            copy_tree_dir(&from, &to, bound, total)?;
        } else if file_type.is_file() {
            let length = entry
                .metadata()
                .map_err(|error| io_err(&from, "inspect the package file", error))?
                .len();
            *total = total.checked_add(length).ok_or_else(|| {
                InstallErrorKind::Verification("the package size overflows".to_string())
            })?;
            if *total > bound {
                return Err(InstallErrorKind::Verification(format!(
                    "the package holds more than the {bound} bytes the plan allows; not unpacked"
                )));
            }
            fs::copy(&from, &to).map_err(|error| io_err(&to, "copy a package file", error))?;
        } else {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the package contains a link or special file: {}",
                from.display()
            )));
        }
    }
    Ok(())
}

fn manifest_hash_if_regular(folder: &Path) -> Option<String> {
    let manifest = folder.join(COMPONENT_MANIFEST_FILE);
    let meta = fs::symlink_metadata(&manifest).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    crate::download::sha256_file(&manifest).ok()
}

/// The verified identity of a staged payload.
struct VerifiedPayload {
    package_id: String,
    version: String,
    /// Entry file relative to the payload (empty when the kind has none).
    entrypoint: String,
    file_count: usize,
    /// SHA-256 over every regular file (path, size and file hash).
    payload_sha256: String,
}

/// Check an unpacked payload against the plan. Engine payloads are checked
/// against `engine-component.json` (manifest hash, identity fields, package
/// size bound, every listed file's size and SHA-256). Control/App payloads
/// have no engine manifest: they are checked for a safe tree, the size bound
/// and the optional entry file, and summarized by a payload digest.
fn verify_payload(folder: &Path, plan: &InstallPlan) -> Result<VerifiedPayload, InstallErrorKind> {
    match plan.kind {
        ComponentKind::Engine => verify_engine_payload(folder, plan),
        ComponentKind::Control | ComponentKind::App => verify_tree_payload(folder, plan),
    }
}

fn verify_engine_payload(
    folder: &Path,
    plan: &InstallPlan,
) -> Result<VerifiedPayload, InstallErrorKind> {
    let meta = fs::symlink_metadata(folder)
        .map_err(|error| io_err(folder, "inspect the staged package", error))?;
    if !meta.file_type().is_dir() {
        return Err(InstallErrorKind::Verification(format!(
            "{} is not a package folder",
            folder.display()
        )));
    }
    let manifest_path = folder.join(COMPONENT_MANIFEST_FILE);
    let manifest_meta = fs::symlink_metadata(&manifest_path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            InstallErrorKind::Verification(format!("the package has no {COMPONENT_MANIFEST_FILE}"))
        } else {
            io_err(&manifest_path, "read the package manifest", error)
        }
    })?;
    if !manifest_meta.file_type().is_file() {
        return Err(InstallErrorKind::Verification(format!(
            "the package has no regular {COMPONENT_MANIFEST_FILE}"
        )));
    }
    let manifest_sha = crate::download::sha256_file(&manifest_path)
        .map_err(|error| io_err(&manifest_path, "hash the package manifest", error))?;
    if !manifest_sha.eq_ignore_ascii_case(&plan.manifest_sha256) {
        return Err(InstallErrorKind::Verification(
            "the package's manifest is not the one the signed feed names; not installed"
                .to_string(),
        ));
    }
    let package = read_component_package(folder, &plan.package_id).map_err(|problem| {
        InstallErrorKind::Manifest(format!("the package manifest is invalid: {problem}"))
    })?;
    let mismatch = |field: &'static str, expected: &str, actual: &str| {
        if expected != actual {
            Err(InstallErrorKind::Mismatch {
                field,
                expected: expected.to_string(),
                actual: actual.to_string(),
            })
        } else {
            Ok(())
        }
    };
    mismatch("version", &plan.version, &package.version)?;
    mismatch("platform", &plan.platform, &package.platform)?;
    mismatch("backend", &plan.backend, &package.backend)?;
    mismatch("variant", &plan.variant, &package.variant)?;
    mismatch("build_id", &plan.build_id, &package.build_id)?;
    mismatch("shape", &plan.shape, package.shape.as_deref().unwrap_or(""))?;
    check_tree(folder, Some(plan.installed_bytes))?;
    verify_component_package(&package, PackageVerifyMode::Full).map_err(|problem| {
        InstallErrorKind::Integrity(format!("the package failed its check: {problem}"))
    })?;
    let (payload_sha256, _file_count, _total_bytes) = payload_digest(folder)?;
    Ok(VerifiedPayload {
        package_id: package.id.clone(),
        version: package.version.clone(),
        entrypoint: package.entrypoint.clone(),
        file_count: package.files.len(),
        payload_sha256,
    })
}

fn verify_tree_payload(
    folder: &Path,
    plan: &InstallPlan,
) -> Result<VerifiedPayload, InstallErrorKind> {
    let meta = fs::symlink_metadata(folder)
        .map_err(|error| io_err(folder, "inspect the staged package", error))?;
    if !meta.file_type().is_dir() {
        return Err(InstallErrorKind::Verification(format!(
            "{} is not a package folder",
            folder.display()
        )));
    }
    check_tree(folder, Some(plan.installed_bytes))?;
    if let Some(relative) = safe_entry_path(&plan.entry)? {
        let target = folder.join(&relative);
        let entry_meta = fs::symlink_metadata(&target).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                InstallErrorKind::Verification(format!(
                    "the package has no entry file {:?}",
                    plan.entry
                ))
            } else {
                io_err(&target, "inspect the package entry", error)
            }
        })?;
        if !entry_meta.file_type().is_file() {
            return Err(InstallErrorKind::Verification(format!(
                "the package entry {:?} is not a regular file",
                plan.entry
            )));
        }
    }
    let (payload_sha256, file_count, _total_bytes) = payload_digest(folder)?;
    Ok(VerifiedPayload {
        package_id: plan.package_id.clone(),
        version: plan.version.clone(),
        entrypoint: plan.entry.clone(),
        file_count,
        payload_sha256,
    })
}

/// The relative path of a plan/record `entry`, refusing anything outside the
/// package folder (the same rules as archive member names).
fn safe_entry_path(entry: &str) -> Result<Option<PathBuf>, InstallErrorKind> {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed != entry {
        return Err(InstallErrorKind::InvalidPlan(format!(
            "entry {entry:?} has surrounding whitespace"
        )));
    }
    let (_, relative) = normalize_member_name(trimmed).map_err(|_| {
        InstallErrorKind::InvalidPlan(format!(
            "entry {entry:?} is not a plain relative path inside the package"
        ))
    })?;
    Ok(Some(relative))
}

/// SHA-256 over all regular files under `folder`: for each file in sorted
/// relative-path order, the path length, path bytes, size (little-endian) and
/// file SHA-256 hexadecimal are hashed after a version tag. Symlinks and
/// special files are refused. Returns (digest, file count, total bytes).
fn payload_digest(folder: &Path) -> Result<(String, usize, u64), InstallErrorKind> {
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    collect_payload_files(folder, folder, &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let mut hasher = Sha256::new();
    hasher.update(b"bitinf-installer-tree-v1\0");
    let mut total = 0_u64;
    for (relative, path, size) in &files {
        let digest = crate::download::sha256_file(path)
            .map_err(|error| io_err(path, "hash a package file", error))?;
        hasher.update((relative.len() as u64).to_le_bytes());
        hasher.update(relative.as_bytes());
        hasher.update(size.to_le_bytes());
        hasher.update(digest.as_bytes());
        total = total.checked_add(*size).ok_or_else(|| {
            InstallErrorKind::Verification("the package size overflows".to_string())
        })?;
    }
    let digest = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((digest, files.len(), total))
}

fn collect_payload_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf, u64)>,
) -> Result<(), InstallErrorKind> {
    let entries =
        fs::read_dir(dir).map_err(|error| io_err(dir, "read the package folder", error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io_err(dir, "read the package folder", error))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|error| io_err(&path, "inspect the package entry", error))?;
        if file_type.is_dir() {
            collect_payload_files(root, &path, out)?;
        } else if file_type.is_file() {
            let relative = path.strip_prefix(root).map_err(|_| {
                InstallErrorKind::UnsafeArchive(format!(
                    "a package file escaped its folder: {}",
                    path.display()
                ))
            })?;
            let relative = relative
                .components()
                .map(|component| component.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let size = entry
                .metadata()
                .map_err(|error| io_err(&path, "inspect the package file", error))?
                .len();
            out.push((relative, path, size));
        } else {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the package contains a link or special file: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn verify_installed_folder(
    context: &InstallContext,
    component: &str,
    folder: &str,
    record: Option<&InstalledVersion>,
) -> Result<InstalledTarget, InstallErrorKind> {
    validate_folder_name(folder).map_err(|kind| match kind {
        InstallErrorKind::InvalidPlan(message) => InstallErrorKind::InvalidState(message),
        other => other,
    })?;
    let path = context.live_dir(component).join(folder);
    let meta = fs::symlink_metadata(&path).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            InstallErrorKind::InvalidState(format!(
                "the installed folder {} is missing",
                path.display()
            ))
        } else {
            io_err(&path, "inspect the installed package", error)
        }
    })?;
    if !meta.file_type().is_dir() {
        return Err(InstallErrorKind::InvalidState(format!(
            "{} is not a directory",
            path.display()
        )));
    }
    let kind = record
        .map(|record| record.kind)
        .unwrap_or(ComponentKind::Engine);
    match kind {
        ComponentKind::Engine => {
            let manifest_path = path.join(COMPONENT_MANIFEST_FILE);
            let manifest_sha = match fs::symlink_metadata(&manifest_path) {
                Ok(manifest_meta) if manifest_meta.file_type().is_file() => {
                    crate::download::sha256_file(&manifest_path)
                        .map_err(|error| io_err(&manifest_path, "hash the manifest", error))?
                }
                _ => {
                    return Err(InstallErrorKind::Manifest(format!(
                        "the installed package ({folder}) has no regular {COMPONENT_MANIFEST_FILE}"
                    )))
                }
            };
            let package_id = match record
                .map(|record| record.package_id.clone())
                .filter(|package_id| !package_id.is_empty())
            {
                Some(package_id) => package_id,
                None => {
                    let bytes = fs::read(&manifest_path)
                        .map_err(|error| io_err(&manifest_path, "read the manifest", error))?;
                    let value: serde_json::Value =
                        serde_json::from_slice(&bytes).map_err(|_| {
                            InstallErrorKind::Manifest(format!(
                            "the installed package's {COMPONENT_MANIFEST_FILE} is not valid JSON"
                        ))
                        })?;
                    value
                        .get("id")
                        .and_then(serde_json::Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            InstallErrorKind::Manifest(format!(
                                "the installed package has no id in {COMPONENT_MANIFEST_FILE}"
                            ))
                        })?
                }
            };
            let package = read_component_package(&path, &package_id).map_err(|problem| {
                InstallErrorKind::Manifest(format!(
                    "the installed package's manifest is invalid: {problem}"
                ))
            })?;
            if let Some(record) = record {
                if !manifest_sha.eq_ignore_ascii_case(&record.manifest_sha256) {
                    return Err(InstallErrorKind::Verification(format!(
                        "the installed package ({folder}) no longer matches its recorded manifest; nothing was changed"
                    )));
                }
                if package.version != record.version {
                    return Err(InstallErrorKind::Mismatch {
                        field: "version",
                        expected: record.version.clone(),
                        actual: package.version.clone(),
                    });
                }
            }
            let bound = record
                .map(|record| record.installed_bytes)
                .filter(|bytes| *bytes > 0);
            let total = check_tree(&path, bound)?;
            verify_component_package(&package, PackageVerifyMode::Full).map_err(|problem| {
                InstallErrorKind::Integrity(format!(
                    "the installed package ({folder}) failed its check: {problem}; nothing was changed"
                ))
            })?;
            let (digest, _file_count, _total) = payload_digest(&path)?;
            if let Some(record) = record {
                if !record.payload_sha256.is_empty()
                    && !digest.eq_ignore_ascii_case(&record.payload_sha256)
                {
                    return Err(InstallErrorKind::Verification(format!(
                        "the installed package ({folder}) payload no longer matches its recorded digest; nothing was changed"
                    )));
                }
            }
            let payload_sha256 = record
                .map(|record| record.payload_sha256.clone())
                .filter(|digest| !digest.is_empty())
                .unwrap_or(digest);
            Ok(InstalledTarget {
                folder: folder.to_string(),
                package_id,
                version: package.version,
                manifest_sha256: manifest_sha,
                payload_sha256,
                entry: package.entrypoint,
                kind: ComponentKind::Engine,
                installed_bytes: record
                    .map(|record| record.installed_bytes)
                    .filter(|bytes| *bytes > 0)
                    .unwrap_or(total),
            })
        }
        ComponentKind::Control | ComponentKind::App => {
            let record = record.ok_or_else(|| {
                InstallErrorKind::InvalidState(format!(
                    "the installed {component} folder {folder} has no state record"
                ))
            })?;
            let bound = (record.installed_bytes > 0).then_some(record.installed_bytes);
            check_tree(&path, bound)?;
            if record.payload_sha256.is_empty() {
                return Err(InstallErrorKind::InvalidState(format!(
                    "the installed {component} folder {folder} has no recorded payload digest; it cannot be verified"
                )));
            }
            let (digest, _file_count, total) = payload_digest(&path)?;
            if !digest.eq_ignore_ascii_case(&record.payload_sha256) {
                return Err(InstallErrorKind::Verification(format!(
                    "the installed package ({folder}) payload no longer matches its recorded digest; nothing was changed"
                )));
            }
            if let Some(relative) = safe_entry_path(&record.entry)? {
                let target = path.join(&relative);
                let entry_meta = fs::symlink_metadata(&target).map_err(|error| {
                    if error.kind() == io::ErrorKind::NotFound {
                        InstallErrorKind::Verification(format!(
                            "the installed package ({folder}) has no entry file {:?}",
                            record.entry
                        ))
                    } else {
                        io_err(&target, "inspect the installed entry", error)
                    }
                })?;
                if !entry_meta.file_type().is_file() {
                    return Err(InstallErrorKind::Verification(format!(
                        "the installed package ({folder}) entry {:?} is not a regular file",
                        record.entry
                    )));
                }
            }
            Ok(InstalledTarget {
                folder: folder.to_string(),
                package_id: record.package_id.clone(),
                version: record.version.clone(),
                manifest_sha256: record.manifest_sha256.clone(),
                payload_sha256: digest,
                entry: record.entry.clone(),
                kind: record.kind,
                installed_bytes: if record.installed_bytes > 0 {
                    record.installed_bytes
                } else {
                    total
                },
            })
        }
    }
}

struct InstalledTarget {
    folder: String,
    package_id: String,
    version: String,
    manifest_sha256: String,
    payload_sha256: String,
    entry: String,
    kind: ComponentKind,
    installed_bytes: u64,
}

// ---------------------------------------------------------------------------
// the installed-target decision (no writes other than moving conflicts aside)
// ---------------------------------------------------------------------------

struct TargetDecision {
    final_folder: String,
    reuse_existing: bool,
    moved: Vec<(PathBuf, PathBuf)>,
}

/// Choose the live folder for the incoming package and move a damaged copy of
/// the same engine package (or a stale conflict under the suffixed name) to
/// the backup folder. An existing folder is reused only when its verified
/// content is the incoming content (manifest identity for engine packages,
/// payload digest for Control/App). Errors restore anything already moved.
fn resolve_target_folder(
    context: &InstallContext,
    plan: &InstallPlan,
    incoming: &VerifiedPayload,
) -> Result<TargetDecision, InstallErrorKind> {
    let live = context.live_dir(&plan.component);
    let base_name = plan.folder_name();
    validate_folder_name(&base_name)?;
    let base_path = live.join(&base_name);
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let same_payload = |folder: &Path| -> bool {
        match plan.kind {
            ComponentKind::Engine => verify_payload(folder, plan).is_ok(),
            ComponentKind::Control | ComponentKind::App => verify_payload(folder, plan)
                .map(|verified| {
                    verified
                        .payload_sha256
                        .eq_ignore_ascii_case(&incoming.payload_sha256)
                })
                .unwrap_or(false),
        }
    };
    if !exists_no_follow(&base_path) {
        return Ok(TargetDecision {
            final_folder: base_name,
            reuse_existing: false,
            moved,
        });
    }
    if same_payload(&base_path) {
        return Ok(TargetDecision {
            final_folder: base_name,
            reuse_existing: true,
            moved,
        });
    }
    let damaged_same_engine_package = plan.kind == ComponentKind::Engine
        && manifest_hash_if_regular(&base_path)
            .is_some_and(|sha| sha.eq_ignore_ascii_case(&plan.manifest_sha256));
    if damaged_same_engine_package {
        // A damaged copy of this very engine package: move it aside and use the plain name.
        let backup = match move_to_backup(context, &plan.component, &base_path) {
            Ok(backup) => backup,
            Err(kind) => {
                restore_moves(&moved);
                return Err(kind);
            }
        };
        moved.push((backup, base_path));
        return Ok(TargetDecision {
            final_folder: base_name,
            reuse_existing: false,
            moved,
        });
    }
    // A different package occupies the plain name: install beside it under the
    // content-suffixed name (Upstream's collision rule: manifest hash for engine
    // packages, payload digest for Control/App).
    let suffix = match plan.kind {
        ComponentKind::Engine => plan.manifest_sha256[..8].to_string(),
        ComponentKind::Control | ComponentKind::App => incoming.payload_sha256[..8].to_string(),
    };
    let suffixed = format!("{base_name}-{suffix}");
    validate_folder_name(&suffixed)?;
    let suffixed_path = live.join(&suffixed);
    if !exists_no_follow(&suffixed_path) {
        return Ok(TargetDecision {
            final_folder: suffixed,
            reuse_existing: false,
            moved,
        });
    }
    if same_payload(&suffixed_path) {
        return Ok(TargetDecision {
            final_folder: suffixed,
            reuse_existing: true,
            moved,
        });
    }
    let backup = match move_to_backup(context, &plan.component, &suffixed_path) {
        Ok(backup) => backup,
        Err(kind) => {
            restore_moves(&moved);
            return Err(kind);
        }
    };
    moved.push((backup, suffixed_path));
    Ok(TargetDecision {
        final_folder: suffixed,
        reuse_existing: false,
        moved,
    })
}

// ---------------------------------------------------------------------------
// archive safety: member names, plain tar, stored zip
// ---------------------------------------------------------------------------

fn normalize_member_name(raw: &str) -> Result<(String, PathBuf), InstallErrorKind> {
    if raw.is_empty() || raw == "." || raw == "./" {
        return Err(InstallErrorKind::UnsafeArchive(
            "the archive contains an empty member name".to_string(),
        ));
    }
    if raw.contains('\0') {
        return Err(InstallErrorKind::UnsafeArchive(format!(
            "the archive contains a NUL byte in the name: {raw:?}"
        )));
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(InstallErrorKind::UnsafeArchive(format!(
            "the archive contains an absolute path: {raw:?}"
        )));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(InstallErrorKind::UnsafeArchive(format!(
            "the archive contains a drive-letter path: {raw:?}"
        )));
    }
    if normalized.starts_with("//") {
        return Err(InstallErrorKind::UnsafeArchive(format!(
            "the archive contains a UNC path: {raw:?}"
        )));
    }
    let mut relative = PathBuf::new();
    for part in normalized.split('/') {
        match part {
            "" | "." => continue,
            ".." => {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the archive contains a '..' segment: {raw:?}"
                )))
            }
            other => {
                if other.contains(':') {
                    return Err(InstallErrorKind::UnsafeArchive(format!(
                        "the archive member name has a ':' in a segment: {raw:?}"
                    )));
                }
                relative.push(other);
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err(InstallErrorKind::UnsafeArchive(format!(
            "the archive contains an empty member name: {raw:?}"
        )));
    }
    Ok((relative.to_string_lossy().into_owned(), relative))
}

fn tar_string(field: &[u8]) -> Result<String, InstallErrorKind> {
    let end = field
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(field.len());
    std::str::from_utf8(&field[..end])
        .map(str::to_owned)
        .map_err(|_| {
            InstallErrorKind::UnsafeArchive("a tar member name is not valid UTF-8".to_string())
        })
}

fn tar_number(field: &[u8]) -> Option<u64> {
    if field.first().is_some_and(|byte| byte & 0x80 != 0) {
        return None;
    }
    let digits: Vec<u8> = field
        .iter()
        .copied()
        .skip_while(|&byte| byte == b' ' || byte == 0)
        .take_while(|&byte| byte != 0 && byte != b' ')
        .collect();
    if digits.is_empty() {
        return Some(0);
    }
    let mut value = 0_u64;
    for byte in digits {
        if !(b'0'..=b'7').contains(&byte) {
            return None;
        }
        value = value.checked_mul(8)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}

fn tar_checksum_ok(header: &[u8; 512]) -> bool {
    let Some(stored) = tar_number(&header[148..156]) else {
        return false;
    };
    let sum: u64 = header
        .iter()
        .enumerate()
        .map(|(index, &byte)| {
            if (148..156).contains(&index) {
                u64::from(b' ')
            } else {
                u64::from(byte)
            }
        })
        .sum();
    stored == sum
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchiveKind {
    File,
    Dir,
}

#[derive(Debug, Clone)]
struct TarMember {
    relative: PathBuf,
    kind: ArchiveKind,
    size: u64,
    mode: u32,
    data_offset: u64,
}

/// Read every tar header first and refuse the archive before anything is
/// written: unsafe names, duplicate members, links/devices, PAX/GNU extended
/// headers, truncated data, and an unpacked size over the plan's bound.
fn scan_tar(archive: &Path, max_bytes: u64) -> Result<Vec<TarMember>, InstallErrorKind> {
    let mut file =
        File::open(archive).map_err(|error| io_err(archive, "open the archive", error))?;
    let length = file
        .metadata()
        .map_err(|error| io_err(archive, "inspect the archive", error))?
        .len();
    let mut offset = 0_u64;
    let mut members: Vec<TarMember> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut total = 0_u64;
    loop {
        if offset == length {
            break;
        }
        if offset + 512 > length {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar archive ends without a complete header at byte {offset}"
            )));
        }
        let mut header = [0_u8; 512];
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| io_err(archive, "read the archive", error))?;
        file.read_exact(&mut header)
            .map_err(|error| io_err(archive, "read the archive", error))?;
        if header.iter().all(|&byte| byte == 0) {
            break;
        }
        if !tar_checksum_ok(&header) {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar header at byte {offset} has a bad checksum"
            )));
        }
        let size = tar_number(&header[124..136]).ok_or_else(|| {
            InstallErrorKind::UnsupportedArchive(format!(
                "the tar header at byte {offset} has a size field this build does not read"
            ))
        })?;
        let mode = tar_number(&header[100..108]).unwrap_or(0) as u32;
        let typeflag = header[156];
        let name_field = tar_string(&header[0..100])?;
        let prefix = if &header[257..262] == b"ustar" {
            tar_string(&header[345..500])?
        } else {
            String::new()
        };
        let raw_name = if prefix.is_empty() {
            name_field
        } else {
            format!("{prefix}/{name_field}")
        };
        let kind = match typeflag {
            b'0' | 0 => ArchiveKind::File,
            b'5' => ArchiveKind::Dir,
            b'1' => {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the archive contains a hardlink member ({raw_name:?}); links are not accepted because a link can point outside the destination"
                )))
            }
            b'2' => {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the archive contains a symlink member ({raw_name:?}); links are not accepted because a link can point outside the destination"
                )))
            }
            b'3' | b'4' | b'6' => {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the archive contains a device or fifo member ({raw_name:?})"
                )))
            }
            b'L' | b'K' | b'x' | b'g' => {
                return Err(InstallErrorKind::UnsupportedArchive(format!(
                    "the archive uses extended tar headers (type {:?}), which this build does not read; unpack it externally and use a staged directory",
                    char::from(typeflag)
                )))
            }
            other => {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the archive contains an unsupported member type ({other:?}, {raw_name:?})"
                )))
            }
        };
        let (relative_key, relative) = normalize_member_name(&raw_name)?;
        if !seen.insert(relative_key.clone()) {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the archive lists {relative_key:?} twice"
            )));
        }
        if kind == ArchiveKind::Dir && size != 0 {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar directory member {raw_name:?} carries data"
            )));
        }
        if kind == ArchiveKind::File {
            total = total.checked_add(size).ok_or_else(|| {
                InstallErrorKind::Verification("the archive size overflows".to_string())
            })?;
            if total > max_bytes {
                return Err(InstallErrorKind::Verification(format!(
                    "the archive holds {total} bytes, the signed feed says the package is {max_bytes}; not unpacked"
                )));
            }
        }
        let data_offset = offset + 512;
        let padded = size
            .checked_add(511)
            .map(|value| value / 512 * 512)
            .ok_or_else(|| {
                InstallErrorKind::Verification("the archive size overflows".to_string())
            })?;
        let next = data_offset.checked_add(padded).ok_or_else(|| {
            InstallErrorKind::Verification("the archive size overflows".to_string())
        })?;
        if next > length {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar member {raw_name:?} is truncated"
            )));
        }
        if members.len() >= MAX_TAR_MEMBERS {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar archive lists more than {MAX_TAR_MEMBERS} members"
            )));
        }
        members.push(TarMember {
            relative,
            kind,
            size,
            mode,
            data_offset,
        });
        offset = next;
    }
    Ok(members)
}

fn extract_tar(
    archive: &Path,
    destination: &Path,
    max_bytes: u64,
) -> Result<usize, InstallErrorKind> {
    let members = scan_tar(archive, max_bytes)?;
    fs::create_dir_all(destination)
        .map_err(|error| io_err(destination, "create the staging folder", error))?;
    let mut file =
        File::open(archive).map_err(|error| io_err(archive, "open the archive", error))?;
    for member in &members {
        let target = destination.join(&member.relative);
        if member.kind == ArchiveKind::Dir {
            fs::create_dir_all(&target)
                .map_err(|error| io_err(&target, "create a package folder", error))?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| io_err(parent, "create a package folder", error))?;
        }
        file.seek(SeekFrom::Start(member.data_offset))
            .map_err(|error| io_err(archive, "read the archive", error))?;
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|error| io_err(&target, "create a package file", error))?;
        let copied = {
            let mut limited = (&mut file).take(member.size);
            io::copy(&mut limited, &mut output)
                .map_err(|error| io_err(&target, "write a package file", error))?
        };
        drop(output);
        if copied != member.size {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the tar member data for {} ended early",
                target.display()
            )));
        }
        set_unpacked_permissions(&target, member.mode)?;
    }
    Ok(members.len())
}

fn set_unpacked_permissions(path: &Path, mode: u32) -> Result<(), InstallErrorKind> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if mode & 0o777 != 0 {
            let mode = (mode & 0o777) | if mode & 0o100 != 0 { 0o100 } else { 0 };
            fs::set_permissions(path, fs::Permissions::from_mode(mode))
                .map_err(|error| io_err(path, "set package permissions", error))?;
        }
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
    Ok(())
}

fn le16(buffer: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([buffer[at], buffer[at + 1]])
}

fn le32(buffer: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buffer[at], buffer[at + 1], buffer[at + 2], buffer[at + 3]])
}

#[derive(Debug, Clone)]
struct ZipMember {
    relative: PathBuf,
    name: String,
    is_dir: bool,
    method: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    mode: Option<u32>,
    data_offset: u64,
    crc32: u32,
}

fn crc32_update(crc: u32, bytes: &[u8]) -> u32 {
    let mut crc = crc;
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
    crc
}

/// Read the zip central directory and refuse the archive before anything is
/// written: unsafe names, duplicates, encryption, compression methods other
/// than stored (0) or deflated (8), ZIP64, multi-disk archives, links and
/// other member types, entries outside the file, and an unpacked size over
/// the plan's bound.
fn scan_zip(archive: &Path, max_bytes: u64) -> Result<Vec<ZipMember>, InstallErrorKind> {
    let mut file =
        File::open(archive).map_err(|error| io_err(archive, "open the archive", error))?;
    let length = file
        .metadata()
        .map_err(|error| io_err(archive, "inspect the archive", error))?
        .len();
    if length < 22 {
        return Err(InstallErrorKind::UnsafeArchive(
            "not a zip archive (too short)".to_string(),
        ));
    }
    let tail_len = length.min(65_557) as usize;
    let tail_start = length - tail_len as u64;
    let mut tail = vec![0_u8; tail_len];
    file.seek(SeekFrom::Start(tail_start))
        .map_err(|error| io_err(archive, "read the archive", error))?;
    file.read_exact(&mut tail)
        .map_err(|error| io_err(archive, "read the archive", error))?;
    let mut eocd = None;
    if tail.len() >= 22 {
        for index in (0..=tail.len() - 22).rev() {
            if &tail[index..index + 4] == b"PK\x05\x06" {
                let comment = usize::from(le16(&tail, index + 20));
                if index + 22 + comment == tail.len() {
                    eocd = Some(index);
                    break;
                }
            }
        }
    }
    let eocd = eocd.ok_or_else(|| {
        InstallErrorKind::UnsafeArchive(
            "not a zip archive (no end-of-central-directory record)".to_string(),
        )
    })?;
    let e = &tail[eocd..];
    let disk = le16(e, 4);
    let cd_disk = le16(e, 6);
    let entries_disk = le16(e, 8);
    let entries_total = le16(e, 10);
    let cd_size = u64::from(le32(e, 12));
    let cd_offset = u64::from(le32(e, 16));
    if disk != 0 || cd_disk != 0 || entries_disk != entries_total {
        return Err(InstallErrorKind::UnsupportedArchive(
            "multi-disk zip archives are not supported".to_string(),
        ));
    }
    if entries_total == u16::MAX
        || cd_size == u64::from(u32::MAX)
        || cd_offset == u64::from(u32::MAX)
    {
        return Err(InstallErrorKind::UnsupportedArchive(
            "ZIP64 archives are not supported; unpack them externally and use a staged directory"
                .to_string(),
        ));
    }
    if cd_size > 64 * 1024 * 1024 {
        return Err(InstallErrorKind::UnsafeArchive(
            "the zip central directory is too large".to_string(),
        ));
    }
    if cd_offset + cd_size > length {
        return Err(InstallErrorKind::UnsafeArchive(
            "the zip central directory lies outside the file".to_string(),
        ));
    }
    file.seek(SeekFrom::Start(cd_offset))
        .map_err(|error| io_err(archive, "read the archive", error))?;
    let mut cd = vec![0_u8; cd_size as usize];
    file.read_exact(&mut cd)
        .map_err(|error| io_err(archive, "read the archive", error))?;
    let mut position = 0_usize;
    let mut members = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut total = 0_u64;
    for _ in 0..entries_total {
        if position + 46 > cd.len() || &cd[position..position + 4] != b"PK\x01\x02" {
            return Err(InstallErrorKind::UnsafeArchive(
                "a zip central directory entry is malformed".to_string(),
            ));
        }
        let flags = le16(&cd, position + 8);
        let method = le16(&cd, position + 10);
        let crc = le32(&cd, position + 16);
        let compressed_size = u64::from(le32(&cd, position + 20));
        let uncompressed_size = u64::from(le32(&cd, position + 24));
        let name_len = usize::from(le16(&cd, position + 28));
        let extra_len = usize::from(le16(&cd, position + 30));
        let comment_len = usize::from(le16(&cd, position + 32));
        let external = le32(&cd, position + 38);
        let local_offset = u64::from(le32(&cd, position + 42));
        let name_start = position + 46;
        let name_end = name_start + name_len;
        let extra_end = name_end + extra_len;
        let entry_end = extra_end + comment_len;
        if entry_end > cd.len() {
            return Err(InstallErrorKind::UnsafeArchive(
                "a zip central directory entry is truncated".to_string(),
            ));
        }
        let name = std::str::from_utf8(&cd[name_start..name_end])
            .map_err(|_| {
                InstallErrorKind::UnsafeArchive("a zip member name is not valid UTF-8".to_string())
            })?
            .to_string();
        let extra = &cd[name_end..extra_end];
        // ZIP64 extra field (header id 0x0001) means sizes/offsets we do not read.
        let mut extra_position = 0_usize;
        while extra_position + 4 <= extra.len() {
            let field_id = le16(extra, extra_position);
            let field_len = usize::from(le16(extra, extra_position + 2));
            if field_id == 0x0001 {
                return Err(InstallErrorKind::UnsupportedArchive(format!(
                    "the zip member {name:?} uses ZIP64 fields, which this build does not read; unpack it externally and use a staged directory"
                )));
            }
            extra_position += 4 + field_len;
        }
        if flags & 0x41 != 0 {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the zip member {name:?} is encrypted"
            )));
        }
        if flags & 0x20 != 0 {
            return Err(InstallErrorKind::UnsupportedArchive(format!(
                "the zip member {name:?} is patched data, which this build does not read"
            )));
        }
        if method != 0 && method != 8 {
            return Err(InstallErrorKind::UnsupportedArchive(format!(
                "the zip member {name:?} is compressed with method {method} (only stored and deflated members are unpacked here); unpack it externally and use a staged directory"
            )));
        }
        if method == 0 && compressed_size != uncompressed_size {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the stored zip member {name:?} has different stored and uncompressed sizes"
            )));
        }
        let unix_type = (external >> 16) & 0o170000;
        if unix_type == 0o120000 {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the archive contains a symlink member ({name:?}); links are not accepted because a link can point outside the destination"
            )));
        }
        if unix_type != 0 && unix_type != 0o100000 && unix_type != 0o040000 {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the archive contains an unsupported member type ({name:?})"
            )));
        }
        let is_dir = name.ends_with('/') || unix_type == 0o040000;
        if is_dir && (compressed_size != 0 || uncompressed_size != 0) {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the zip directory member {name:?} carries data"
            )));
        }
        if local_offset + 30 > length {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the zip member {name:?} has a local header outside the file"
            )));
        }
        file.seek(SeekFrom::Start(local_offset))
            .map_err(|error| io_err(archive, "read the archive", error))?;
        let mut local = [0_u8; 30];
        file.read_exact(&mut local)
            .map_err(|error| io_err(archive, "read the archive", error))?;
        if &local[0..4] != b"PK\x03\x04" {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the zip member {name:?} has no local header"
            )));
        }
        let local_name = u64::from(le16(&local, 26));
        let local_extra = u64::from(le16(&local, 28));
        let data_offset = local_offset
            .checked_add(30)
            .and_then(|value| value.checked_add(local_name))
            .and_then(|value| value.checked_add(local_extra))
            .ok_or_else(|| {
                InstallErrorKind::UnsafeArchive("a zip member offset overflows".to_string())
            })?;
        if data_offset + compressed_size > length {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the zip member {name:?} lies outside the file"
            )));
        }
        let (relative_key, relative) = normalize_member_name(&name)?;
        if !seen.insert(relative_key.clone()) {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the archive lists {relative_key:?} twice"
            )));
        }
        if !is_dir {
            total = total.checked_add(uncompressed_size).ok_or_else(|| {
                InstallErrorKind::Verification("the archive size overflows".to_string())
            })?;
            if total > max_bytes {
                return Err(InstallErrorKind::Verification(format!(
                    "the archive holds {total} bytes, the signed feed says the package is {max_bytes}; not unpacked"
                )));
            }
        }
        let unix_mode = external >> 16;
        members.push(ZipMember {
            relative,
            name,
            is_dir,
            method,
            compressed_size,
            uncompressed_size,
            mode: (unix_mode != 0).then_some(unix_mode & 0o777),
            data_offset,
            crc32: crc,
        });
        position = entry_end;
    }
    Ok(members)
}

fn extract_zip(
    archive: &Path,
    destination: &Path,
    max_bytes: u64,
) -> Result<usize, InstallErrorKind> {
    let members = scan_zip(archive, max_bytes)?;
    fs::create_dir_all(destination)
        .map_err(|error| io_err(destination, "create the staging folder", error))?;
    let mut source =
        File::open(archive).map_err(|error| io_err(archive, "open the archive", error))?;
    for member in &members {
        let target = destination.join(&member.relative);
        if member.is_dir {
            fs::create_dir_all(&target)
                .map_err(|error| io_err(&target, "create a package folder", error))?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| io_err(parent, "create a package folder", error))?;
        }
        source
            .seek(SeekFrom::Start(member.data_offset))
            .map_err(|error| io_err(archive, "read the archive", error))?;
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|error| io_err(&target, "create a package file", error))?;
        if member.method == 0 {
            let mut limited = (&mut source).take(member.compressed_size);
            let mut buffer = [0_u8; 64 * 1024];
            let mut written = 0_u64;
            let mut crc = 0xFFFF_FFFF_u32;
            loop {
                let read = limited
                    .read(&mut buffer)
                    .map_err(|error| io_err(archive, "read the archive", error))?;
                if read == 0 {
                    break;
                }
                crc = crc32_update(crc, &buffer[..read]);
                output
                    .write_all(&buffer[..read])
                    .map_err(|error| io_err(&target, "write a package file", error))?;
                written += read as u64;
            }
            if written != member.uncompressed_size {
                return Err(InstallErrorKind::UnsafeArchive(format!(
                    "the zip member {:?} ended early",
                    member.name
                )));
            }
            if crc ^ 0xFFFF_FFFF != member.crc32 {
                return Err(InstallErrorKind::Verification(format!(
                    "the zip member {:?} fails its CRC-32 check",
                    member.name
                )));
            }
        } else {
            // Method 8: raw DEFLATE inside [data_offset, data_offset + compressed_size).
            let (written, crc) = {
                let mut limited = (&mut source).take(member.compressed_size);
                let mut reader = BufReader::new(&mut limited);
                let mut bits = BitReader::new(&mut reader);
                let mut crc_writer = CrcCountingWriter::new(&mut output);
                let written = inflate_stream(
                    &mut bits,
                    &mut crc_writer,
                    member.uncompressed_size,
                    &target,
                )?;
                (written, crc_writer.crc())
            };
            if written != member.uncompressed_size {
                return Err(InstallErrorKind::Verification(format!(
                    "the zip member {:?} decompressed to {written} bytes; its directory says {}",
                    member.name, member.uncompressed_size
                )));
            }
            if crc != member.crc32 {
                return Err(InstallErrorKind::Verification(format!(
                    "the zip member {:?} fails its CRC-32 check",
                    member.name
                )));
            }
        }
        drop(output);
        if let Some(mode) = member.mode {
            set_unpacked_permissions(&target, mode)?;
        }
    }
    Ok(members.len())
}

// ---------------------------------------------------------------------------
// DEFLATE (RFC 1951) and gzip (RFC 1952) for tar.gz and deflated zip members
// ---------------------------------------------------------------------------

const WINDOW_SIZE: usize = 32_768;
/// Bytes a decompressed tar stream may add over the plan's installed-size
/// bound before tar headers and padding are counted; tar headers are 512 bytes
/// per member, so 64 MiB covers 100_000 members.
const TAR_STREAM_HEADROOM_BYTES: u64 = 64 * 1024 * 1024;
const INFLATE_FLUSH_BYTES: usize = 64 * 1024;
const MAX_TAR_MEMBERS: usize = 100_000;

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn deflate_error(message: impl fmt::Display) -> InstallErrorKind {
    InstallErrorKind::UnsafeArchive(format!("the compressed data is invalid ({message})"))
}

/// Least-significant-bit-first bit reader over a byte stream. It reads only
/// the bytes a block needs, so after `align_to_byte` the underlying reader
/// sits at the first byte after the DEFLATE stream (the gzip trailer, for
/// example).
struct BitReader<R: Read> {
    reader: R,
    byte: u8,
    bits_left: u8,
}

impl<R: Read> BitReader<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            byte: 0,
            bits_left: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32, InstallErrorKind> {
        if self.bits_left == 0 {
            let mut byte = [0_u8; 1];
            self.reader
                .read_exact(&mut byte)
                .map_err(|error| deflate_error(format!("the stream ended early: {error}")))?;
            self.byte = byte[0];
            self.bits_left = 8;
        }
        let bit = u32::from(self.byte & 1);
        self.byte >>= 1;
        self.bits_left -= 1;
        Ok(bit)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, InstallErrorKind> {
        let mut value = 0_u32;
        for index in 0..count {
            value |= self.read_bit()? << index;
        }
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        self.bits_left = 0;
    }

    fn read_aligned_exact(&mut self, buffer: &mut [u8]) -> Result<(), InstallErrorKind> {
        self.bits_left = 0;
        self.reader
            .read_exact(buffer)
            .map_err(|error| deflate_error(format!("the stream ended early: {error}")))
    }
}

/// Canonical Huffman table built from code lengths (the `puff.c` layout:
/// counts per length plus symbols in canonical order).
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn from_lengths(lengths: &[u8], what: &str) -> Result<Self, InstallErrorKind> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            if usize::from(length) > 15 {
                return Err(deflate_error(format!(
                    "a {what} code length ({length}) is larger than 15 bits"
                )));
            }
            counts[usize::from(length)] += 1;
        }
        let mut left: i32 = 1;
        for &count in &counts[1..=15] {
            left <<= 1;
            left -= i32::from(count);
            if left < 0 {
                return Err(deflate_error(format!(
                    "the {what} code lengths are over-subscribed"
                )));
            }
        }
        // An incomplete set is allowed by DEFLATE (a single distance code can
        // be one bit long); decoding an unused bit pattern fails in `decode`.
        let mut offsets = [0_u16; 16];
        for length in 1..15 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0_u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                let length = usize::from(length);
                let slot = usize::from(offsets[length]);
                symbols[slot] = symbol as u16;
                offsets[length] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode<R: Read>(&self, bits: &mut BitReader<R>) -> Result<u16, InstallErrorKind> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for length in 1..=15 {
            code |= bits.read_bit()? as i32;
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let slot = index + (code - first);
                if slot < 0 || slot as usize >= self.symbols.len() {
                    return Err(deflate_error("a Huffman code has no symbol"));
                }
                return Ok(self.symbols[slot as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(deflate_error(
            "a Huffman code is longer than the maximum 15 bits",
        ))
    }
}

/// Output sink of one inflate call: a 32 KiB history window for back
/// references, a byte counter enforced against the limit, and a small write
/// buffer so the writer sees chunked output.
struct InflateSink<'a, W: Write> {
    writer: &'a mut W,
    label: PathBuf,
    window: Vec<u8>,
    position: usize,
    pending: Vec<u8>,
    total: u64,
    limit: u64,
}

impl<'a, W: Write> InflateSink<'a, W> {
    fn new(writer: &'a mut W, limit: u64, label: &Path) -> Self {
        Self {
            writer,
            label: label.to_path_buf(),
            window: vec![0_u8; WINDOW_SIZE],
            position: 0,
            pending: Vec::with_capacity(INFLATE_FLUSH_BYTES),
            total: 0,
            limit,
        }
    }

    fn flush(&mut self) -> Result<(), InstallErrorKind> {
        if !self.pending.is_empty() {
            self.writer
                .write_all(&self.pending)
                .map_err(|error| io_err(&self.label, "write decompressed bytes", error))?;
            self.pending.clear();
        }
        Ok(())
    }

    fn emit(&mut self, byte: u8) -> Result<(), InstallErrorKind> {
        if self.total >= self.limit {
            return Err(InstallErrorKind::Verification(format!(
                "the decompressed archive is larger than the {}-byte limit; not unpacked",
                self.limit
            )));
        }
        self.pending.push(byte);
        self.window[self.position] = byte;
        self.position = (self.position + 1) % WINDOW_SIZE;
        self.total += 1;
        if self.pending.len() >= INFLATE_FLUSH_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    fn copy(&mut self, distance: usize, length: usize) -> Result<(), InstallErrorKind> {
        if distance == 0
            || distance > WINDOW_SIZE
            || distance as u64 > self.total.min(WINDOW_SIZE as u64)
        {
            return Err(deflate_error(format!(
                "distance {distance} reaches before the start of the output ({} bytes so far)",
                self.total
            )));
        }
        for _ in 0..length {
            let index = (self.position + WINDOW_SIZE - distance) % WINDOW_SIZE;
            let byte = self.window[index];
            self.emit(byte)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<u64, InstallErrorKind> {
        self.flush()?;
        Ok(self.total)
    }
}

/// Count bytes and CRC-32 of decompressed output on its way to a writer.
struct CrcCountingWriter<W: Write> {
    writer: W,
    crc: u32,
}

impl<W: Write> CrcCountingWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            crc: 0xFFFF_FFFF,
        }
    }

    fn crc(&self) -> u32 {
        self.crc ^ 0xFFFF_FFFF
    }
}

impl<W: Write> Write for CrcCountingWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let written = self.writer.write(buffer)?;
        self.crc = crc32_update(self.crc, &buffer[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Inflate one raw DEFLATE stream (stored, fixed-Huffman and dynamic-Huffman
/// blocks) into `writer`, stopping at a final block. Returns the number of
/// decompressed bytes; output beyond `limit` is refused. The reader is left
/// aligned to the next byte after the stream.
fn inflate_stream<R: Read, W: Write>(
    bits: &mut BitReader<R>,
    writer: &mut W,
    limit: u64,
    label: &Path,
) -> Result<u64, InstallErrorKind> {
    let mut sink = InflateSink::new(writer, limit, label);
    loop {
        let final_block = bits.read_bit()? == 1;
        let block_type = bits.read_bits(2)?;
        match block_type {
            0 => {
                bits.align_to_byte();
                let mut header = [0_u8; 4];
                bits.read_aligned_exact(&mut header)?;
                let length = u16::from_le_bytes([header[0], header[1]]);
                let complement = u16::from_le_bytes([header[2], header[3]]);
                if length != !complement {
                    return Err(deflate_error(
                        "a stored block's length and complement disagree",
                    ));
                }
                let mut remaining = usize::from(length);
                let mut buffer = [0_u8; 4096];
                while remaining > 0 {
                    let take = remaining.min(buffer.len());
                    bits.read_aligned_exact(&mut buffer[..take])?;
                    for &byte in &buffer[..take] {
                        sink.emit(byte)?;
                    }
                    remaining -= take;
                }
            }
            1 => {
                let mut litlen_lengths = [0_u8; 288];
                for (symbol, slot) in litlen_lengths.iter_mut().enumerate() {
                    *slot = match symbol {
                        0..=143 => 8,
                        144..=255 => 9,
                        256..=279 => 7,
                        _ => 8,
                    };
                }
                let litlen_tree = Huffman::from_lengths(&litlen_lengths, "fixed literal/length")?;
                let distance_tree = Huffman::from_lengths(&[5_u8; 32], "fixed distance")?;
                inflate_block(bits, &mut sink, &litlen_tree, &distance_tree)?;
            }
            2 => {
                let litlen_count = bits.read_bits(5)? as usize + 257;
                let distance_count = bits.read_bits(5)? as usize + 1;
                let code_length_count = bits.read_bits(4)? as usize + 4;
                let mut code_lengths = [0_u8; 19];
                for &slot in CODE_LENGTH_ORDER.iter().take(code_length_count) {
                    code_lengths[slot] = bits.read_bits(3)? as u8;
                }
                let code_tree = Huffman::from_lengths(&code_lengths, "code-length")?;
                let mut lengths = vec![0_u8; litlen_count + distance_count];
                let mut index = 0_usize;
                while index < lengths.len() {
                    let symbol = code_tree.decode(bits)?;
                    match symbol {
                        0..=15 => {
                            lengths[index] = symbol as u8;
                            index += 1;
                        }
                        16 => {
                            if index == 0 {
                                return Err(deflate_error(
                                    "a repeat code has no previous code length",
                                ));
                            }
                            let previous = lengths[index - 1];
                            let repeat = bits.read_bits(2)? as usize + 3;
                            if index + repeat > lengths.len() {
                                return Err(deflate_error(
                                    "a code-length repeat overruns the table",
                                ));
                            }
                            for slot in &mut lengths[index..index + repeat] {
                                *slot = previous;
                            }
                            index += repeat;
                        }
                        17 => {
                            let repeat = bits.read_bits(3)? as usize + 3;
                            if index + repeat > lengths.len() {
                                return Err(deflate_error(
                                    "a zero repeat overruns the code-length table",
                                ));
                            }
                            index += repeat;
                        }
                        18 => {
                            let repeat = bits.read_bits(7)? as usize + 11;
                            if index + repeat > lengths.len() {
                                return Err(deflate_error(
                                    "a long zero repeat overruns the code-length table",
                                ));
                            }
                            index += repeat;
                        }
                        other => {
                            return Err(deflate_error(format!(
                                "code-length symbol {other} is not valid"
                            )))
                        }
                    }
                }
                if lengths[256] == 0 {
                    return Err(deflate_error(
                        "the literal/length tree has no end-of-block code",
                    ));
                }
                let litlen_tree =
                    Huffman::from_lengths(&lengths[..litlen_count], "literal/length")?;
                let distance_tree = Huffman::from_lengths(&lengths[litlen_count..], "distance")?;
                inflate_block(bits, &mut sink, &litlen_tree, &distance_tree)?;
            }
            other => return Err(deflate_error(format!("block type {other} is reserved"))),
        }
        if final_block {
            break;
        }
    }
    sink.finish()
}

fn inflate_block<R: Read, W: Write>(
    bits: &mut BitReader<R>,
    sink: &mut InflateSink<'_, W>,
    litlen_tree: &Huffman,
    distance_tree: &Huffman,
) -> Result<(), InstallErrorKind> {
    loop {
        let symbol = litlen_tree.decode(bits)?;
        match symbol {
            0..=255 => sink.emit(symbol as u8)?,
            256 => return Ok(()),
            257..=285 => {
                let index = usize::from(symbol - 257);
                let length =
                    usize::from(LENGTH_BASE[index]) + bits.read_bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = usize::from(distance_tree.decode(bits)?);
                if distance_symbol >= 30 {
                    return Err(deflate_error("distance symbol 30 or 31 is not allowed"));
                }
                let distance = usize::from(DISTANCE_BASE[distance_symbol])
                    + bits.read_bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                sink.copy(distance, length)?;
            }
            other => {
                return Err(deflate_error(format!(
                    "literal/length symbol {other} is not valid"
                )))
            }
        }
    }
}

/// Decompress every gzip member of `source` into `destination` (a tar stream
/// for `tar.gz`), checking each member's header CRC-16 when present, the
/// trailer CRC-32 and ISIZE, and the total output limit. Concatenated gzip
/// members are accepted, like gzip(1); trailing non-gzip bytes are refused.
fn gunzip_file(
    source: &Path,
    destination: &Path,
    max_stream_bytes: u64,
) -> Result<u64, InstallErrorKind> {
    let file =
        File::open(source).map_err(|error| io_err(source, "open the gzip archive", error))?;
    let mut reader = BufReader::new(file);
    let target = File::create(destination)
        .map_err(|error| io_err(destination, "create the decompressed archive", error))?;
    let mut output = BufWriter::new(target);
    let mut stream_total = 0_u64;
    let mut members = 0_usize;
    loop {
        let mut first = [0_u8; 1];
        let mut read = 0_usize;
        while read == 0 {
            read = reader
                .read(&mut first)
                .map_err(|error| io_err(source, "read the gzip archive", error))?;
            if read == 0 {
                break;
            }
        }
        if read == 0 {
            break;
        }
        members += 1;
        if members > 64 {
            return Err(deflate_error("more than 64 gzip members"));
        }
        if first[0] != 0x1f {
            return Err(InstallErrorKind::UnsafeArchive(
                "not a gzip stream (bad magic); not unpacked".to_string(),
            ));
        }
        let mut rest = [0_u8; 9];
        reader
            .read_exact(&mut rest)
            .map_err(|error| io_err(source, "read the gzip header", error))?;
        if rest[0] != 0x8b {
            return Err(InstallErrorKind::UnsafeArchive(
                "not a gzip stream (bad magic); not unpacked".to_string(),
            ));
        }
        if rest[1] != 8 {
            return Err(InstallErrorKind::UnsupportedArchive(format!(
                "gzip compression method {} is not deflate",
                rest[1]
            )));
        }
        let flags = rest[2];
        if flags & 0xE0 != 0 {
            return Err(deflate_error("the gzip header uses reserved flag bits"));
        }
        let mut header = Vec::with_capacity(64);
        header.push(first[0]);
        header.extend_from_slice(&rest);
        if flags & 0x04 != 0 {
            // FEXTRA
            let mut extra_length = [0_u8; 2];
            reader
                .read_exact(&mut extra_length)
                .map_err(|error| io_err(source, "read the gzip header", error))?;
            header.extend_from_slice(&extra_length);
            let mut extra = vec![0_u8; usize::from(u16::from_le_bytes(extra_length))];
            reader
                .read_exact(&mut extra)
                .map_err(|error| io_err(source, "read the gzip header", error))?;
            header.extend_from_slice(&extra);
        }
        for flag in [0x08_u8, 0x10_u8] {
            // FNAME, FCOMMENT: zero-terminated strings
            if flags & flag != 0 {
                let mut size = 0_usize;
                loop {
                    let mut byte = [0_u8; 1];
                    reader
                        .read_exact(&mut byte)
                        .map_err(|error| io_err(source, "read the gzip header", error))?;
                    header.push(byte[0]);
                    if byte[0] == 0 {
                        break;
                    }
                    size += 1;
                    if size > 1024 * 1024 {
                        return Err(deflate_error("a gzip header string is longer than 1 MiB"));
                    }
                }
            }
        }
        if flags & 0x02 != 0 {
            // FHCRC: the low 16 bits of the CRC-32 of all header bytes before it
            let mut stored = [0_u8; 2];
            reader
                .read_exact(&mut stored)
                .map_err(|error| io_err(source, "read the gzip header CRC", error))?;
            let actual = crc32_update(0xFFFF_FFFF, &header) ^ 0xFFFF_FFFF;
            if (actual & 0xFFFF) != u32::from(u16::from_le_bytes(stored)) {
                return Err(InstallErrorKind::Verification(
                    "the gzip header CRC does not match its header; not unpacked".to_string(),
                ));
            }
        }
        let member_limit = max_stream_bytes.saturating_sub(stream_total);
        if member_limit == 0 {
            return Err(InstallErrorKind::Verification(format!(
                "the decompressed archive is larger than the {max_stream_bytes}-byte limit; not unpacked"
            )));
        }
        let produced = {
            let mut bits = BitReader::new(&mut reader);
            let mut crc_writer = CrcCountingWriter::new(&mut output);
            let produced = inflate_stream(&mut bits, &mut crc_writer, member_limit, destination)?;
            bits.align_to_byte();
            let mut trailer = [0_u8; 8];
            bits.read_aligned_exact(&mut trailer)?;
            let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
            let expected_size =
                u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
            if crc_writer.crc() != expected_crc {
                return Err(InstallErrorKind::Verification(
                    "the gzip member fails its CRC-32 check; not unpacked".to_string(),
                ));
            }
            if (produced as u32) != expected_size {
                return Err(InstallErrorKind::Verification(
                    "the gzip member size does not match its trailer; not unpacked".to_string(),
                ));
            }
            produced
        };
        stream_total += produced;
    }
    output
        .flush()
        .map_err(|error| io_err(destination, "write the decompressed archive", error))?;
    if members == 0 {
        return Err(InstallErrorKind::UnsafeArchive(
            "the gzip archive holds no member".to_string(),
        ));
    }
    Ok(stream_total)
}

/// Unpack a gzip-compressed tar into a fresh folder: gunzip to a spool file in
/// the staging folder, then run the same preflighted tar extraction as a plain
/// `.tar`. The spool file is removed afterwards.
fn extract_tar_gz(
    archive: &Path,
    destination: &Path,
    max_bytes: u64,
) -> Result<usize, InstallErrorKind> {
    let parent = destination.parent().ok_or_else(|| InstallErrorKind::Io {
        path: destination.to_path_buf(),
        action: "create the decompressed archive",
        message: "the destination has no parent folder".to_string(),
    })?;
    let spool = parent.join(format!("archive-{}.tar", unique_nonce()));
    let max_stream = max_bytes.saturating_add(TAR_STREAM_HEADROOM_BYTES);
    let result = (|| {
        gunzip_file(archive, &spool, max_stream)?;
        extract_tar(&spool, destination, max_bytes)
    })();
    let _ = fs::remove_file(&spool);
    result
}

/// Dry-run preflight of a local `tar.gz`: decompress to a temporary file
/// outside the components folder and run the tar preflight, writing nothing
/// into the install tree.
fn preflight_tar_gz(archive: &Path, max_bytes: u64) -> Result<(), InstallErrorKind> {
    let temp = tempfile::NamedTempFile::new().map_err(|error| InstallErrorKind::Io {
        path: PathBuf::from("<system temporary folder>"),
        action: "create a temporary file for the archive preflight",
        message: error.to_string(),
    })?;
    gunzip_file(
        archive,
        temp.path(),
        max_bytes.saturating_add(TAR_STREAM_HEADROOM_BYTES),
    )?;
    scan_tar(temp.path(), max_bytes).map(|_| ())
}

// ---------------------------------------------------------------------------
// tar.xz through the system liblzma (dlopen, no Cargo dependency)
// ---------------------------------------------------------------------------

/// Bounded single-shot use of the system `liblzma` through `dlopen`, like the
/// libzstd wrapper in `model_scan`. Only `lzma_stream_buffer_decode` is used:
/// the whole `.xz` archive is read into memory and decoded into a buffer of
/// `installed_bytes + TAR_STREAM_HEADROOM_BYTES`, the same bound the gzip
/// stream uses. When the library is unavailable the plan reports
/// `UnsupportedArchive` before any download or folder is created.
#[cfg(unix)]
mod xz_runtime {
    use super::{InstallErrorKind, TAR_STREAM_HEADROOM_BYTES};
    use std::alloc::{alloc_zeroed, Layout};
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::path::Path;
    use std::sync::OnceLock;

    const RTLD_NOW: c_int = 2;
    const LZMA_OK: u32 = 0;
    const LZMA_CONCATENATED: u32 = 0x08;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type StreamBufferDecode = unsafe extern "C" fn(
        memlimit: *mut u64,
        flags: u32,
        allocator: *const c_void,
        input: *const u8,
        in_pos: *mut usize,
        in_size: usize,
        output: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> u32;

    fn load() -> Option<StreamBufferDecode> {
        static API: OnceLock<Option<StreamBufferDecode>> = OnceLock::new();
        *API.get_or_init(|| {
            let candidates = [
                "liblzma.5.dylib",
                "/opt/homebrew/lib/liblzma.5.dylib",
                "/usr/local/lib/liblzma.5.dylib",
                "liblzma.dylib",
                "/usr/lib/liblzma.dylib",
                "liblzma.so.5",
                "liblzma.so",
            ];
            for name in candidates {
                let Ok(c_name) = CString::new(name) else {
                    continue;
                };
                let handle = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    continue;
                }
                let Ok(symbol_name) = CString::new("lzma_stream_buffer_decode") else {
                    continue;
                };
                let pointer = unsafe { dlsym(handle, symbol_name.as_ptr()) };
                if pointer.is_null() {
                    continue;
                }
                // The handle is kept open for the life of the process so the
                // copied function pointer stays valid.
                return Some(unsafe {
                    std::mem::transmute::<*mut c_void, StreamBufferDecode>(pointer)
                });
            }
            None
        })
    }

    /// Whether a usable `liblzma` was loaded.
    pub fn available() -> bool {
        load().is_some()
    }

    /// Decompress a complete `.xz` stream (concatenated streams included)
    /// into memory, bounded by `installed_bytes + TAR_STREAM_HEADROOM_BYTES`.
    pub fn decompress(archive: &Path, installed_bytes: u64) -> Result<Vec<u8>, InstallErrorKind> {
        let Some(decode) = load() else {
            return Err(InstallErrorKind::UnsupportedArchive(
                "the `tar.xz` archive needs the system liblzma (lzma_stream_buffer_decode) and it could not be loaded; unpack it with an external tool and use a staged directory".to_string(),
            ));
        };
        let input = std::fs::read(archive).map_err(|error| InstallErrorKind::Io {
            path: archive.to_path_buf(),
            action: "read the xz archive",
            message: error.to_string(),
        })?;
        let limit = installed_bytes.saturating_add(TAR_STREAM_HEADROOM_BYTES);
        let out_size = usize::try_from(limit).map_err(|_| {
            InstallErrorKind::Verification(format!(
                "the xz output bound ({limit} bytes) does not fit this host's address space; not unpacked"
            ))
        })?;
        // `alloc_zeroed` gives lazy zero pages and returns null instead of
        // aborting when the bound is too large for memory/address space.
        let layout = Layout::array::<u8>(out_size).map_err(|_| {
            InstallErrorKind::Verification(format!(
                "the xz output bound ({limit} bytes) does not fit this host's address space; not unpacked"
            ))
        })?;
        let pointer = unsafe { alloc_zeroed(layout) };
        if pointer.is_null() {
            return Err(InstallErrorKind::Verification(format!(
                "not enough memory to hold the {out_size}-byte xz output; not unpacked"
            )));
        }
        let mut output = unsafe { Vec::from_raw_parts(pointer, out_size, out_size) };
        let mut memlimit = u64::MAX;
        let mut in_pos = 0_usize;
        let mut out_pos = 0_usize;
        let code = unsafe {
            decode(
                &mut memlimit,
                LZMA_CONCATENATED,
                std::ptr::null(),
                input.as_ptr(),
                &mut in_pos,
                input.len(),
                output.as_mut_ptr(),
                &mut out_pos,
                output.len(),
            )
        };
        if code != LZMA_OK {
            return Err(match code {
                10 => InstallErrorKind::Verification(format!(
                    "the decompressed xz archive is larger than the {limit}-byte limit or the stream is incomplete; not unpacked"
                )),
                7..=9 => InstallErrorKind::UnsafeArchive(format!(
                    "the xz archive is not a valid .xz stream (liblzma error {code}); not unpacked"
                )),
                other => InstallErrorKind::UnsafeArchive(format!(
                    "liblzma could not decode the xz archive (error {other}); not unpacked"
                )),
            });
        }
        if in_pos != input.len() {
            return Err(InstallErrorKind::UnsafeArchive(format!(
                "the xz archive has {} trailing bytes after its stream; not unpacked",
                input.len() - in_pos
            )));
        }
        if out_pos > output.len() {
            return Err(InstallErrorKind::UnsafeArchive(
                "liblzma reported more output than the buffer holds".to_string(),
            ));
        }
        output.truncate(out_pos);
        Ok(output)
    }
}

#[cfg(not(unix))]
mod xz_runtime {
    use super::InstallErrorKind;
    use std::path::Path;

    pub fn available() -> bool {
        false
    }

    pub fn decompress(archive: &Path, _installed_bytes: u64) -> Result<Vec<u8>, InstallErrorKind> {
        Err(InstallErrorKind::UnsupportedArchive(format!(
            "the `tar.xz` archive needs liblzma, which this build only loads on Unix hosts; unpack {} externally and use a staged directory",
            archive.display()
        )))
    }
}

fn extract_tar_xz(
    archive: &Path,
    destination: &Path,
    max_bytes: u64,
) -> Result<usize, InstallErrorKind> {
    let parent = destination.parent().ok_or_else(|| InstallErrorKind::Io {
        path: destination.to_path_buf(),
        action: "create the decompressed archive",
        message: "the destination has no parent folder".to_string(),
    })?;
    let spool = parent.join(format!("archive-{}.tar", unique_nonce()));
    let decoded = (|| {
        let tar = xz_runtime::decompress(archive, max_bytes)?;
        fs::write(&spool, &tar)
            .map_err(|error| io_err(&spool, "write the decompressed archive", error))?;
        extract_tar(&spool, destination, max_bytes)
    })();
    let _ = fs::remove_file(&spool);
    decoded
}

fn preflight_tar_xz(archive: &Path, max_bytes: u64) -> Result<(), InstallErrorKind> {
    let temp = tempfile::NamedTempFile::new().map_err(|error| InstallErrorKind::Io {
        path: PathBuf::from("<system temporary folder>"),
        action: "create a temporary file for the archive preflight",
        message: error.to_string(),
    })?;
    let tar = xz_runtime::decompress(archive, max_bytes)?;
    fs::write(temp.path(), &tar)
        .map_err(|error| io_err(temp.path(), "write the decompressed archive", error))?;
    scan_tar(temp.path(), max_bytes).map(|_| ())
}

// ---------------------------------------------------------------------------
// downloading through the shared queue
// ---------------------------------------------------------------------------

async fn download_artifact(
    context: &InstallContext,
    plan: &InstallPlan,
    url: &str,
) -> Result<(PathBuf, u64), InstallErrorKind> {
    let downloader = Downloader::new(DownloadConfig::default())
        .map_err(|error| InstallErrorKind::Download(error.to_string()))?;
    let queue = DownloadQueue::new(DownloadQueueConfig::default(), downloader, |_progress| {});
    let file_name = artifact_file_name(plan);
    let spec = FileSpec {
        name: file_name.clone(),
        to: None,
        bytes: plan.size,
        sha256: Some(plan.sha256.to_ascii_lowercase()),
        alt_sha256: Vec::new(),
        key: None,
        role: Some(plan.component.clone()),
    };
    let request = DownloadRequest::new(url.to_string(), context.download_dir(), spec);
    let id = queue
        .add(request)
        .map_err(|error| InstallErrorKind::Download(error.to_string()))?;
    let snapshot = queue
        .wait_for_status(
            id,
            &[
                QueueStatus::Done,
                QueueStatus::Failed,
                QueueStatus::Cancelled,
            ],
        )
        .await
        .map_err(|error| InstallErrorKind::Download(error.to_string()))?;
    let _ = queue.shutdown().await;
    match snapshot.status {
        QueueStatus::Done => {
            let destination = snapshot
                .destination
                .unwrap_or_else(|| context.download_dir().join(file_name));
            Ok((destination, snapshot.downloaded_bytes))
        }
        QueueStatus::Failed => {
            Err(InstallErrorKind::Download(snapshot.error.unwrap_or_else(
                || format!("download failed ({})", snapshot.status),
            )))
        }
        QueueStatus::Cancelled => Err(InstallErrorKind::Download(
            "the download was cancelled before it finished".to_string(),
        )),
        other => Err(InstallErrorKind::Download(format!(
            "the download ended in an unexpected state ({other})"
        ))),
    }
}

// ---------------------------------------------------------------------------
// current/older no-op check
// ---------------------------------------------------------------------------

struct Noop {
    status: InstallStatus,
    version: String,
    active_folder: Option<String>,
    previous_version: Option<String>,
    pinned: Option<String>,
    note: String,
}

fn check_noop(
    context: &InstallContext,
    plan: &InstallPlan,
    state: &InstallerState,
) -> Option<Noop> {
    let section = state.component(&plan.component)?;
    let active = section
        .active
        .as_deref()
        .filter(|folder| safe_child_name(folder))?;
    let record = section.versions.get(active)?;
    let live = context.live_dir(&plan.component).join(active);
    let same_identity = match plan.kind {
        ComponentKind::Engine => {
            record.kind == ComponentKind::Engine
                && record.version == plan.version
                && record
                    .manifest_sha256
                    .eq_ignore_ascii_case(&plan.manifest_sha256)
        }
        ComponentKind::Control | ComponentKind::App => {
            record.kind == plan.kind
                && record.version == plan.version
                && record.entry == plan.entry
                && match &plan.source {
                    InstallSource::StagedDirectory { path } => payload_digest(path)
                        .map(|(digest, _, _)| digest.eq_ignore_ascii_case(&record.payload_sha256))
                        .unwrap_or(false),
                    _ => {
                        plan.sha256.is_empty()
                            || record.artifact_sha256.eq_ignore_ascii_case(&plan.sha256)
                    }
                }
        }
    };
    if same_identity && verify_payload(&live, plan).is_ok() {
        return Some(Noop {
            status: InstallStatus::UpToDate,
            version: record.version.clone(),
            active_folder: Some(active.to_string()),
            previous_version: version_of(state, &plan.component, section.previous.as_ref()),
            pinned: section.pinned.clone(),
            note: format!(
                "{} {} is already installed and verified; nothing was changed",
                plan.package_id, plan.version
            ),
        });
    }
    if !context.force {
        if let (Ok(active_key), Ok(plan_key)) =
            (version_key(&record.version), version_key(&plan.version))
        {
            if active_key > plan_key {
                return Some(Noop {
                    status: InstallStatus::UpToDate,
                    version: record.version.clone(),
                    active_folder: Some(active.to_string()),
                    previous_version: version_of(
                        state,
                        &plan.component,
                        section.previous.as_ref(),
                    ),
                    pinned: section.pinned.clone(),
                    note: format!(
                        "{} {} is already installed and is newer than this package ({}); nothing was changed",
                        plan.package_id, record.version, plan.version
                    ),
                });
            }
        }
    }
    None
}

fn noop_result(
    component: &str,
    noop: Noop,
    dry_run: bool,
    steps: Vec<InstallStep>,
) -> InstallResult {
    InstallResult {
        component: component.to_string(),
        status: noop.status,
        version: noop.version,
        previous_version: noop.previous_version,
        active_folder: noop.active_folder,
        pinned: noop.pinned,
        changed: false,
        dry_run,
        backup_dir: None,
        note: Some(noop.note),
        steps,
    }
}

// ---------------------------------------------------------------------------
// install
// ---------------------------------------------------------------------------

/// Install, verify and activate the planned package.
///
/// With `context.dry_run` nothing is downloaded, created, swapped or written:
/// the result reports the planned steps, and local staged directories/local
/// archives are still verified (read-only) so a bad local package fails here.
/// A feed archive is only checked for format support in a dry run; its bytes
/// are fetched and verified in a real run.
///
/// The active version is left untouched on every failure before `RecordState`.
/// A failure while writing `state.json` removes a freshly moved final folder
/// and restores folders moved to the backup folder (best effort).
pub async fn install(
    context: &InstallContext,
    plan: &InstallPlan,
) -> Result<InstallResult, InstallError> {
    plan.validate()?;
    let mut log = StepLog::new(planned_steps_for_install(context, plan));
    if !matches!(plan.source, InstallSource::StagedDirectory { .. }) {
        if let Err(kind) = archive_format_supported(&plan.format) {
            return fail_step(&mut log, InstallStepKind::Unpack, kind);
        }
    }
    if context.dry_run {
        return dry_run_install(context, plan, log);
    }
    install_locked(context, plan, log).await
}

fn dry_run_install(
    context: &InstallContext,
    plan: &InstallPlan,
    mut log: StepLog,
) -> Result<InstallResult, InstallError> {
    let state = attempt!(log, Prepare, InstallerState::load(context));
    if let Some(noop) = check_noop(context, plan, &state) {
        let note = noop.note.clone();
        log.skip_all_planned(&note);
        return Ok(noop_result(&plan.component, noop, true, log.into_steps()));
    }
    match &plan.source {
        InstallSource::StagedDirectory { path } => {
            let _ = attempt!(log, VerifyPackage, verify_payload(path, plan));
        }
        InstallSource::LocalArchive { path } => {
            attempt!(log, VerifyArtifact, verify_artifact_file(path, plan));
            let scanned = match plan.format.as_str() {
                "tar" => scan_tar(path, plan.installed_bytes).map(|_| ()),
                "zip" => scan_zip(path, plan.installed_bytes).map(|_| ()),
                "tar.gz" => preflight_tar_gz(path, plan.installed_bytes),
                "tar.xz" => preflight_tar_xz(path, plan.installed_bytes),
                other => Err(format_unsupported(other)),
            };
            if let Err(kind) = scanned {
                return fail_step(&mut log, InstallStepKind::Unpack, kind);
            }
        }
        InstallSource::Feed { .. } => {
            // The archive is not fetched in a dry run; format support was
            // checked before this call.
        }
    }
    let section = state.component(&plan.component);
    let previous_version = version_of(
        &state,
        &plan.component,
        section.and_then(|record| record.previous.as_ref()),
    );
    Ok(InstallResult {
        component: plan.component.clone(),
        status: InstallStatus::DryRun,
        version: plan.version.clone(),
        previous_version,
        active_folder: section.and_then(|record| record.active.clone()),
        pinned: section.and_then(|record| record.pinned.clone()),
        changed: false,
        dry_run: true,
        backup_dir: None,
        note: Some("dry run: nothing was downloaded, unpacked, swapped or recorded".to_string()),
        steps: log.into_steps(),
    })
}

async fn install_locked(
    context: &InstallContext,
    plan: &InstallPlan,
    mut log: StepLog,
) -> Result<InstallResult, InstallError> {
    // A read-only check first, so an up-to-date answer creates no folders.
    let snapshot_state = attempt!(log, Prepare, InstallerState::load(context));
    if let Some(noop) = check_noop(context, plan, &snapshot_state) {
        let note = noop.note.clone();
        log.skip_all_planned(&note);
        return Ok(noop_result(&plan.component, noop, false, log.into_steps()));
    }

    let _lock = attempt!(log, Prepare, UpdateLock::acquire(context));
    let state = attempt!(log, Prepare, InstallerState::load(context));
    if let Some(noop) = check_noop(context, plan, &state) {
        let note = noop.note.clone();
        log.skip_all_planned(&note);
        return Ok(noop_result(&plan.component, noop, false, log.into_steps()));
    }
    attempt!(log, Prepare, prepare_directories(context));
    log.complete(
        InstallStepKind::Prepare,
        "update lock held; download, backup and staging folders ready; old staging swept",
    );

    // --- Download
    let artifact: Option<PathBuf> = match &plan.source {
        InstallSource::Feed { url } => {
            let cached = context.download_dir().join(artifact_file_name(plan));
            if artifact_ok(&cached, plan) {
                log.skip(
                    InstallStepKind::Download,
                    &format!("verified artifact already present: {}", cached.display()),
                );
                Some(cached)
            } else {
                let (destination, bytes) =
                    attempt!(log, Download, download_artifact(context, plan, url).await);
                log.complete(
                    InstallStepKind::Download,
                    &format!(
                        "{bytes} bytes downloaded through DownloadQueue into the downloads folder"
                    ),
                );
                Some(destination)
            }
        }
        InstallSource::LocalArchive { path } => {
            log.skip(
                InstallStepKind::Download,
                "local archive: nothing downloaded",
            );
            Some(path.clone())
        }
        InstallSource::StagedDirectory { .. } => {
            log.skip(
                InstallStepKind::Download,
                "staged directory: nothing downloaded",
            );
            None
        }
    };

    // --- VerifyArtifact
    match &plan.source {
        InstallSource::StagedDirectory { .. } => {
            log.skip(
                InstallStepKind::VerifyArtifact,
                "the staged directory is verified file by file",
            );
        }
        _ => {
            let path = artifact.as_ref().expect("archive sources have an artifact");
            attempt!(log, VerifyArtifact, verify_artifact_file(path, plan));
            log.complete(
                InstallStepKind::VerifyArtifact,
                &format!(
                    "{} is {} bytes with the planned SHA-256",
                    path.display(),
                    plan.size
                ),
            );
        }
    }

    // --- Unpack into a fresh staging folder
    let stage_root = attempt!(log, Unpack, unique_stage(context));
    let mut stage_guard = StageGuard::new(stage_root.clone());
    let payload = stage_root.join("payload");
    let unpack_detail: String = match &plan.source {
        InstallSource::StagedDirectory { path } => {
            let total = attempt!(
                log,
                Unpack,
                copy_tree_bounded(path, &payload, plan.installed_bytes)
            );
            format!("staged directory copied into a fresh staging folder ({total} bytes)")
        }
        _ => {
            let archive = artifact.as_ref().expect("archive sources have an artifact");
            let extracted = match plan.format.as_str() {
                "tar" => extract_tar(archive, &payload, plan.installed_bytes),
                "tar.gz" => extract_tar_gz(archive, &payload, plan.installed_bytes),
                "tar.xz" => extract_tar_xz(archive, &payload, plan.installed_bytes),
                "zip" => extract_zip(archive, &payload, plan.installed_bytes),
                other => Err(format_unsupported(other)),
            };
            let members = attempt!(log, Unpack, extracted);
            format!(
                "{} archive unpacked into the staging folder ({members} members)",
                plan.format
            )
        }
    };
    log.complete(InstallStepKind::Unpack, &unpack_detail);

    // --- VerifyPackage
    let verified = attempt!(log, VerifyPackage, verify_payload(&payload, plan));
    let verify_detail = match plan.kind {
        ComponentKind::Engine => format!(
            "{} {}: manifest hash, identity, package size and all {} file hashes verified",
            verified.package_id, verified.version, verified.file_count
        ),
        ComponentKind::Control | ComponentKind::App => format!(
            "{} {} ({}): tree safety, entry file, size bound and {} file hashes verified (payload {})",
            verified.package_id,
            verified.version,
            plan.kind,
            verified.file_count,
            verified.payload_sha256
        ),
    };
    log.complete(InstallStepKind::VerifyPackage, &verify_detail);

    // --- TestStart: optional hook on the verified staging folder, before any
    // live folder is touched. No hook configured means the step is skipped.
    match &context.test_start {
        Some(hook) => {
            let entrypoint = match safe_entry_path(&verified.entrypoint) {
                Ok(Some(relative)) => payload.join(relative),
                Ok(None) => payload.clone(),
                Err(kind) => return fail_step(&mut log, InstallStepKind::VerifyPackage, kind),
            };
            let request = TestStartRequest {
                component: plan.component.clone(),
                package_id: verified.package_id.clone(),
                version: verified.version.clone(),
                platform: plan.platform.clone(),
                backend: plan.backend.clone(),
                variant: plan.variant.clone(),
                staging_dir: payload.clone(),
                entrypoint,
            };
            match hook.test_start(&request) {
                Ok(()) => log.complete(
                    InstallStepKind::TestStart,
                    "test-start hook passed on the staged package",
                ),
                Err(reason) => {
                    return fail_step(
                        &mut log,
                        InstallStepKind::TestStart,
                        InstallErrorKind::TestStart(reason),
                    )
                }
            }
        }
        None => log.skip(
            InstallStepKind::TestStart,
            "no test-start hook is configured",
        ),
    }

    // --- Backup (a damaged copy of this package or a stale suffixed conflict)
    let decision = match resolve_target_folder(context, plan, &verified) {
        Ok(decision) => decision,
        Err(kind) => return fail_step(&mut log, InstallStepKind::Backup, kind),
    };
    let mut moved = decision.moved;
    if moved.is_empty() {
        if decision.reuse_existing {
            log.skip(
                InstallStepKind::Backup,
                "an identical verified package is already in the live folder",
            );
        } else {
            log.skip(
                InstallStepKind::Backup,
                "no conflicting installed folder was moved",
            );
        }
    } else {
        log.complete(
            InstallStepKind::Backup,
            &format!(
                "moved {} conflicting installed folder(s) to {}",
                moved.len(),
                context.backup_dir_for(&plan.component).display()
            ),
        );
    }

    // --- Activate: rename the verified staging payload into the live folder
    let live_dir = context.live_dir(&plan.component);
    let final_path = live_dir.join(&decision.final_folder);
    let mut created = false;
    if decision.reuse_existing {
        log.skip(
            InstallStepKind::Activate,
            "the verified package already sits in the live folder; only recorded state changes",
        );
    } else {
        if let Err(kind) = fs::create_dir_all(&live_dir)
            .map_err(|error| io_err(&live_dir, "create the live folder", error))
        {
            restore_moves(&moved);
            return fail_step(&mut log, InstallStepKind::Activate, kind);
        }
        if exists_no_follow(&final_path) {
            let kind = InstallErrorKind::InvalidState(format!(
                "{} appeared while the update was running; nothing was swapped",
                final_path.display()
            ));
            restore_moves(&moved);
            return fail_step(&mut log, InstallStepKind::Activate, kind);
        }
        match move_dir_into_place(&payload, &final_path) {
            Ok(()) => {
                created = true;
                log.complete(
                    InstallStepKind::Activate,
                    &format!(
                        "verified staging folder moved into {}",
                        final_path.display()
                    ),
                );
            }
            Err(kind) => {
                restore_moves(&moved);
                return fail_step(&mut log, InstallStepKind::Activate, kind);
            }
        }
    }

    // --- Prune: move tracked versions beyond the retention count to backups
    let old_section = state
        .component(&plan.component)
        .cloned()
        .unwrap_or_default();
    let old_active = old_section
        .active
        .clone()
        .filter(|folder| safe_child_name(folder));
    let new_previous = match &old_active {
        Some(active) if active != &decision.final_folder => Some(active.clone()),
        _ => old_section
            .previous
            .clone()
            .filter(|folder| safe_child_name(folder)),
    };
    let mut keep: BTreeSet<String> = BTreeSet::new();
    keep.insert(decision.final_folder.clone());
    if let Some(previous) = &new_previous {
        keep.insert(previous.clone());
    }
    let mut candidates: Vec<(String, [u64; 4])> = old_section
        .versions
        .iter()
        .filter_map(|(folder, record)| {
            if keep.contains(folder)
                || !safe_child_name(folder)
                || !exists_no_follow(&live_dir.join(folder))
            {
                return None;
            }
            Some((folder.clone(), version_key(&record.version).ok()?))
        })
        .collect();
    candidates.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let extra_slots = context.keep_versions.max(1).saturating_sub(keep.len());
    let mut pruned_folders: Vec<String> = Vec::new();
    for (folder, _) in candidates.into_iter().skip(extra_slots) {
        let from = live_dir.join(&folder);
        if let Ok(backup) = move_to_backup(context, &plan.component, &from) {
            moved.push((backup, from));
            pruned_folders.push(folder);
        }
    }
    if pruned_folders.is_empty() {
        log.skip(InstallStepKind::Prune, "no older versions to prune");
    } else {
        log.complete(
            InstallStepKind::Prune,
            &format!(
                "kept the active and previous versions; moved to backups: {}",
                pruned_folders.join(", ")
            ),
        );
    }

    // --- RecordState: one atomic write of the whole new bookkeeping
    let now = now_iso();
    let old_active_version = old_active
        .as_ref()
        .and_then(|folder| old_section.versions.get(folder))
        .map(|record| record.version.clone());
    let mut next_state = state.clone();
    {
        let section = next_state.section_mut(&plan.component);
        section.kind = plan.kind;
        section.active = Some(decision.final_folder.clone());
        section.previous = new_previous.clone();
        section.pinned = None;
        for folder in &pruned_folders {
            section.versions.remove(folder);
        }
        section.versions.insert(
            decision.final_folder.clone(),
            InstalledVersion {
                package_id: verified.package_id.clone(),
                version: verified.version.clone(),
                manifest_sha256: match plan.kind {
                    ComponentKind::Engine => plan.manifest_sha256.to_ascii_lowercase(),
                    ComponentKind::Control | ComponentKind::App => String::new(),
                },
                artifact_sha256: match &plan.source {
                    InstallSource::StagedDirectory { .. } => String::new(),
                    _ => plan.sha256.to_ascii_lowercase(),
                },
                installed_at: now.clone(),
                installed_bytes: plan.installed_bytes,
                payload_sha256: verified.payload_sha256.clone(),
                entry: verified.entrypoint.clone(),
                kind: plan.kind,
            },
        );
    }
    next_state.push_history(HistoryEntry {
        at: now,
        action: "install".to_string(),
        component: plan.component.clone(),
        from: old_active_version,
        to: Some(plan.version.clone()),
        ok: true,
        detail: Some(format!(
            "{} active folder {}",
            plan.kind, decision.final_folder
        )),
    });
    if let Err(kind) = save_state(context, &next_state) {
        if created {
            let _ = fs::remove_dir_all(&final_path);
        }
        restore_moves(&moved);
        return fail_step(&mut log, InstallStepKind::RecordState, kind);
    }
    let state = next_state;
    log.complete(
        InstallStepKind::RecordState,
        &format!(
            "state.json written: active {}{}, pin cleared",
            decision.final_folder,
            new_previous
                .as_ref()
                .map(|previous| format!(", previous {previous}"))
                .unwrap_or_default()
        ),
    );

    // --- Cleanup: staging always goes; a downloaded archive goes on success
    let mut cleanup_notes: Vec<String> = Vec::new();
    if matches!(plan.source, InstallSource::Feed { .. }) {
        let cached = context.download_dir().join(artifact_file_name(plan));
        let mut removed = fs::remove_file(&cached).is_ok();
        if let Ok(part) = part_path(&cached) {
            let _ = fs::remove_file(part);
        }
        if let Some(path) = &artifact {
            if fs::remove_file(path).is_ok() {
                removed = true;
            }
            if let Ok(part) = part_path(path) {
                let _ = fs::remove_file(part);
            }
        }
        if removed {
            cleanup_notes.push("downloaded archive removed".to_string());
        }
    }
    if fs::remove_dir_all(&stage_root).is_ok() {
        cleanup_notes.push("staging folder removed".to_string());
    }
    stage_guard.disarm();
    if cleanup_notes.is_empty() {
        cleanup_notes.push("nothing left to clean".to_string());
    }
    log.complete(InstallStepKind::Cleanup, &cleanup_notes.join("; "));

    let previous_version = new_previous
        .as_ref()
        .and_then(|previous| state.component(&plan.component)?.versions.get(previous))
        .map(|record| record.version.clone());
    let backup_dir = if moved.is_empty() {
        None
    } else {
        Some(context.backup_dir_for(&plan.component))
    };
    Ok(InstallResult {
        component: plan.component.clone(),
        status: InstallStatus::Installed,
        version: plan.version.clone(),
        previous_version,
        active_folder: Some(decision.final_folder),
        pinned: None,
        changed: true,
        dry_run: false,
        backup_dir,
        note: None,
        steps: log.into_steps(),
    })
}

// ---------------------------------------------------------------------------
// rollback
// ---------------------------------------------------------------------------

fn rollback_target(
    context: &InstallContext,
    component: &str,
    state: &InstallerState,
) -> Result<InstalledTarget, InstallErrorKind> {
    let missing = || {
        InstallErrorKind::RollbackUnavailable(
            "there is no previous version to return to (the last update kept none, or none has happened)"
                .to_string(),
        )
    };
    let section = state.component(component).ok_or_else(missing)?;
    let previous = section
        .previous
        .clone()
        .filter(|folder| safe_child_name(folder))
        .ok_or_else(missing)?;
    if section.active.as_deref() == Some(previous.as_str()) {
        return Err(InstallErrorKind::RollbackUnavailable(format!(
            "the active version is already the previous one ({previous}); there is nothing older to return to"
        )));
    }
    let folder_path = context.live_dir(component).join(&previous);
    if !exists_no_follow(&folder_path) {
        return Err(InstallErrorKind::RollbackUnavailable(format!(
            "the previous version ({previous}) is no longer in {}; nothing was changed",
            context.live_dir(component).display()
        )));
    }
    verify_installed_folder(
        context,
        component,
        &previous,
        section.versions.get(&previous),
    )
}

/// Return to the previous installed version. Nothing is downloaded, no folder
/// is moved: both version folders stay in place, the state pointer swaps
/// (`active = previous`, `previous = old active`) and the restored version
/// becomes pinned, so a newer folder being present does not override it.
pub fn rollback(context: &InstallContext, component: &str) -> Result<InstallResult, InstallError> {
    validate_component_path(component).map_err(InstallError::plain)?;
    let mut log = StepLog::new(planned_steps_for_rollback());
    if context.dry_run {
        let state = attempt!(log, Prepare, InstallerState::load(context));
        let target = match rollback_target(context, component, &state) {
            Ok(target) => target,
            Err(kind) => return fail_step(&mut log, InstallStepKind::VerifyPackage, kind),
        };
        log.set(
            InstallStepKind::VerifyPackage,
            StepStatus::Planned,
            &format!(
                "{} {} verified (manifest hash, identity, full file hashes)",
                target.package_id, target.version
            ),
        );
        let section = state.component(component).cloned().unwrap_or_default();
        let previous_version = version_of(&state, component, section.active.as_ref());
        let active_folder = section.active.clone();
        return Ok(InstallResult {
            component: component.to_string(),
            status: InstallStatus::DryRun,
            version: target.version,
            previous_version,
            active_folder: active_folder.clone(),
            pinned: section.pinned,
            changed: false,
            dry_run: true,
            backup_dir: None,
            note: Some(format!(
                "dry run: would make {} the active version and pin it, with {} as the previous version",
                target.folder,
                active_folder.unwrap_or_else(|| "none".to_string())
            )),
            steps: log.into_steps(),
        });
    }

    let _lock = attempt!(log, Prepare, UpdateLock::acquire(context));
    let state = attempt!(log, Prepare, InstallerState::load(context));
    log.complete(
        InstallStepKind::Prepare,
        "update lock held; state.json read",
    );
    let target = match rollback_target(context, component, &state) {
        Ok(target) => target,
        Err(kind) => return fail_step(&mut log, InstallStepKind::VerifyPackage, kind),
    };
    log.complete(
        InstallStepKind::VerifyPackage,
        &format!(
            "{} {} verified (manifest hash, identity, package size and every file hash)",
            target.package_id, target.version
        ),
    );

    let old_section = state.component(component).cloned().unwrap_or_default();
    let old_active = old_section
        .active
        .clone()
        .filter(|folder| safe_child_name(folder));
    let old_active_version = version_of(&state, component, old_active.as_ref());
    let live_dir = context.live_dir(component);

    // Prune versions beyond the retention count, never active/previous/pinned.
    let mut keep: BTreeSet<String> = BTreeSet::new();
    keep.insert(target.folder.clone());
    if let Some(active) = &old_active {
        keep.insert(active.clone());
    }
    let mut candidates: Vec<(String, [u64; 4])> = old_section
        .versions
        .iter()
        .filter_map(|(folder, record)| {
            if keep.contains(folder)
                || !safe_child_name(folder)
                || !exists_no_follow(&live_dir.join(folder))
            {
                return None;
            }
            Some((folder.clone(), version_key(&record.version).ok()?))
        })
        .collect();
    candidates.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let extra_slots = context.keep_versions.max(1).saturating_sub(keep.len());
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut pruned_folders: Vec<String> = Vec::new();
    for (folder, _) in candidates.into_iter().skip(extra_slots) {
        let from = live_dir.join(&folder);
        if let Ok(backup) = move_to_backup(context, component, &from) {
            moved.push((backup, from));
            pruned_folders.push(folder);
        }
    }
    if pruned_folders.is_empty() {
        log.skip(InstallStepKind::Prune, "no older versions to prune");
    } else {
        log.complete(
            InstallStepKind::Prune,
            &format!(
                "kept the restored active and previous versions; moved to backups: {}",
                pruned_folders.join(", ")
            ),
        );
    }

    let now = now_iso();
    let mut next_state = state.clone();
    {
        let section = next_state.section_mut(component);
        section.kind = target.kind;
        section.active = Some(target.folder.clone());
        section.previous = old_active.clone();
        section.pinned = Some(target.folder.clone());
        for folder in &pruned_folders {
            section.versions.remove(folder);
        }
        section
            .versions
            .entry(target.folder.clone())
            .or_insert_with(|| InstalledVersion {
                package_id: target.package_id.clone(),
                version: target.version.clone(),
                manifest_sha256: target.manifest_sha256.to_ascii_lowercase(),
                artifact_sha256: old_section
                    .versions
                    .get(&target.folder)
                    .map(|record| record.artifact_sha256.clone())
                    .unwrap_or_default(),
                installed_at: now.clone(),
                installed_bytes: target.installed_bytes,
                payload_sha256: target.payload_sha256.clone(),
                entry: target.entry.clone(),
                kind: target.kind,
            });
    }
    next_state.push_history(HistoryEntry {
        at: now,
        action: "rollback".to_string(),
        component: component.to_string(),
        from: old_active_version.clone(),
        to: Some(target.version.clone()),
        ok: true,
        detail: Some(format!("pinned {}", target.folder)),
    });
    if let Err(kind) = save_state(context, &next_state) {
        restore_moves(&moved);
        return fail_step(&mut log, InstallStepKind::RecordState, kind);
    }
    log.complete(
        InstallStepKind::RecordState,
        &format!(
            "state.json written: active {}, previous {}, pinned {}",
            target.folder,
            old_active.clone().unwrap_or_else(|| "none".to_string()),
            target.folder
        ),
    );
    let backup_dir = if moved.is_empty() {
        None
    } else {
        Some(context.backup_dir_for(component))
    };
    Ok(InstallResult {
        component: component.to_string(),
        status: InstallStatus::RolledBack,
        version: target.version,
        previous_version: old_active_version,
        active_folder: Some(target.folder.clone()),
        pinned: Some(target.folder),
        changed: true,
        dry_run: false,
        backup_dir,
        note: None,
        steps: log.into_steps(),
    })
}

// ---------------------------------------------------------------------------
// pin / unpin
// ---------------------------------------------------------------------------

fn pin_target(
    context: &InstallContext,
    component: &str,
    folder: &str,
    state: &InstallerState,
) -> Result<InstalledTarget, InstallErrorKind> {
    let section = state.component(component).ok_or_else(|| {
        InstallErrorKind::InvalidRequest(format!("{component} has no installed versions to pin"))
    })?;
    let record = section.versions.get(folder).ok_or_else(|| {
        InstallErrorKind::InvalidRequest(format!(
            "{folder} is not an installed version of {component}"
        ))
    })?;
    let path = context.live_dir(component).join(folder);
    if !exists_no_follow(&path) {
        return Err(InstallErrorKind::InvalidRequest(format!(
            "the installed folder {folder} is missing from {}",
            context.live_dir(component).display()
        )));
    }
    verify_installed_folder(context, component, folder, Some(record))
}

/// Record `folder` as the version a start should prefer. The folder must be a
/// tracked, fully verified installed version. Dry-run verifies and reports
/// without writing state.
pub fn pin(
    context: &InstallContext,
    component: &str,
    folder: &str,
) -> Result<InstallResult, InstallError> {
    validate_component_path(component).map_err(InstallError::plain)?;
    validate_folder_name(folder).map_err(InstallError::plain)?;
    let mut log = StepLog::new(planned_steps_for_pin(folder, false));
    if context.dry_run {
        let state = attempt!(log, Prepare, InstallerState::load(context));
        let target = match pin_target(context, component, folder, &state) {
            Ok(target) => target,
            Err(kind) => return fail_step(&mut log, InstallStepKind::VerifyPackage, kind),
        };
        log.set(
            InstallStepKind::VerifyPackage,
            StepStatus::Planned,
            &format!(
                "{} {} verified (manifest hash, identity, full file hashes)",
                target.package_id, target.version
            ),
        );
        let section = state.component(component).cloned().unwrap_or_default();
        let previous_version = version_of(&state, component, section.previous.as_ref());
        return Ok(InstallResult {
            component: component.to_string(),
            status: InstallStatus::DryRun,
            version: target.version,
            previous_version,
            active_folder: section.active,
            pinned: section.pinned,
            changed: false,
            dry_run: true,
            backup_dir: None,
            note: Some(format!("dry run: would pin the installed version {folder}")),
            steps: log.into_steps(),
        });
    }
    let _lock = attempt!(log, Prepare, UpdateLock::acquire(context));
    let mut state = attempt!(log, Prepare, InstallerState::load(context));
    log.complete(
        InstallStepKind::Prepare,
        "update lock held; state.json read",
    );
    let target = match pin_target(context, component, folder, &state) {
        Ok(target) => target,
        Err(kind) => return fail_step(&mut log, InstallStepKind::VerifyPackage, kind),
    };
    log.complete(
        InstallStepKind::VerifyPackage,
        &format!(
            "{} {} verified (manifest hash, identity, package size and every file hash)",
            target.package_id, target.version
        ),
    );
    let section_before = state.component(component).cloned().unwrap_or_default();
    if section_before.pinned.as_deref() == Some(folder) {
        log.skip(
            InstallStepKind::RecordState,
            &format!("{folder} was already pinned"),
        );
        let previous_version = version_of(&state, component, section_before.previous.as_ref());
        return Ok(InstallResult {
            component: component.to_string(),
            status: InstallStatus::Pinned,
            version: target.version,
            previous_version,
            active_folder: section_before.active,
            pinned: section_before.pinned,
            changed: false,
            dry_run: false,
            backup_dir: None,
            note: Some(format!("{folder} was already pinned")),
            steps: log.into_steps(),
        });
    }
    let now = now_iso();
    {
        let section = state.section_mut(component);
        section.pinned = Some(folder.to_string());
    }
    state.push_history(HistoryEntry {
        at: now,
        action: "pin".to_string(),
        component: component.to_string(),
        from: section_before.pinned.clone(),
        to: Some(folder.to_string()),
        ok: true,
        detail: None,
    });
    attempt!(log, RecordState, save_state(context, &state));
    log.complete(
        InstallStepKind::RecordState,
        &format!("state.json written: pinned {folder}"),
    );
    let section = state.component(component).cloned().unwrap_or_default();
    let previous_version = version_of(&state, component, section.previous.as_ref());
    Ok(InstallResult {
        component: component.to_string(),
        status: InstallStatus::Pinned,
        version: target.version,
        previous_version,
        active_folder: section.active,
        pinned: section.pinned,
        changed: true,
        dry_run: false,
        backup_dir: None,
        note: None,
        steps: log.into_steps(),
    })
}

/// Clear the recorded pin. Package folders are not touched.
pub fn unpin(context: &InstallContext, component: &str) -> Result<InstallResult, InstallError> {
    validate_component_path(component).map_err(InstallError::plain)?;
    let mut log = StepLog::new(planned_steps_for_pin("(no folder)", true));
    if context.dry_run {
        let state = attempt!(log, Prepare, InstallerState::load(context));
        let section = state.component(component).cloned().unwrap_or_default();
        log.set(
            InstallStepKind::VerifyPackage,
            StepStatus::Skipped,
            "unpin verifies no package",
        );
        let previous_version = version_of(&state, component, section.previous.as_ref());
        let active_version = version_of(&state, component, section.active.as_ref());
        return Ok(InstallResult {
            component: component.to_string(),
            status: InstallStatus::DryRun,
            version: active_version.unwrap_or_default(),
            previous_version,
            active_folder: section.active,
            pinned: section.pinned.clone(),
            changed: false,
            dry_run: true,
            backup_dir: None,
            note: Some(if section.pinned.is_some() {
                "dry run: would clear the recorded pin".to_string()
            } else {
                "dry run: no version is pinned".to_string()
            }),
            steps: log.into_steps(),
        });
    }
    let _lock = attempt!(log, Prepare, UpdateLock::acquire(context));
    let mut state = attempt!(log, Prepare, InstallerState::load(context));
    log.complete(
        InstallStepKind::Prepare,
        "update lock held; state.json read",
    );
    log.set(
        InstallStepKind::VerifyPackage,
        StepStatus::Skipped,
        "unpin verifies no package",
    );
    let section_before = state.component(component).cloned().unwrap_or_default();
    if section_before.pinned.is_none() {
        log.skip(
            InstallStepKind::RecordState,
            "no version was pinned; state.json is unchanged",
        );
        let previous_version = version_of(&state, component, section_before.previous.as_ref());
        let active_version = version_of(&state, component, section_before.active.as_ref());
        return Ok(InstallResult {
            component: component.to_string(),
            status: InstallStatus::Unpinned,
            version: active_version.unwrap_or_default(),
            previous_version,
            active_folder: section_before.active,
            pinned: None,
            changed: false,
            dry_run: false,
            backup_dir: None,
            note: Some("no version was pinned".to_string()),
            steps: log.into_steps(),
        });
    }
    let now = now_iso();
    {
        let section = state.section_mut(component);
        section.pinned = None;
    }
    state.push_history(HistoryEntry {
        at: now,
        action: "unpin".to_string(),
        component: component.to_string(),
        from: section_before.pinned.clone(),
        to: None,
        ok: true,
        detail: None,
    });
    attempt!(log, RecordState, save_state(context, &state));
    log.complete(
        InstallStepKind::RecordState,
        "state.json written: pin cleared",
    );
    let section = state.component(component).cloned().unwrap_or_default();
    let previous_version = version_of(&state, component, section.previous.as_ref());
    let active_version = version_of(&state, component, section.active.as_ref());
    Ok(InstallResult {
        component: component.to_string(),
        status: InstallStatus::Unpinned,
        version: active_version.unwrap_or_default(),
        previous_version,
        active_folder: section.active,
        pinned: None,
        changed: true,
        dry_run: false,
        backup_dir: None,
        note: None,
        steps: log.into_steps(),
    })
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    const TAR_GZ_FIXTURE: &[u8] = &[
        31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 237, 214, 203, 110, 163, 48, 20, 6, 96, 214, 121, 10,
        134, 110, 155, 212, 54, 190, 49, 175, 82, 141, 170, 99, 99, 10, 51, 196, 32, 112, 170, 100,
        170, 190, 123, 141, 169, 218, 42, 211, 89, 54, 155, 156, 111, 97, 224, 199, 178, 45, 228,
        3, 56, 255, 216, 121, 151, 125, 43, 18, 41, 33, 210, 49, 58, 63, 18, 82, 178, 143, 243,
        148, 43, 90, 150, 89, 78, 178, 11, 56, 204, 1, 166, 56, 101, 118, 157, 110, 126, 220, 153,
        206, 223, 205, 237, 198, 217, 118, 200, 31, 255, 118, 227, 150, 236, 228, 142, 108, 50,
        116, 5, 250, 206, 236, 194, 49, 124, 123, 253, 75, 206, 255, 95, 255, 148, 159, 215, 63,
        227, 10, 235, 255, 18, 150, 130, 207, 71, 56, 245, 3, 212, 88, 13, 215, 199, 165, 239, 255,
        214, 14, 251, 113, 240, 206, 135, 221, 239, 121, 240, 23, 174, 127, 169, 206, 234, 159, 50,
        26, 95, 9, 88, 255, 23, 240, 188, 201, 243, 98, 182, 173, 219, 195, 195, 147, 155, 230,
        110, 240, 197, 207, 156, 222, 46, 113, 87, 199, 211, 98, 14, 19, 4, 216, 174, 27, 165, 72,
        55, 62, 58, 22, 233, 95, 97, 77, 199, 30, 66, 51, 76, 251, 37, 238, 59, 127, 56, 110, 143,
        90, 62, 72, 190, 222, 53, 96, 255, 56, 159, 70, 180, 227, 97, 205, 226, 126, 155, 78, 227,
        208, 249, 176, 196, 159, 103, 104, 186, 222, 205, 49, 188, 143, 23, 121, 254, 156, 218,
        101, 10, 8, 237, 89, 215, 148, 155, 83, 72, 221, 153, 124, 143, 230, 22, 152, 144, 75, 103,
        41, 180, 50, 165, 48, 20, 128, 59, 86, 85, 202, 186, 166, 1, 90, 10, 1, 132, 26, 98, 153,
        147, 149, 164, 2, 180, 81, 174, 174, 181, 37, 141, 174, 106, 214, 64, 67, 76, 173, 101, 5,
        69, 26, 242, 229, 246, 235, 165, 188, 125, 64, 255, 93, 11, 101, 95, 172, 197, 114, 90,
        171, 56, 137, 140, 163, 3, 163, 138, 83, 78, 116, 173, 132, 49, 18, 42, 9, 165, 174, 88,
        67, 202, 218, 113, 85, 17, 193, 193, 209, 146, 243, 210, 26, 45, 153, 110, 172, 139, 207,
        114, 93, 75, 108, 127, 109, 94, 240, 237, 133, 16, 66, 8, 33, 132, 16, 66, 8, 33, 132, 16,
        66, 8, 33, 132, 16, 250, 236, 21, 236, 76, 208, 18, 0, 40, 0, 0,
    ];
    const TAR_GZ_FIXTURE_SHA: &str =
        "2079c00b740c2b43453f42367b172d806f40483fea7efa6ec5b0959ea6367bd3";
    const TAR_GZ_MANIFEST_SHA: &str =
        "ea43cd58209f33128e49aeef778c573b373bb12d5cbfad8bd8ac7b729a2f0526";
    const TAR_GZ_FIXTURE_SIZE: u64 = 431;
    const TAR_GZ_INSTALLED_BYTES: u64 = 482;
    const ZIP_DEFLATED_FIXTURE: &[u8] = &[
        80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 140, 189, 220, 195, 27, 0, 0, 0, 25, 0, 0, 0,
        6, 0, 0, 0, 101, 110, 103, 105, 110, 101, 83, 86, 212, 79, 202, 204, 211, 47, 206, 224, 74,
        77, 206, 200, 87, 168, 202, 44, 208, 53, 208, 51, 215, 51, 224, 2, 0, 80, 75, 3, 4, 20, 0,
        0, 0, 8, 0, 0, 0, 33, 0, 61, 149, 226, 84, 22, 0, 0, 0, 20, 0, 0, 0, 7, 0, 0, 0, 108, 105,
        98, 46, 116, 120, 116, 171, 202, 44, 80, 72, 73, 77, 203, 73, 44, 73, 77, 81, 40, 72, 172,
        204, 201, 79, 76, 1, 0, 80, 75, 3, 4, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 112, 172, 72, 36,
        253, 0, 0, 0, 188, 1, 0, 0, 21, 0, 0, 0, 101, 110, 103, 105, 110, 101, 45, 99, 111, 109,
        112, 111, 110, 101, 110, 116, 46, 106, 115, 111, 110, 109, 142, 219, 106, 3, 49, 12, 68,
        223, 243, 21, 203, 62, 39, 193, 87, 217, 238, 175, 148, 18, 108, 75, 110, 76, 55, 78, 216,
        117, 202, 134, 144, 127, 239, 94, 74, 91, 74, 94, 6, 233, 104, 24, 205, 125, 211, 52, 237,
        16, 143, 116, 242, 135, 79, 234, 135, 124, 46, 237, 75, 195, 183, 51, 206, 56, 141, 237,
        80, 123, 95, 253, 142, 202, 123, 46, 212, 46, 135, 95, 99, 203, 246, 102, 207, 86, 122,
        233, 124, 77, 231, 254, 52, 227, 46, 151, 235, 184, 27, 45, 28, 64, 173, 215, 224, 227, 7,
        149, 37, 49, 94, 174, 43, 163, 82, 251, 219, 229, 156, 75, 157, 241, 223, 15, 41, 119, 52,
        76, 240, 117, 90, 154, 230, 190, 232, 252, 194, 215, 227, 63, 235, 194, 195, 173, 46, 118,
        161, 127, 208, 112, 244, 66, 195, 108, 6, 23, 73, 234, 40, 144, 89, 144, 65, 162, 81, 224,
        89, 136, 134, 148, 66, 233, 136, 115, 198, 37, 38, 151, 156, 242, 10, 29, 36, 133, 138, 9,
        110, 73, 6, 14, 33, 74, 221, 46, 145, 143, 237, 243, 42, 93, 14, 251, 58, 214, 39, 93, 216,
        147, 46, 202, 144, 37, 109, 164, 176, 16, 9, 32, 177, 160, 181, 78, 218, 88, 112, 140, 243,
        128, 9, 24, 161, 103, 86, 32, 143, 40, 132, 100, 30, 36, 122, 235, 2, 162, 69, 107, 236,
        119, 151, 73, 223, 54, 143, 47, 80, 75, 1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0, 140,
        189, 220, 195, 27, 0, 0, 0, 25, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 237, 129, 0,
        0, 0, 0, 101, 110, 103, 105, 110, 101, 80, 75, 1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0, 33, 0,
        61, 149, 226, 84, 22, 0, 0, 0, 20, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 164, 129,
        63, 0, 0, 0, 108, 105, 98, 46, 116, 120, 116, 80, 75, 1, 2, 20, 3, 20, 0, 0, 0, 8, 0, 0, 0,
        33, 0, 112, 172, 72, 36, 253, 0, 0, 0, 188, 1, 0, 0, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        164, 129, 122, 0, 0, 0, 101, 110, 103, 105, 110, 101, 45, 99, 111, 109, 112, 111, 110, 101,
        110, 116, 46, 106, 115, 111, 110, 80, 75, 5, 6, 0, 0, 0, 0, 3, 0, 3, 0, 172, 0, 0, 0, 170,
        1, 0, 0, 0, 0,
    ];
    const ZIP_DEFLATED_FIXTURE_SHA: &str =
        "4fd403a41e8c3d90dd596dbe8b1b61e90a73723d7a55fe4a25412004d5b2d345";
    const ZIP_DEFLATED_MANIFEST_SHA: &str =
        "4712d24cedf0649f66c9f88c2522537231e005e4f2bbbbfde26d78a5f6597db8";
    const ZIP_DEFLATED_FIXTURE_SIZE: u64 = 620;
    const ZIP_DEFLATED_INSTALLED_BYTES: u64 = 489;
    const DEFLATE_FIXED: &[u8] = &[
        203, 72, 205, 201, 201, 87, 200, 192, 32, 83, 82, 211, 114, 18, 75, 82, 21, 210, 50, 43,
        82, 83, 20, 50, 74, 211, 210, 114, 19, 243, 20, 74, 82, 139, 75, 20, 12, 141, 140, 77, 76,
        205, 204, 45, 44, 13, 0,
    ];
    const DEFLATE_FIXED_PLAIN: &[u8] =
        b"hello hello hello hello deflate fixed huffman test 1234567890";
    const DEFLATE_STORED: &[u8] = &[
        1, 17, 0, 238, 255, 115, 116, 111, 114, 101, 100, 32, 98, 108, 111, 99, 107, 32, 100, 97,
        116, 97,
    ];
    const DEFLATE_STORED_PLAIN: &[u8] = b"stored block data";
    const DEFLATE_DYNAMIC: &[u8] = &[
        133, 149, 199, 78, 196, 64, 12, 134, 95, 37, 143, 64, 47, 199, 165, 151, 165, 119, 110, 89,
        17, 177, 72, 89, 88, 137, 156, 230, 233, 17, 113, 38, 243, 141, 237, 129, 203, 36, 227,
        248, 119, 253, 237, 116, 243, 166, 171, 171, 149, 213, 181, 245, 141, 205, 173, 237, 157,
        221, 106, 82, 205, 126, 37, 117, 187, 156, 215, 230, 181, 63, 130, 66, 188, 53, 237, 168,
        197, 115, 42, 154, 221, 60, 157, 64, 189, 215, 139, 197, 96, 16, 175, 130, 20, 101, 177,
        11, 72, 175, 241, 52, 124, 77, 241, 8, 166, 89, 126, 127, 180, 95, 159, 34, 2, 40, 202, 5,
        213, 71, 20, 69, 226, 224, 100, 120, 154, 8, 77, 9, 66, 10, 86, 148, 221, 148, 68, 247, 78,
        128, 162, 135, 4, 77, 82, 4, 133, 49, 39, 145, 198, 64, 15, 74, 193, 49, 27, 145, 228, 64,
        185, 57, 213, 96, 22, 87, 48, 22, 220, 94, 153, 62, 178, 77, 52, 5, 204, 107, 172, 209,
        224, 49, 235, 207, 16, 165, 45, 97, 234, 106, 170, 240, 185, 106, 152, 230, 159, 83, 48,
        185, 33, 108, 205, 138, 254, 254, 88, 165, 142, 228, 36, 146, 155, 79, 192, 140, 66, 176,
        126, 92, 166, 224, 232, 101, 22, 115, 34, 229, 140, 155, 144, 164, 183, 85, 74, 78, 36,
        121, 136, 26, 197, 102, 128, 241, 34, 222, 183, 124, 32, 105, 192, 82, 128, 140, 31, 140,
        133, 104, 92, 230, 37, 180, 77, 69, 62, 30, 35, 188, 157, 242, 194, 104, 60, 0, 229, 186,
        67, 118, 198, 207, 50, 172, 95, 58, 54, 131, 204, 46, 120, 18, 35, 15, 154, 172, 244, 83,
        216, 121, 122, 47, 68, 200, 145, 196, 225, 175, 87, 219, 88, 206, 160, 102, 28, 214, 201,
        13, 85, 48, 23, 218, 141, 46, 178, 179, 41, 227, 109, 207, 248, 195, 96, 166, 35, 159, 127,
        119, 2, 115, 187, 23, 150, 119, 110, 94, 156, 78, 157, 145, 2, 60, 251, 12, 98, 175, 195,
        63, 5, 164, 159, 211, 172, 3, 102, 154, 80, 99, 162, 212, 68, 1, 32, 118, 238, 205, 250,
        31, 83, 49, 84, 77, 159, 197, 3, 114, 56, 244, 73, 199, 154, 129, 10, 127, 77, 31, 201,
        118, 157, 77, 119, 177, 208, 230, 31, 206, 240, 228, 227, 164, 252, 59, 98, 116, 112, 129,
        16, 213, 58, 69, 5, 166, 185, 149, 31,
    ];
    const DEFLATE_DYNAMIC_PLAIN_SHA: &str =
        "62242229fd91ef169631094fc61af358aacb9180a18a19b651e2b190d55eca5e";
    const DEFLATE_DYNAMIC_PLAIN_LEN: usize = 2257;

    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;

    const XZ_CONTROL_FIXTURE: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 224, 39, 255, 0, 186, 93, 0, 57, 157, 10, 140, 60, 97, 126, 132, 97, 228, 221, 108,
        166, 0, 142, 88, 233, 68, 191, 157, 70, 77, 237, 181, 225, 157, 167, 72, 14, 112, 46, 84,
        154, 120, 114, 204, 59, 206, 46, 100, 193, 0, 59, 183, 196, 204, 201, 207, 13, 132, 109,
        102, 234, 151, 163, 215, 10, 163, 30, 130, 200, 121, 214, 37, 102, 48, 20, 253, 158, 14,
        88, 47, 69, 9, 184, 169, 5, 208, 165, 164, 73, 71, 160, 78, 185, 1, 4, 67, 216, 34, 90,
        108, 191, 62, 41, 164, 51, 90, 236, 0, 193, 0, 172, 13, 128, 252, 251, 20, 217, 84, 58,
        208, 100, 42, 83, 183, 214, 246, 221, 1, 162, 42, 120, 182, 251, 42, 141, 84, 255, 85, 5,
        67, 5, 169, 30, 226, 89, 155, 199, 164, 226, 67, 175, 225, 215, 150, 227, 143, 29, 47, 141,
        222, 204, 255, 18, 187, 60, 193, 210, 189, 111, 120, 253, 196, 228, 70, 183, 137, 229, 195,
        253, 165, 70, 241, 227, 158, 35, 208, 250, 159, 32, 154, 188, 22, 58, 0, 0, 0, 0, 168, 217,
        53, 107, 29, 24, 192, 138, 0, 1, 214, 1, 128, 80, 0, 0, 212, 154, 183, 187, 177, 196, 103,
        251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];
    const XZ_CONTROL_FIXTURE_SHA: &str =
        "9ea635db5e197f02b85f57a9d5ea602213ae17f1ed7e7f570898d4553f9e788a";
    const XZ_CONTROL_FIXTURE_SIZE: u64 = 252;
    const XZ_CONTROL_INSTALLED_BYTES: u64 = 64;
    const XZ_CONTROL_030_FIXTURE: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 224, 39, 255, 0, 186, 93, 0, 57, 157, 10, 140, 60, 97, 126, 132, 97, 228, 221, 108,
        166, 0, 142, 88, 233, 68, 191, 157, 70, 77, 237, 181, 225, 157, 167, 72, 14, 112, 46, 84,
        154, 120, 114, 204, 59, 206, 46, 100, 193, 0, 59, 183, 196, 204, 201, 207, 13, 132, 109,
        102, 234, 151, 163, 215, 10, 163, 30, 130, 200, 121, 214, 37, 102, 48, 20, 253, 158, 14,
        88, 47, 69, 9, 184, 169, 5, 208, 165, 164, 73, 71, 160, 78, 185, 1, 4, 67, 216, 88, 112,
        34, 25, 210, 197, 160, 66, 178, 124, 174, 145, 39, 162, 124, 56, 26, 239, 157, 89, 228,
        107, 0, 57, 138, 70, 209, 50, 84, 237, 109, 107, 214, 44, 150, 143, 169, 222, 182, 199,
        181, 166, 42, 121, 243, 97, 76, 253, 1, 224, 82, 249, 85, 22, 71, 90, 161, 194, 192, 85,
        197, 102, 94, 208, 143, 164, 218, 223, 224, 198, 125, 110, 104, 23, 11, 14, 151, 68, 149,
        49, 45, 134, 220, 156, 92, 138, 217, 162, 1, 22, 116, 241, 39, 195, 176, 156, 0, 0, 0, 0,
        81, 123, 222, 188, 64, 121, 238, 20, 0, 1, 214, 1, 128, 80, 0, 0, 212, 154, 183, 187, 177,
        196, 103, 251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];
    const XZ_CONTROL_030_FIXTURE_SHA: &str =
        "e97b9cb57b93b10363205f272820960897df8f80ec93f6d7b1a5333307ee9871";
    const XZ_CONTROL_030_FIXTURE_SIZE: u64 = 252;
    const XZ_CONTROL_030_INSTALLED_BYTES: u64 = 64;
    const XZ_EVIL_FIXTURE: &[u8] = &[
        253, 55, 122, 88, 90, 0, 0, 4, 230, 214, 180, 70, 2, 0, 33, 1, 22, 0, 0, 0, 116, 47, 229,
        163, 224, 39, 255, 0, 174, 93, 0, 57, 157, 10, 140, 60, 97, 126, 132, 97, 228, 221, 108,
        166, 0, 142, 88, 233, 68, 191, 157, 70, 77, 237, 181, 225, 157, 167, 72, 14, 112, 46, 84,
        154, 120, 114, 204, 59, 206, 46, 100, 193, 0, 59, 183, 196, 204, 201, 207, 13, 132, 109,
        102, 234, 151, 163, 215, 10, 163, 30, 130, 200, 121, 214, 37, 102, 48, 20, 253, 158, 14,
        88, 47, 69, 9, 184, 169, 5, 208, 165, 164, 73, 71, 160, 78, 185, 1, 4, 67, 216, 34, 90,
        108, 191, 62, 41, 164, 51, 90, 235, 252, 54, 228, 89, 166, 83, 175, 54, 21, 136, 129, 16,
        172, 103, 184, 121, 29, 123, 218, 58, 26, 94, 104, 115, 138, 55, 10, 194, 92, 100, 105,
        104, 58, 5, 14, 179, 33, 118, 192, 193, 116, 88, 98, 50, 174, 195, 189, 145, 206, 61, 180,
        169, 117, 7, 170, 101, 173, 240, 47, 103, 201, 58, 37, 114, 226, 27, 213, 29, 77, 53, 213,
        143, 254, 172, 0, 0, 0, 0, 207, 177, 249, 10, 244, 54, 247, 85, 0, 1, 202, 1, 128, 80, 0,
        0, 52, 88, 163, 207, 177, 196, 103, 251, 2, 0, 0, 0, 0, 4, 89, 90,
    ];
    const XZ_EVIL_FIXTURE_SHA: &str =
        "ba5826ad98b127e822124719dac19645a77342d80a15514820f708b50be97535";
    const XZ_EVIL_FIXTURE_SIZE: u64 = 240;
    const XZ_EVIL_INSTALLED_BYTES: u64 = 50;
    // ctypes decode ret 0 inpos 252 of 252 outpos 10240 len tar 10240 match True

    /// gzip wrapper around raw DEFLATE stored blocks (level 0); used to test
    /// the gzip header/trailer handling with our own archive content.
    fn make_gzip_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff];
        if data.is_empty() {
            out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
        } else {
            let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
            for (index, chunk) in chunks.iter().enumerate() {
                out.push(u8::from(index + 1 == chunks.len()));
                let length = chunk.len() as u16;
                out.extend_from_slice(&length.to_le_bytes());
                out.extend_from_slice(&(!length).to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }
        out.extend_from_slice(&crc32(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn manifest_bytes(
        id: &str,
        version: &str,
        platform: &str,
        backend: &str,
        files: &[(&str, &[u8], bool)],
    ) -> Vec<u8> {
        let mut entries = Vec::new();
        let mut entrypoint = String::new();
        for (path, bytes, executable) in files {
            entries.push(serde_json::json!({
                "path": path,
                "bytes": bytes.len(),
                "sha256": sha256_hex(bytes),
            }));
            if *executable && entrypoint.is_empty() {
                entrypoint = (*path).to_string();
            }
        }
        if entrypoint.is_empty() {
            entrypoint = files[0].0.to_string();
        }
        let manifest = serde_json::json!({
            "schema_version": 1,
            "id": id,
            "version": version,
            "platform": platform,
            "backend": backend,
            "entrypoint": entrypoint,
            "files": entries,
        });
        serde_json::to_vec_pretty(&manifest).unwrap()
    }

    fn write_package(
        dir: &Path,
        id: &str,
        version: &str,
        platform: &str,
        backend: &str,
        files: &[(&str, &[u8], bool)],
    ) -> String {
        fs::create_dir_all(dir).unwrap();
        for (path, bytes, executable) in files {
            let target = dir.join(path);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&target, bytes).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = if *executable { 0o755 } else { 0o644 };
                fs::set_permissions(&target, fs::Permissions::from_mode(mode)).unwrap();
            }
            #[cfg(not(unix))]
            let _ = executable;
        }
        let manifest = manifest_bytes(id, version, platform, backend, files);
        fs::write(dir.join(COMPONENT_MANIFEST_FILE), &manifest).unwrap();
        sha256_hex(&manifest)
    }

    fn staged_package(root: &Path, name: &str, version: &str) -> (PathBuf, String) {
        let dir = root.join(name);
        let engine = format!("#!/bin/sh\necho {version}\n");
        let files: [(&str, &[u8], bool); 2] = [
            ("engine", engine.as_bytes(), true),
            ("lib.txt", b"staged data", false),
        ];
        let sha = write_package(
            &dir,
            crate::legacy_compat::ENGINE_ID,
            version,
            "linux-x86_64",
            "cpu",
            &files,
        );
        (dir, sha)
    }

    fn staged_plan(dir: &Path) -> InstallPlan {
        InstallPlan::from_staged_directory("engine", crate::legacy_compat::ENGINE_ID, dir)
            .expect("staged plan")
    }

    fn archive_plan(
        source: InstallSource,
        format: &str,
        archive: &[u8],
        manifest_sha: &str,
        version: &str,
    ) -> InstallPlan {
        InstallPlan {
            component: "engine".to_string(),
            package_id: crate::legacy_compat::ENGINE_ID.to_string(),
            version: version.to_string(),
            platform: "linux-x86_64".to_string(),
            backend: "cpu".to_string(),
            variant: String::new(),
            format: format.to_string(),
            source,
            size: archive.len() as u64,
            sha256: sha256_hex(archive),
            manifest_sha256: manifest_sha.to_string(),
            installed_bytes: archive.len() as u64,
            build_id: String::new(),
            shape: String::new(),
            kind: ComponentKind::Engine,
            entry: String::new(),
        }
    }

    fn status_of(result: &[InstallStep], kind: InstallStepKind) -> StepStatus {
        result.iter().find(|step| step.kind == kind).unwrap().status
    }

    fn tar_header(name: &str, size: u64, mode: u32, typeflag: u8) -> [u8; 512] {
        let mut header = [0_u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        let mode_text = format!("{mode:07o}\0");
        header[100..100 + mode_text.len()].copy_from_slice(mode_text.as_bytes());
        let uid = b"0000000\0";
        header[108..116].copy_from_slice(uid);
        header[116..124].copy_from_slice(uid);
        let size_text = format!("{size:011o}\0");
        header[124..136].copy_from_slice(size_text.as_bytes());
        let mtime = b"00000000000\0";
        header[136..148].copy_from_slice(mtime);
        header[148..156].fill(b' ');
        header[156] = typeflag;
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let sum: u64 = header.iter().map(|&byte| u64::from(byte)).sum();
        let checksum = format!("{sum:06o}\0 ");
        header[148..156].copy_from_slice(checksum.as_bytes());
        header
    }

    fn make_tar(entries: &[(&str, &[u8], u32, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, data, mode, typeflag) in entries {
            let header = tar_header(name, data.len() as u64, *mode, *typeflag);
            out.extend_from_slice(&header);
            out.extend_from_slice(data);
            let padding = (512 - data.len() % 512) % 512;
            out.extend(std::iter::repeat_n(0_u8, padding));
        }
        out.extend_from_slice(&[0_u8; 1024]);
        out
    }

    fn crc32(bytes: &[u8]) -> u32 {
        crc32_update(0xFFFF_FFFF, bytes) ^ 0xFFFF_FFFF
    }

    fn make_zip(entries: &[(&str, &[u8])], method: u16) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let offset = out.len() as u32;
            let name_bytes = name.as_bytes();
            let crc = crc32(data);
            let size = data.len() as u32;
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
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
            central.extend_from_slice(&method.to_le_bytes());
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
            let mode: u32 = if name.ends_with('/') {
                0o040755
            } else if *name == "engine" {
                0o100755
            } else {
                0o100644
            };
            central.extend_from_slice(&(mode << 16).to_le_bytes());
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

    fn tar_asset(version: &str) -> (Vec<u8>, String) {
        let engine = format!("#!/bin/sh\necho {version}\n");
        let engine = engine.as_bytes();
        let files: [(&str, &[u8], bool); 2] =
            [("engine", engine, true), ("lib.txt", b"tar payload", false)];
        let manifest = manifest_bytes(
            crate::legacy_compat::ENGINE_ID,
            version,
            "linux-x86_64",
            "cpu",
            &files,
        );
        let manifest_sha = sha256_hex(&manifest);
        let entries: [(&str, &[u8], u32, u8); 3] = [
            ("engine", engine, 0o755, b'0'),
            ("lib.txt", b"tar payload", 0o644, b'0'),
            (COMPONENT_MANIFEST_FILE, manifest.as_slice(), 0o644, b'0'),
        ];
        (make_tar(&entries), manifest_sha)
    }

    struct TestServer {
        url: String,
        handle: tokio::task::JoinHandle<()>,
    }

    impl TestServer {
        async fn start(path: &str, body: Vec<u8>) -> Self {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let address = listener.local_addr().unwrap();
            let handle = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let body = body.clone();
                    tokio::spawn(async move {
                        let mut request = Vec::new();
                        let mut buffer = [0_u8; 4096];
                        loop {
                            let read = match stream.read(&mut buffer).await {
                                Ok(0) | Err(_) => break,
                                Ok(read) => read,
                            };
                            request.extend_from_slice(&buffer[..read]);
                            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                                break;
                            }
                        }
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes()).await;
                        let _ = stream.write_all(&body).await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
            Self {
                url: format!("http://{address}{path}"),
                handle,
            }
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    // ------------------------------------------------------------------ tests

    #[tokio::test]
    async fn staged_directory_install_activates_and_records_state() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, manifest_sha) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let plan = staged_plan(&dir);
        assert_eq!(plan.version, "0.1.0");
        assert_eq!(plan.manifest_sha256, manifest_sha);
        assert_eq!(plan.format, "dir");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert!(result.changed);
        assert!(!result.dry_run);
        let folder = result.active_folder.clone().unwrap();
        assert_eq!(folder, "0.1.0-linux-x86_64-cpu");
        let live = root.join("engine").join(&folder);
        assert!(live.join("engine").is_file());
        assert!(live.join(COMPONENT_MANIFEST_FILE).is_file());
        assert!(
            dir.join("engine").is_file(),
            "the staged source is copied, not moved"
        );

        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(folder.as_str()));
        assert_eq!(section.previous, None);
        assert_eq!(section.pinned, None);
        let record = section.versions.get(&folder).unwrap();
        assert_eq!(record.version, "0.1.0");
        assert_eq!(record.manifest_sha256, manifest_sha);
        assert_eq!(record.package_id, crate::legacy_compat::ENGINE_ID);
        assert_eq!(record.artifact_sha256, "");
        let history = state.history.last().unwrap();
        assert_eq!(history.action, "install");
        assert_eq!(history.from, None);
        assert_eq!(history.to.as_deref(), Some("0.1.0"));
        assert!(history.ok);

        assert!(!root.join(".updates").join("update.lock").exists());
        let kinds: Vec<_> = result.steps.iter().map(|step| step.kind).collect();
        assert_eq!(kinds, STEP_ORDER.to_vec());
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Prepare),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::VerifyArtifact),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::VerifyPackage),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Backup),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Activate),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Prune),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::RecordState),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Cleanup),
            StepStatus::Completed
        );
        let staging_entries: Vec<_> = fs::read_dir(root.join(".s")).unwrap().collect();
        assert!(
            staging_entries.is_empty(),
            "the staging folder is cleaned up"
        );
    }

    #[tokio::test]
    async fn second_version_keeps_previous_and_rollback_switches_back() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let sources = tmp.path().join("sources");
        let (dir1, _) = staged_package(&sources, "v010", "0.1.0");
        let (dir2, _) = staged_package(&sources, "v020", "0.2.0");
        let first = install(&ctx, &staged_plan(&dir1)).await.unwrap();
        let folder1 = first.active_folder.unwrap();
        let second = install(&ctx, &staged_plan(&dir2)).await.unwrap();
        let folder2 = second.active_folder.unwrap();
        assert_eq!(second.status, InstallStatus::Installed);
        assert_eq!(second.version, "0.2.0");
        assert_eq!(second.previous_version.as_deref(), Some("0.1.0"));
        assert!(root.join("engine").join(&folder1).is_dir());
        assert!(root.join("engine").join(&folder2).is_dir());
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(folder2.as_str()));
        assert_eq!(section.previous.as_deref(), Some(folder1.as_str()));
        assert_eq!(section.pinned, None);

        let dry = rollback(&ctx.clone().with_dry_run(true), "engine").unwrap();
        assert_eq!(dry.status, InstallStatus::DryRun);
        assert!(dry.dry_run);
        assert!(!dry.changed);
        assert_eq!(dry.version, "0.1.0");
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(
            state.component("engine").unwrap().active.as_deref(),
            Some(folder2.as_str()),
            "dry-run rollback changes nothing"
        );

        let rolled = rollback(&ctx, "engine").unwrap();
        assert_eq!(rolled.status, InstallStatus::RolledBack);
        assert_eq!(rolled.version, "0.1.0");
        assert_eq!(rolled.previous_version.as_deref(), Some("0.2.0"));
        assert_eq!(rolled.active_folder.as_deref(), Some(folder1.as_str()));
        assert_eq!(rolled.pinned.as_deref(), Some(folder1.as_str()));
        assert!(rolled.backup_dir.is_none());
        assert_eq!(
            status_of(&rolled.steps, InstallStepKind::VerifyPackage),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&rolled.steps, InstallStepKind::Activate),
            StepStatus::Skipped
        );
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(folder1.as_str()));
        assert_eq!(section.previous.as_deref(), Some(folder2.as_str()));
        assert_eq!(section.pinned.as_deref(), Some(folder1.as_str()));
        assert_eq!(state.history.last().unwrap().action, "rollback");
        assert!(
            root.join("engine").join(&folder2).is_dir(),
            "rollback leaves the newer folder in place"
        );
    }

    #[tokio::test]
    async fn installing_the_same_staged_package_again_is_up_to_date() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let plan = staged_plan(&dir);
        let first = install(&ctx, &plan).await.unwrap();
        let folder = first.active_folder.unwrap();
        let history_len = InstallerState::load(&ctx).unwrap().history.len();
        let second = install(&ctx, &plan).await.unwrap();
        assert_eq!(second.status, InstallStatus::UpToDate);
        assert!(!second.changed);
        assert_eq!(second.version, "0.1.0");
        assert_eq!(second.active_folder.as_deref(), Some(folder.as_str()));
        assert!(second.note.unwrap().contains("already installed"));
        assert!(second
            .steps
            .iter()
            .all(|step| step.status != StepStatus::Failed));
        assert_eq!(
            InstallerState::load(&ctx).unwrap().history.len(),
            history_len
        );
    }

    #[tokio::test]
    async fn tampered_staged_payload_is_refused_and_live_state_is_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let sources = tmp.path().join("sources");
        let (dir1, _) = staged_package(&sources, "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let first = install(&ctx, &staged_plan(&dir1)).await.unwrap();
        let active_before = first.active_folder.unwrap();

        let (dir2, _) = staged_package(&sources, "v020", "0.2.0");
        let plan2 = staged_plan(&dir2);
        fs::write(dir2.join("lib.txt"), b"STAGED DATA").unwrap();
        let error = install(&ctx, &plan2).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(
            matches!(error.kind, InstallErrorKind::Integrity(_)),
            "unexpected error kind: {:?}",
            error.kind
        );
        assert_eq!(
            status_of(&error.steps, InstallStepKind::VerifyPackage),
            StepStatus::Failed
        );
        assert!(!root.join("engine").join("0.2.0-linux-x86_64-cpu").exists());
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(active_before.as_str()));
        assert_eq!(section.versions.len(), 1);
        assert_eq!(section.previous, None);
        let staging_entries: Vec<_> = fs::read_dir(root.join(".s")).unwrap().collect();
        assert!(staging_entries.is_empty());
    }

    #[tokio::test]
    async fn manifest_not_named_by_the_plan_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let mut plan = staged_plan(&dir);
        plan.manifest_sha256 = sha256_hex(b"another manifest");
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(matches!(error.kind, InstallErrorKind::Verification(_)));
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn package_identity_mismatch_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let mut plan = staged_plan(&dir);
        plan.version = "9.9.9".to_string();
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        match error.kind {
            InstallErrorKind::Mismatch {
                field,
                expected,
                actual,
            } => {
                assert_eq!(field, "version");
                assert_eq!(expected, "9.9.9");
                assert_eq!(actual, "0.1.0");
            }
            other => panic!("unexpected error kind: {other:?}"),
        }
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn downgrade_is_a_noop_unless_forced() {
        let tmp = tempfile::tempdir().unwrap();
        let sources = tmp.path().join("sources");
        let (dir1, _) = staged_package(&sources, "v010", "0.1.0");
        let (dir2, _) = staged_package(&sources, "v020", "0.2.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        install(&ctx, &staged_plan(&dir2)).await.unwrap();
        let skipped = install(&ctx, &staged_plan(&dir1)).await.unwrap();
        assert_eq!(skipped.status, InstallStatus::UpToDate);
        assert!(!skipped.changed);
        assert_eq!(skipped.version, "0.2.0");
        assert!(skipped.note.unwrap().contains("newer"));
        assert!(!root.join("engine").join("0.1.0-linux-x86_64-cpu").exists());

        let forced_ctx = ctx.clone().with_force(true);
        let forced = install(&forced_ctx, &staged_plan(&dir1)).await.unwrap();
        assert_eq!(forced.status, InstallStatus::Installed);
        assert_eq!(forced.version, "0.1.0");
        assert_eq!(forced.previous_version.as_deref(), Some("0.2.0"));
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(
            state.component("engine").unwrap().active.as_deref(),
            Some("0.1.0-linux-x86_64-cpu")
        );
    }

    #[tokio::test]
    async fn dry_run_creates_nothing_and_reports_planned_steps() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root).with_dry_run(true);
        let result = install(&ctx, &staged_plan(&dir)).await.unwrap();
        assert_eq!(result.status, InstallStatus::DryRun);
        assert!(result.dry_run);
        assert!(!result.changed);
        assert_eq!(result.version, "0.1.0");
        assert!(!root.exists(), "a dry run creates no folders at all");
        assert!(dir.join("engine").is_file());
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Prepare),
            StepStatus::Planned
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Planned
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::VerifyPackage),
            StepStatus::Planned
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Activate),
            StepStatus::Planned
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::RecordState),
            StepStatus::Planned
        );

        // A dry run still notices a tampered staged payload, still without writing.
        let (bad_dir, _) = staged_package(&tmp.path().join("sources"), "v020", "0.2.0");
        let bad_plan = staged_plan(&bad_dir);
        fs::write(bad_dir.join("lib.txt"), b"TAMPERED XX").unwrap();
        let error = install(&ctx, &bad_plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(matches!(error.kind, InstallErrorKind::Integrity(_)));
        assert!(!root.exists());
    }

    async fn install_tar_fixture(
        tmp: &tempfile::TempDir,
    ) -> (InstallPlan, PathBuf, InstallContext, String) {
        let (archive, manifest_sha) = tar_asset("0.3.0");
        let archive_path = tmp.path().join("engine-0.3.0.tar");
        fs::write(&archive_path, &archive).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "tar",
            &archive,
            &manifest_sha,
            "0.3.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        (plan, archive_path, ctx, manifest_sha)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn plain_tar_archive_is_verified_unpacked_and_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let (plan, archive_path, ctx, _) = install_tar_fixture(&tmp).await;
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Skipped
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::VerifyArtifact),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Completed
        );
        let live = ctx.live_dir("engine").join("0.3.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"tar payload");
        let mode = fs::metadata(live.join("engine"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(mode & 0o111, 0, "the tar mode keeps the executable bit");
        assert!(
            archive_path.is_file(),
            "a local archive is left where it is"
        );
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(
            state
                .component("engine")
                .unwrap()
                .versions
                .get("0.3.0-linux-x86_64-cpu")
                .unwrap()
                .artifact_sha256,
            plan.sha256
        );
        let staging_entries: Vec<_> = fs::read_dir(ctx.staging_root()).unwrap().collect();
        assert!(staging_entries.is_empty());
    }

    #[tokio::test]
    async fn tar_member_outside_the_destination_is_refused_before_writing() {
        let tmp = tempfile::tempdir().unwrap();
        let manifest = manifest_bytes(
            crate::legacy_compat::ENGINE_ID,
            "0.3.0",
            "linux-x86_64",
            "cpu",
            &[("engine", b"x", true)],
        );
        let manifest_sha = sha256_hex(&manifest);
        let archive = make_tar(&[("../escape.txt", b"evil", 0o644, b'0')]);
        let plan = archive_plan(
            InstallSource::LocalArchive {
                path: tmp.path().join("evil.tar"),
            },
            "tar",
            &archive,
            &manifest_sha,
            "0.3.0",
        );
        fs::write(tmp.path().join("evil.tar"), &archive).unwrap();
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(matches!(error.kind, InstallErrorKind::UnsafeArchive(_)));
        assert!(!tmp.path().join("escape.txt").exists());
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn tar_with_a_link_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let manifest = manifest_bytes(
            crate::legacy_compat::ENGINE_ID,
            "0.3.0",
            "linux-x86_64",
            "cpu",
            &[("engine", b"x", true)],
        );
        let manifest_sha = sha256_hex(&manifest);
        let archive = make_tar(&[("link", b"", 0o777, b'2')]);
        let archive_path = tmp.path().join("link.tar");
        fs::write(&archive_path, &archive).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive { path: archive_path },
            "tar",
            &archive,
            &manifest_sha,
            "0.3.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        match error.kind {
            InstallErrorKind::UnsafeArchive(message) => assert!(message.contains("symlink")),
            other => panic!("unexpected error kind: {other:?}"),
        }
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn tar_larger_than_the_declared_package_size_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut plan, archive_path, ctx, _) = install_tar_fixture(&tmp).await;
        plan.installed_bytes = 10;
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(matches!(error.kind, InstallErrorKind::Verification(_)));
        assert!(!ctx.live_dir("engine").exists());
        assert!(archive_path.is_file());
    }

    #[tokio::test]
    async fn archive_hash_mismatch_is_refused_at_verify_artifact() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut plan, _, ctx, _) = install_tar_fixture(&tmp).await;
        plan.sha256 = sha256_hex(b"different bytes");
        plan.size = fs::metadata(match &plan.source {
            InstallSource::LocalArchive { path } => path,
            _ => unreachable!(),
        })
        .unwrap()
        .len();
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyArtifact));
        assert!(matches!(error.kind, InstallErrorKind::Verification(_)));
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn tar_xz_requires_liblzma_and_refuses_garbage_before_activation() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = b"pretend xz bytes";
        let archive_path = tmp.path().join("engine.tar.xz");
        fs::write(&archive_path, archive).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive { path: archive_path },
            "tar.xz",
            archive,
            &sha256_hex(b"manifest"),
            "0.3.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        if xz_runtime::available() {
            assert!(
                matches!(
                    error.kind,
                    InstallErrorKind::UnsafeArchive(_) | InstallErrorKind::Verification(_)
                ),
                "unexpected error kind: {:?}",
                error.kind
            );
            assert!(!ctx.live_dir("engine").exists());
        } else {
            assert!(matches!(
                error.kind,
                InstallErrorKind::UnsupportedArchive(_)
            ));
            assert!(!ctx.components_root.exists());
        }
    }

    fn xz_control_plan(
        path: &Path,
        archive: &[u8],
        manifest_sha: &str,
        version: &str,
    ) -> InstallPlan {
        InstallPlan {
            component: "control".to_string(),
            package_id: crate::legacy_compat::CONTROL_ID.to_string(),
            version: version.to_string(),
            platform: "linux-x86_64".to_string(),
            backend: String::new(),
            variant: String::new(),
            format: "tar.xz".to_string(),
            source: InstallSource::LocalArchive {
                path: path.to_path_buf(),
            },
            size: archive.len() as u64,
            sha256: sha256_hex(archive),
            manifest_sha256: manifest_sha.to_string(),
            installed_bytes: archive.len() as u64,
            build_id: String::new(),
            shape: String::new(),
            kind: ComponentKind::Control,
            entry: crate::legacy_compat::CONTROL_ENTRY.to_string(),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tar_xz_control_component_installs_and_rolls_back_with_liblzma() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let archive2 = tmp.path().join("control-0.2.0.tar.xz");
        fs::write(&archive2, XZ_CONTROL_FIXTURE).unwrap();
        assert_eq!(sha256_hex(XZ_CONTROL_FIXTURE), XZ_CONTROL_FIXTURE_SHA);
        assert_eq!(XZ_CONTROL_FIXTURE.len() as u64, XZ_CONTROL_FIXTURE_SIZE);
        let mut plan2 = xz_control_plan(&archive2, XZ_CONTROL_FIXTURE, "", "0.2.0");
        plan2.installed_bytes = XZ_CONTROL_INSTALLED_BYTES;

        if !xz_runtime::available() {
            let error = install(&ctx, &plan2).await.unwrap_err();
            assert_eq!(error.step, Some(InstallStepKind::Unpack));
            assert!(matches!(
                error.kind,
                InstallErrorKind::UnsupportedArchive(_)
            ));
            assert!(!root.exists());
            return;
        }

        // A dry run preflights the xz stream without creating the install tree.
        let dry = install(&ctx.clone().with_dry_run(true), &plan2)
            .await
            .unwrap();
        assert_eq!(dry.status, InstallStatus::DryRun);
        assert!(!root.exists());

        let first = install(&ctx, &plan2).await.unwrap();
        assert_eq!(first.status, InstallStatus::Installed);
        assert_eq!(first.active_folder.as_deref(), Some("0.2.0-linux-x86_64"));
        let live2 = ctx.live_dir("control").join("0.2.0-linux-x86_64");
        assert_eq!(
            fs::read_to_string(live2.join(crate::legacy_compat::CONTROL_ENTRY)).unwrap(),
            "#!/usr/bin/env python3\nprint('control 0.2.0')\n"
        );
        assert_eq!(
            fs::read_to_string(live2.join("pkg/util.py")).unwrap(),
            "VERSION = '0.2.0'\n"
        );
        assert_ne!(
            fs::metadata(live2.join(crate::legacy_compat::CONTROL_ENTRY))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        assert!(!live2.join(COMPONENT_MANIFEST_FILE).exists());

        let archive3 = tmp.path().join("control-0.3.0.tar.xz");
        fs::write(&archive3, XZ_CONTROL_030_FIXTURE).unwrap();
        assert_eq!(
            sha256_hex(XZ_CONTROL_030_FIXTURE),
            XZ_CONTROL_030_FIXTURE_SHA
        );
        assert_eq!(
            XZ_CONTROL_030_FIXTURE.len() as u64,
            XZ_CONTROL_030_FIXTURE_SIZE
        );
        let mut plan3 = xz_control_plan(&archive3, XZ_CONTROL_030_FIXTURE, "", "0.3.0");
        plan3.installed_bytes = XZ_CONTROL_030_INSTALLED_BYTES;
        let second = install(&ctx, &plan3).await.unwrap();
        assert_eq!(second.active_folder.as_deref(), Some("0.3.0-linux-x86_64"));
        assert_eq!(second.previous_version.as_deref(), Some("0.2.0"));

        let rolled = rollback(&ctx, "control").unwrap();
        assert_eq!(rolled.status, InstallStatus::RolledBack);
        assert_eq!(rolled.version, "0.2.0");
        assert_eq!(rolled.active_folder.as_deref(), Some("0.2.0-linux-x86_64"));
        assert_eq!(rolled.previous_version.as_deref(), Some("0.3.0"));
        assert_eq!(rolled.pinned.as_deref(), Some("0.2.0-linux-x86_64"));
        let state = InstallerState::load(&ctx).unwrap();
        let record = state
            .component("control")
            .unwrap()
            .versions
            .get("0.2.0-linux-x86_64")
            .unwrap();
        assert_eq!(record.kind, ComponentKind::Control);
        assert_eq!(record.package_id, crate::legacy_compat::CONTROL_ID);
        assert_eq!(record.entry, crate::legacy_compat::CONTROL_ENTRY);
        assert_eq!(record.artifact_sha256, XZ_CONTROL_FIXTURE_SHA);
        assert_eq!(record.payload_sha256.len(), 64);
    }

    #[tokio::test]
    async fn tar_xz_with_an_unsafe_member_is_refused_after_decompression() {
        if !xz_runtime::available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("evil.tar.xz");
        fs::write(&archive_path, XZ_EVIL_FIXTURE).unwrap();
        assert_eq!(sha256_hex(XZ_EVIL_FIXTURE), XZ_EVIL_FIXTURE_SHA);
        assert_eq!(XZ_EVIL_FIXTURE.len() as u64, XZ_EVIL_FIXTURE_SIZE);
        let mut plan = xz_control_plan(&archive_path, XZ_EVIL_FIXTURE, "", "0.2.0");
        plan.installed_bytes = XZ_EVIL_INSTALLED_BYTES;
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(
            matches!(error.kind, InstallErrorKind::UnsafeArchive(_)),
            "{:?}",
            error.kind
        );
        assert!(!ctx.live_dir("control").exists());
        assert!(!tmp.path().join("escape.txt").exists());
        assert!(!ctx.components_root.join("escape.txt").exists());
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn corrupt_tar_xz_is_refused_at_unpack() {
        if !xz_runtime::available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let mut corrupt = XZ_CONTROL_FIXTURE.to_vec();
        corrupt[30] ^= 0xff;
        let archive_path = tmp.path().join("corrupt.tar.xz");
        fs::write(&archive_path, &corrupt).unwrap();
        let mut plan = xz_control_plan(&archive_path, &corrupt, "", "0.2.0");
        plan.installed_bytes = XZ_CONTROL_INSTALLED_BYTES;
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(
            matches!(
                error.kind,
                InstallErrorKind::UnsafeArchive(_) | InstallErrorKind::Verification(_)
            ),
            "{:?}",
            error.kind
        );
        assert!(!ctx.live_dir("control").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tar_gz_with_stored_deflate_blocks_installs() {
        let tmp = tempfile::tempdir().unwrap();
        let (tar, manifest_sha) = tar_asset("0.8.0");
        let gzip = make_gzip_stored(&tar);
        let archive_path = tmp.path().join("engine-0.8.0.tar.gz");
        fs::write(&archive_path, &gzip).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "tar.gz",
            &gzip,
            &manifest_sha,
            "0.8.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Completed
        );
        let live = ctx.live_dir("engine").join("0.8.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"tar payload");
        assert_ne!(
            fs::metadata(live.join("engine"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        assert!(archive_path.is_file());
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn deflated_tar_gz_fixture_installs_and_verifies() {
        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("engine-0.6.0.tar.gz");
        fs::write(&archive_path, TAR_GZ_FIXTURE).unwrap();
        let mut plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "tar.gz",
            TAR_GZ_FIXTURE,
            TAR_GZ_MANIFEST_SHA,
            "0.6.0",
        );
        plan.installed_bytes = TAR_GZ_INSTALLED_BYTES;
        assert_eq!(plan.sha256, TAR_GZ_FIXTURE_SHA);
        assert_eq!(plan.size, TAR_GZ_FIXTURE_SIZE);
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            result.active_folder.as_deref(),
            Some("0.6.0-linux-x86_64-cpu")
        );
        let live = ctx.live_dir("engine").join("0.6.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"gzip payload");
        assert_eq!(
            fs::read_to_string(live.join("engine")).unwrap(),
            "#!/bin/sh\necho gzip-0.6.0\n"
        );
        assert_ne!(
            fs::metadata(live.join("engine"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        let record = InstallerState::load(&ctx)
            .unwrap()
            .component("engine")
            .unwrap()
            .versions
            .get("0.6.0-linux-x86_64-cpu")
            .unwrap()
            .clone();
        assert_eq!(record.manifest_sha256, TAR_GZ_MANIFEST_SHA);
        assert_eq!(record.artifact_sha256, TAR_GZ_FIXTURE_SHA);
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
        assert!(archive_path.is_file());
    }

    #[tokio::test]
    async fn tar_gz_with_a_corrupt_crc_trailer_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let mut corrupt = TAR_GZ_FIXTURE.to_vec();
        let crc_at = corrupt.len() - 8;
        corrupt[crc_at] ^= 0xff;
        let archive_path = tmp.path().join("corrupt.tar.gz");
        fs::write(&archive_path, &corrupt).unwrap();
        let mut plan = archive_plan(
            InstallSource::LocalArchive { path: archive_path },
            "tar.gz",
            &corrupt,
            TAR_GZ_MANIFEST_SHA,
            "0.6.0",
        );
        plan.installed_bytes = TAR_GZ_INSTALLED_BYTES;
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        match error.kind {
            InstallErrorKind::Verification(message) => {
                assert!(message.contains("CRC-32"), "unexpected message: {message}")
            }
            other => panic!("unexpected error kind: {other:?}"),
        }
        assert!(!ctx.live_dir("engine").exists());
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
    }

    #[test]
    fn deflate_decoder_matches_zlib_vectors() {
        fn inflate_all(compressed: &[u8], limit: u64) -> Result<Vec<u8>, InstallErrorKind> {
            let mut bits = BitReader::new(compressed);
            let mut output = Vec::new();
            let produced = inflate_stream(&mut bits, &mut output, limit, Path::new("<test>"))?;
            assert_eq!(produced as usize, output.len());
            bits.align_to_byte();
            Ok(output)
        }
        assert_eq!(
            inflate_all(DEFLATE_STORED, 1024).unwrap(),
            DEFLATE_STORED_PLAIN
        );
        assert_eq!(
            inflate_all(DEFLATE_FIXED, 1024).unwrap(),
            DEFLATE_FIXED_PLAIN
        );
        let dynamic = inflate_all(DEFLATE_DYNAMIC, 1 << 20).unwrap();
        assert_eq!(dynamic.len(), DEFLATE_DYNAMIC_PLAIN_LEN);
        assert_eq!(sha256_hex(&dynamic), DEFLATE_DYNAMIC_PLAIN_SHA);
        let limited = inflate_all(DEFLATE_FIXED, 10).unwrap_err();
        assert!(matches!(limited, InstallErrorKind::Verification(_)));
        let truncated = inflate_all(&DEFLATE_FIXED[..DEFLATE_FIXED.len() / 2], 1024).unwrap_err();
        assert!(matches!(truncated, InstallErrorKind::UnsafeArchive(_)));
    }

    fn zip_asset(version: &str) -> (Vec<u8>, String) {
        let engine = format!("#!/bin/sh\necho {version}\n");
        let engine = engine.as_bytes();
        let files: [(&str, &[u8], bool); 2] =
            [("engine", engine, true), ("lib.txt", b"zip payload", false)];
        let manifest = manifest_bytes(
            crate::legacy_compat::ENGINE_ID,
            version,
            "linux-x86_64",
            "cpu",
            &files,
        );
        let manifest_sha = sha256_hex(&manifest);
        let entries: [(&str, &[u8]); 3] = [
            ("engine", engine),
            ("lib.txt", b"zip payload"),
            (COMPONENT_MANIFEST_FILE, manifest.as_slice()),
        ];
        (make_zip(&entries, 0), manifest_sha)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stored_zip_archive_is_unpacked_and_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let (archive, manifest_sha) = zip_asset("0.4.0");
        let archive_path = tmp.path().join("engine-0.4.0.zip");
        fs::write(&archive_path, &archive).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "zip",
            &archive,
            &manifest_sha,
            "0.4.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        let live = ctx.live_dir("engine").join("0.4.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"zip payload");
        let mode = fs::metadata(live.join("engine"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(mode & 0o111, 0, "unix mode bits from the zip are kept");
        assert!(archive_path.is_file());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn deflated_zip_fixture_installs_and_verifies() {
        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("engine-0.7.0.zip");
        fs::write(&archive_path, ZIP_DEFLATED_FIXTURE).unwrap();
        let mut plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "zip",
            ZIP_DEFLATED_FIXTURE,
            ZIP_DEFLATED_MANIFEST_SHA,
            "0.7.0",
        );
        plan.installed_bytes = ZIP_DEFLATED_INSTALLED_BYTES;
        assert_eq!(plan.sha256, ZIP_DEFLATED_FIXTURE_SHA);
        assert_eq!(plan.size, ZIP_DEFLATED_FIXTURE_SIZE);
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        let live = ctx.live_dir("engine").join("0.7.0-linux-x86_64-cpu");
        assert_eq!(
            fs::read(live.join("lib.txt")).unwrap(),
            b"zip deflated payload"
        );
        assert_eq!(
            fs::read_to_string(live.join("engine")).unwrap(),
            "#!/bin/sh\necho zip-0.7.0\n"
        );
        assert_ne!(
            fs::metadata(live.join("engine"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        let record = InstallerState::load(&ctx)
            .unwrap()
            .component("engine")
            .unwrap()
            .versions
            .get("0.7.0-linux-x86_64-cpu")
            .unwrap()
            .clone();
        assert_eq!(record.manifest_sha256, ZIP_DEFLATED_MANIFEST_SHA);
        assert_eq!(record.artifact_sha256, ZIP_DEFLATED_FIXTURE_SHA);
        assert!(archive_path.is_file());
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn zip_with_a_corrupt_deflated_member_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let mut corrupt = ZIP_DEFLATED_FIXTURE.to_vec();
        // The first local entry ("engine") starts its deflated data at 30 + 6.
        corrupt[40] ^= 0xff;
        let archive_path = tmp.path().join("corrupt.zip");
        fs::write(&archive_path, &corrupt).unwrap();
        let mut plan = archive_plan(
            InstallSource::LocalArchive { path: archive_path },
            "zip",
            &corrupt,
            ZIP_DEFLATED_MANIFEST_SHA,
            "0.7.0",
        );
        plan.installed_bytes = ZIP_DEFLATED_INSTALLED_BYTES;
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(
            matches!(
                error.kind,
                InstallErrorKind::UnsafeArchive(_) | InstallErrorKind::Verification(_)
            ),
            "unexpected error kind: {:?}",
            error.kind
        );
        assert!(!ctx.live_dir("engine").exists());
        assert!(fs::read_dir(ctx.staging_root()).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn zip_member_outside_the_destination_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = make_zip(&[("../escape.txt", b"evil")], 0);
        let archive_path = tmp.path().join("evil.zip");
        fs::write(&archive_path, &archive).unwrap();
        let plan = archive_plan(
            InstallSource::LocalArchive { path: archive_path },
            "zip",
            &archive,
            &sha256_hex(b"manifest"),
            "0.4.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(matches!(error.kind, InstallErrorKind::UnsafeArchive(_)));
        assert!(!tmp.path().join("escape.txt").exists());
        assert!(!ctx.live_dir("engine").exists());
    }

    #[tokio::test]
    async fn pin_unpin_and_the_next_install_clears_the_pin_and_prunes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let sources = tmp.path().join("sources");
        let (dir1, _) = staged_package(&sources, "v010", "0.1.0");
        let (dir2, _) = staged_package(&sources, "v020", "0.2.0");
        let (dir3, _) = staged_package(&sources, "v030", "0.3.0");
        let folder1 = install(&ctx, &staged_plan(&dir1))
            .await
            .unwrap()
            .active_folder
            .unwrap();
        let folder2 = install(&ctx, &staged_plan(&dir2))
            .await
            .unwrap()
            .active_folder
            .unwrap();

        let pinned = pin(&ctx, "engine", &folder1).unwrap();
        assert_eq!(pinned.status, InstallStatus::Pinned);
        assert_eq!(pinned.pinned.as_deref(), Some(folder1.as_str()));
        assert_eq!(pinned.active_folder.as_deref(), Some(folder2.as_str()));
        assert!(pinned.changed);
        let again = pin(&ctx, "engine", &folder1).unwrap();
        assert!(!again.changed);
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(
            state.component("engine").unwrap().pinned.as_deref(),
            Some(folder1.as_str())
        );

        let dry_pin = pin(&ctx.clone().with_dry_run(true), "engine", &folder2).unwrap();
        assert_eq!(dry_pin.status, InstallStatus::DryRun);
        assert_eq!(
            InstallerState::load(&ctx)
                .unwrap()
                .component("engine")
                .unwrap()
                .pinned
                .as_deref(),
            Some(folder1.as_str()),
            "a dry-run pin writes nothing"
        );

        let unpinned = unpin(&ctx, "engine").unwrap();
        assert_eq!(unpinned.status, InstallStatus::Unpinned);
        assert_eq!(unpinned.pinned, None);
        assert!(unpinned.changed);
        let no_pin = unpin(&ctx, "engine").unwrap();
        assert!(!no_pin.changed);
        assert!(no_pin.note.unwrap().contains("no version was pinned"));

        let bad = pin(&ctx, "engine", "../escape").unwrap_err();
        assert!(matches!(bad.kind, InstallErrorKind::InvalidPlan(_)));
        assert_eq!(bad.step, None);
        let missing = pin(&ctx, "engine", "9.9.9-linux-x86_64-cpu").unwrap_err();
        assert!(matches!(missing.kind, InstallErrorKind::InvalidRequest(_)));
        assert_eq!(missing.step, Some(InstallStepKind::VerifyPackage));

        // Pin, then install a third version: the pin is cleared and the pinned
        // old folder is pruned to the backup folder (active + previous are kept).
        pin(&ctx, "engine", &folder1).unwrap();
        let third = install(&ctx, &staged_plan(&dir3)).await.unwrap();
        let folder3 = third.active_folder.unwrap();
        assert_eq!(third.previous_version.as_deref(), Some("0.2.0"));
        assert_eq!(third.pinned, None);
        assert!(third.backup_dir.is_some());
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(folder3.as_str()));
        assert_eq!(section.previous.as_deref(), Some(folder2.as_str()));
        assert_eq!(section.pinned, None);
        assert_eq!(section.versions.len(), 2);
        assert!(!section.versions.contains_key(&folder1));
        assert!(!root.join("engine").join(&folder1).exists());
        assert!(root.join("engine").join(&folder2).is_dir());
        assert!(root.join("engine").join(&folder3).is_dir());
        let backups: Vec<_> = fs::read_dir(ctx.backup_dir_for("engine"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(backups.len(), 1);
        assert!(backups[0].starts_with(&folder1));
    }

    #[tokio::test]
    async fn damaged_installed_copy_is_backed_up_and_replaced() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let plan = staged_plan(&dir);
        let folder = install(&ctx, &plan).await.unwrap().active_folder.unwrap();
        let live = root.join("engine").join(&folder);
        fs::write(live.join("lib.txt"), b"BROKEN DATA").unwrap();

        let repaired = install(&ctx, &plan).await.unwrap();
        assert_eq!(repaired.status, InstallStatus::Installed);
        assert!(repaired.changed);
        assert_eq!(repaired.active_folder.as_deref(), Some(folder.as_str()));
        assert!(repaired.backup_dir.is_some());
        assert_eq!(
            status_of(&repaired.steps, InstallStepKind::Backup),
            StepStatus::Completed
        );
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"staged data");
        let backups: Vec<_> = fs::read_dir(ctx.backup_dir_for("engine"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(
            fs::read(backups[0].join("lib.txt")).unwrap(),
            b"BROKEN DATA",
            "the damaged copy is kept in the backup folder"
        );
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("engine").unwrap();
        assert_eq!(section.active.as_deref(), Some(folder.as_str()));
        assert_eq!(section.versions.len(), 1);
    }

    #[tokio::test]
    async fn a_held_lock_makes_the_install_busy_and_changes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let plan = staged_plan(&dir);
        fs::create_dir_all(root.join(".updates")).unwrap();
        fs::write(root.join(".updates").join("update.lock"), "busy").unwrap();
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Prepare));
        assert!(matches!(error.kind, InstallErrorKind::Busy(_)));
        assert!(!ctx.live_dir("engine").exists());
        assert!(!ctx.staging_root().exists());
        assert_eq!(
            status_of(&error.steps, InstallStepKind::Prepare),
            StepStatus::Failed
        );

        fs::remove_file(root.join(".updates").join("update.lock")).unwrap();
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert!(!root.join(".updates").join("update.lock").exists());
    }

    #[tokio::test]
    async fn damaged_state_file_reads_as_empty_and_the_install_still_works() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        fs::create_dir_all(root.join(".updates")).unwrap();
        fs::write(root.join(".updates").join("state.json"), b"not json").unwrap();
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(state, InstallerState::default());
        let result = install(&ctx, &staged_plan(&dir)).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(ctx.state_path()).unwrap()).unwrap();
        assert_eq!(saved["schema_version"], 1);
        assert_eq!(
            saved["components"]["engine"]["active"],
            "0.1.0-linux-x86_64-cpu"
        );
    }

    #[tokio::test]
    async fn rollback_without_a_previous_version_is_refused_and_changes_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        install(&ctx, &staged_plan(&dir)).await.unwrap();
        let before = fs::read(ctx.state_path()).unwrap();
        let error = rollback(&ctx, "engine").unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(matches!(
            error.kind,
            InstallErrorKind::RollbackUnavailable(_)
        ));
        assert_eq!(fs::read(ctx.state_path()).unwrap(), before);
    }

    #[tokio::test]
    async fn feed_asset_downloads_through_the_queue_and_is_cleaned_up() {
        let tmp = tempfile::tempdir().unwrap();
        let (archive, manifest_sha) = tar_asset("0.5.0");
        let server = TestServer::start("/engine.tar", archive.clone()).await;
        let plan = archive_plan(
            InstallSource::Feed {
                url: server.url.clone(),
            },
            "tar",
            &archive,
            &manifest_sha,
            "0.5.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::VerifyArtifact),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Cleanup),
            StepStatus::Completed
        );
        assert!(!ctx.download_dir().join(artifact_file_name(&plan)).exists());
        let live = ctx.live_dir("engine").join("0.5.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"tar payload");
        let state = InstallerState::load(&ctx).unwrap();
        assert_eq!(
            state
                .component("engine")
                .unwrap()
                .versions
                .get("0.5.0-linux-x86_64-cpu")
                .unwrap()
                .artifact_sha256,
            sha256_hex(&archive)
        );
        drop(server);
    }

    #[tokio::test]
    async fn feed_asset_with_wrong_bytes_fails_at_download_without_swapping() {
        let tmp = tempfile::tempdir().unwrap();
        let (archive, manifest_sha) = tar_asset("0.5.0");
        let server =
            TestServer::start("/engine.tar", b"this is not the published archive".to_vec()).await;
        let plan = archive_plan(
            InstallSource::Feed {
                url: server.url.clone(),
            },
            "tar",
            &archive,
            &manifest_sha,
            "0.5.0",
        );
        let ctx = InstallContext::new(tmp.path().join("components"));
        let error = install(&ctx, &plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Download));
        assert!(
            matches!(error.kind, InstallErrorKind::Download(_)),
            "{:?}",
            error.kind
        );
        assert!(!ctx.live_dir("engine").exists());
        assert_eq!(
            InstallerState::load(&ctx).unwrap().component("engine"),
            None
        );
        drop(server);
    }

    #[test]
    fn plan_from_engine_package_and_plan_validation() {
        let pkg = EnginePackage {
            version: "0.2.0".to_string(),
            platform: "linux-x86_64".to_string(),
            backend: "cpu".to_string(),
            url: "https://example.invalid/engine.tar".to_string(),
            format: "tar".to_string(),
            size: 100,
            sha256: sha256_hex(b"archive"),
            manifest_sha256: sha256_hex(b"manifest"),
            installed_bytes: 200,
            ..EnginePackage::default()
        };
        let plan = InstallPlan::from_engine_package(&pkg).unwrap();
        assert_eq!(plan.component, "engine");
        assert_eq!(plan.package_id, crate::legacy_compat::ENGINE_ID);
        assert_eq!(plan.folder_name(), "0.2.0-linux-x86_64-cpu");
        assert_eq!(
            plan.source,
            InstallSource::Feed {
                url: "https://example.invalid/engine.tar".to_string()
            }
        );

        let shape_pkg = EnginePackage {
            shape: "inkling".to_string(),
            ..pkg.clone()
        };
        let shape_plan = InstallPlan::from_engine_package(&shape_pkg).unwrap();
        assert_eq!(shape_plan.component, "shapes/inkling/engine");
        assert_eq!(
            shape_plan.package_id,
            crate::feed::shape_component_id("inkling")
        );

        let mut bad = plan.clone();
        bad.component = "../escape".to_string();
        assert!(matches!(
            bad.validate().unwrap_err().kind,
            InstallErrorKind::InvalidPlan(_)
        ));
        let mut bad = plan.clone();
        bad.format = "exe".to_string();
        assert!(bad.validate().is_err());
        let mut bad = plan;
        bad.sha256 = "zz".to_string();
        assert!(bad.validate().is_err());

        let no_url = EnginePackage {
            url: String::new(),
            ..shape_pkg
        };
        let error = InstallPlan::from_engine_package(&no_url).unwrap_err();
        assert!(matches!(error.kind, InstallErrorKind::InvalidPlan(_)));
        assert_eq!(error.step, None);
    }

    #[tokio::test]
    async fn feed_tar_gz_downloads_through_queue_and_installs() {
        let tmp = tempfile::tempdir().unwrap();
        let server = TestServer::start("/engine.tar.gz", TAR_GZ_FIXTURE.to_vec()).await;
        let mut plan = archive_plan(
            InstallSource::Feed {
                url: server.url.clone(),
            },
            "tar.gz",
            TAR_GZ_FIXTURE,
            TAR_GZ_MANIFEST_SHA,
            "0.6.0",
        );
        plan.installed_bytes = TAR_GZ_INSTALLED_BYTES;
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Completed
        );
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Completed
        );
        assert!(!ctx.download_dir().join(artifact_file_name(&plan)).exists());
        let live = ctx.live_dir("engine").join("0.6.0-linux-x86_64-cpu");
        assert_eq!(fs::read(live.join("lib.txt")).unwrap(), b"gzip payload");
        drop(server);
    }

    #[test]
    fn feed_plan_format_detection_and_validation() {
        let pkg = EnginePackage {
            version: "0.9.0".to_string(),
            platform: "linux-x86_64".to_string(),
            backend: "cpu".to_string(),
            url: "https://example.invalid/engine-0.9.0.tar.gz?token=abc".to_string(),
            format: String::new(),
            size: 100,
            sha256: sha256_hex(b"archive"),
            manifest_sha256: sha256_hex(b"manifest"),
            installed_bytes: 200,
            ..EnginePackage::default()
        };
        let plan = InstallPlan::from_engine_package(&pkg).unwrap();
        assert_eq!(plan.format, "tar.gz");
        assert_eq!(plan.folder_name(), "0.9.0-linux-x86_64-cpu");

        let mismatch = EnginePackage {
            format: "zip".to_string(),
            ..pkg.clone()
        };
        let error = InstallPlan::from_engine_package(&mismatch).unwrap_err();
        assert!(
            matches!(error.kind, InstallErrorKind::InvalidPlan(_)),
            "{:?}",
            error.kind
        );

        let unknown = EnginePackage {
            url: "https://example.invalid/download?id=7".to_string(),
            format: String::new(),
            ..pkg.clone()
        };
        let error = InstallPlan::from_engine_package(&unknown).unwrap_err();
        assert!(matches!(error.kind, InstallErrorKind::InvalidPlan(_)));

        let tgz = EnginePackage {
            url: "https://example.invalid/Engine-0.9.0.TGZ".to_string(),
            format: "tar.gz".to_string(),
            ..pkg.clone()
        };
        assert_eq!(
            InstallPlan::from_engine_package(&tgz).unwrap().format,
            "tar.gz"
        );

        assert_eq!(
            archive_format_from_name("engine-1.0.TAR.GZ"),
            Some("tar.gz")
        );
        assert_eq!(archive_format_from_name("x.tgz"), Some("tar.gz"));
        assert_eq!(archive_format_from_name("x.txz"), Some("tar.xz"));
        assert_eq!(archive_format_from_name("x.zip?x=1"), Some("zip"));
        assert_eq!(archive_format_from_name("x.tar#frag"), Some("tar"));
        assert_eq!(archive_format_from_name("x.bin"), None);

        let mut bad_feed = plan.clone();
        bad_feed.source = InstallSource::Feed {
            url: "https://example.invalid/engine-0.9.0.zip".to_string(),
        };
        assert!(matches!(
            bad_feed.validate().unwrap_err().kind,
            InstallErrorKind::InvalidPlan(_)
        ));
        let bad_local = archive_plan(
            InstallSource::LocalArchive {
                path: std::path::PathBuf::from("/tmp/engine-0.9.0.zip"),
            },
            "tar",
            b"not a zip",
            &sha256_hex(b"manifest"),
            "0.9.0",
        );
        assert!(matches!(
            bad_local.validate().unwrap_err().kind,
            InstallErrorKind::InvalidPlan(_)
        ));
    }

    #[tokio::test]
    async fn test_start_hook_runs_on_verified_staging_before_activation() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        type SeenCall = (TestStartRequest, bool, bool, bool);
        let seen: Arc<Mutex<Option<SeenCall>>> = Arc::new(Mutex::new(None));
        let seen_hook = Arc::clone(&seen);
        let live_probe = root.join("engine").join("0.1.0-linux-x86_64-cpu");
        let hook: Arc<dyn EngineTestStart> = Arc::new(move |request: &TestStartRequest| {
            let entrypoint_exists = request.entrypoint.is_file();
            let staged = request.staging_dir.join("engine").is_file();
            let live_absent = !live_probe.exists();
            *seen_hook.lock().unwrap() =
                Some((request.clone(), entrypoint_exists, staged, live_absent));
            Ok(())
        });
        let ctx = InstallContext::new(&root).with_test_start(hook);
        let result = install(&ctx, &staged_plan(&dir)).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::TestStart),
            StepStatus::Completed
        );
        let (request, entrypoint_exists, staged, live_absent) =
            seen.lock().unwrap().clone().unwrap();
        assert_eq!(request.component, "engine");
        assert_eq!(request.package_id, crate::legacy_compat::ENGINE_ID);
        assert_eq!(request.version, "0.1.0");
        assert_eq!(request.platform, "linux-x86_64");
        assert_eq!(request.backend, "cpu");
        assert!(
            entrypoint_exists && staged && live_absent,
            "the hook sees the staged package before activation"
        );
        assert!(request.staging_dir.starts_with(root.join(".s")));
        assert_eq!(request.entrypoint, request.staging_dir.join("engine"));
        assert!(fs::read_dir(root.join(".s")).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn failed_test_start_leaves_live_state_untouched_and_stage_cleaned() {
        let tmp = tempfile::tempdir().unwrap();
        let sources = tmp.path().join("sources");
        let (dir1, _) = staged_package(&sources, "v010", "0.1.0");
        let (dir2, _) = staged_package(&sources, "v020", "0.2.0");
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let first = install(&ctx, &staged_plan(&dir1)).await.unwrap();
        let active = first.active_folder.unwrap();
        let state_before = fs::read(ctx.state_path()).unwrap();
        let hook: Arc<dyn EngineTestStart> = Arc::new(|request: &TestStartRequest| {
            Err(format!(
                "the one-token probe failed for {}",
                request.version
            ))
        });
        let failing_ctx = ctx.clone().with_test_start(hook);
        let error = install(&failing_ctx, &staged_plan(&dir2))
            .await
            .unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::TestStart));
        match error.kind {
            InstallErrorKind::TestStart(message) => {
                assert!(message.contains("one-token probe"))
            }
            other => panic!("unexpected error kind: {other:?}"),
        }
        assert_eq!(
            status_of(&error.steps, InstallStepKind::TestStart),
            StepStatus::Failed
        );
        assert_eq!(
            status_of(&error.steps, InstallStepKind::Activate),
            StepStatus::Planned
        );
        assert_eq!(fs::read(ctx.state_path()).unwrap(), state_before);
        assert!(!root.join("engine").join("0.2.0-linux-x86_64-cpu").exists());
        assert!(root.join("engine").join(&active).is_dir());
        assert!(fs::read_dir(root.join(".s")).unwrap().next().is_none());
        assert!(!root
            .join(".updates")
            .join("backups")
            .join("engine")
            .exists());
    }

    #[tokio::test]
    async fn dry_run_reports_test_start_as_planned_and_never_calls_the_hook() {
        let tmp = tempfile::tempdir().unwrap();
        let (dir, _) = staged_package(&tmp.path().join("sources"), "v010", "0.1.0");
        let root = tmp.path().join("components");
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = Arc::clone(&calls);
        let hook: Arc<dyn EngineTestStart> = Arc::new(move |_request: &TestStartRequest| {
            calls_hook.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        let ctx = InstallContext::new(&root)
            .with_dry_run(true)
            .with_test_start(hook);
        let result = install(&ctx, &staged_plan(&dir)).await.unwrap();
        assert_eq!(result.status, InstallStatus::DryRun);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::TestStart),
            StepStatus::Planned
        );
        assert!(!root.exists());
    }

    #[tokio::test]
    async fn dry_run_preflights_local_tar_gz_without_creating_the_install_tree() {
        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("engine-0.6.0.tar.gz");
        fs::write(&archive_path, TAR_GZ_FIXTURE).unwrap();
        let mut plan = archive_plan(
            InstallSource::LocalArchive {
                path: archive_path.clone(),
            },
            "tar.gz",
            TAR_GZ_FIXTURE,
            TAR_GZ_MANIFEST_SHA,
            "0.6.0",
        );
        plan.installed_bytes = TAR_GZ_INSTALLED_BYTES;
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root).with_dry_run(true);
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::DryRun);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Unpack),
            StepStatus::Planned
        );
        assert!(
            !root.exists(),
            "the dry-run preflight writes no install folders"
        );
        assert!(archive_path.is_file());

        let mut corrupt = TAR_GZ_FIXTURE.to_vec();
        let crc_at = corrupt.len() - 8;
        corrupt[crc_at] ^= 0xff;
        fs::write(&archive_path, &corrupt).unwrap();
        let mut bad_plan = plan;
        bad_plan.sha256 = sha256_hex(&corrupt);
        bad_plan.size = corrupt.len() as u64;
        let error = install(&ctx, &bad_plan).await.unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::Unpack));
        assert!(matches!(error.kind, InstallErrorKind::Verification(_)));
        assert!(!root.exists());
    }

    fn control_plan_from_dir(dir: &Path, version: &str) -> InstallPlan {
        InstallPlan::from_staged_component(
            ComponentKind::Control,
            "control",
            crate::legacy_compat::CONTROL_ID,
            version,
            "linux-x86_64",
            dir,
        )
        .unwrap()
        .with_entry(crate::legacy_compat::CONTROL_ENTRY)
    }

    fn write_control_tree(dir: &Path, version: &str) {
        fs::create_dir_all(dir.join("pkg")).unwrap();
        fs::write(
            dir.join(crate::legacy_compat::CONTROL_ENTRY),
            format!("#!/usr/bin/env python3\nprint('control {version}')\n"),
        )
        .unwrap();
        fs::write(dir.join("pkg/util.py"), format!("VERSION = '{version}'\n")).unwrap();
    }

    #[tokio::test]
    async fn control_component_installs_rolls_back_and_verifies_payload_digest() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let sources = tmp.path().join("sources");
        let dir2 = sources.join("control-0.2.0");
        write_control_tree(&dir2, "0.2.0");
        let plan2 = control_plan_from_dir(&dir2, "0.2.0");
        assert_eq!(plan2.kind, ComponentKind::Control);
        assert_eq!(plan2.folder_name(), "0.2.0-linux-x86_64");
        let first = install(&ctx, &plan2).await.unwrap();
        assert_eq!(first.status, InstallStatus::Installed);
        assert_eq!(first.active_folder.as_deref(), Some("0.2.0-linux-x86_64"));
        let live2 = ctx.live_dir("control").join("0.2.0-linux-x86_64");
        assert!(live2.join(crate::legacy_compat::CONTROL_ENTRY).is_file());
        assert!(live2.join("pkg/util.py").is_file());
        assert!(!live2.join(COMPONENT_MANIFEST_FILE).exists());
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("control").unwrap();
        assert_eq!(section.kind, ComponentKind::Control);
        let record = section.versions.get("0.2.0-linux-x86_64").unwrap();
        assert_eq!(record.kind, ComponentKind::Control);
        assert_eq!(record.entry, crate::legacy_compat::CONTROL_ENTRY);
        assert_eq!(record.manifest_sha256, "");
        assert_eq!(record.payload_sha256.len(), 64);
        assert_eq!(record.package_id, crate::legacy_compat::CONTROL_ID);
        let digest = record.payload_sha256.clone();

        // The same staged directory again is up to date.
        let again = install(&ctx, &plan2).await.unwrap();
        assert_eq!(again.status, InstallStatus::UpToDate);

        let dir3 = sources.join("control-0.3.0");
        write_control_tree(&dir3, "0.3.0");
        let plan3 = control_plan_from_dir(&dir3, "0.3.0");
        let second = install(&ctx, &plan3).await.unwrap();
        assert_eq!(second.active_folder.as_deref(), Some("0.3.0-linux-x86_64"));
        assert_eq!(second.previous_version.as_deref(), Some("0.2.0"));

        let rolled = rollback(&ctx, "control").unwrap();
        assert_eq!(rolled.status, InstallStatus::RolledBack);
        assert_eq!(rolled.version, "0.2.0");
        assert_eq!(rolled.active_folder.as_deref(), Some("0.2.0-linux-x86_64"));
        assert_eq!(rolled.pinned.as_deref(), Some("0.2.0-linux-x86_64"));
        assert_eq!(rolled.previous_version.as_deref(), Some("0.3.0"));
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("control").unwrap();
        assert_eq!(section.kind, ComponentKind::Control);
        assert_eq!(section.pinned.as_deref(), Some("0.2.0-linux-x86_64"));
        assert_eq!(
            section
                .versions
                .get("0.2.0-linux-x86_64")
                .unwrap()
                .payload_sha256,
            digest
        );

        // Tampering with the active payload is caught by pin.
        fs::write(live2.join("pkg/util.py"), b"TAMPERED = True\n").unwrap();
        let error = pin(&ctx, "control", "0.2.0-linux-x86_64").unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(
            matches!(error.kind, InstallErrorKind::Verification(_)),
            "{:?}",
            error.kind
        );

        // Rolling forward to the intact 0.3.0 works, and rolling back to the
        // tampered 0.2.0 is refused at verification without touching state.
        let forward = rollback(&ctx, "control").unwrap();
        assert_eq!(forward.active_folder.as_deref(), Some("0.3.0-linux-x86_64"));
        assert_eq!(forward.previous_version.as_deref(), Some("0.2.0"));
        let before = fs::read(ctx.state_path()).unwrap();
        let error = rollback(&ctx, "control").unwrap_err();
        assert_eq!(error.step, Some(InstallStepKind::VerifyPackage));
        assert!(
            matches!(error.kind, InstallErrorKind::Verification(_)),
            "{:?}",
            error.kind
        );
        assert_eq!(fs::read(ctx.state_path()).unwrap(), before);
    }

    #[tokio::test]
    async fn control_component_installs_from_a_feed_package() {
        let tmp = tempfile::tempdir().unwrap();
        let control = b"#!/usr/bin/env python3\nprint('control 0.4.0')\n";
        let util = b"VERSION = '0.4.0'\n";
        let tar = make_tar(&[
            (
                crate::legacy_compat::CONTROL_ENTRY,
                control.as_slice(),
                0o755,
                b'0',
            ),
            ("pkg/util.py", util.as_slice(), 0o644, b'0'),
        ]);
        let gzip = make_gzip_stored(&tar);
        let server = TestServer::start("/control-0.4.0.tar.gz", gzip.clone()).await;
        let package = ControlPackage {
            version: "0.4.0".to_string(),
            platform: "linux-x86_64".to_string(),
            url: server.url.clone(),
            format: "tar.gz".to_string(),
            size: gzip.len() as u64,
            sha256: sha256_hex(&gzip),
            installed_bytes: (control.len() + util.len()) as u64,
            entry: crate::legacy_compat::CONTROL_ENTRY.to_string(),
        };
        let plan = InstallPlan::from_control_package(&package).unwrap();
        assert_eq!(plan.kind, ComponentKind::Control);
        assert_eq!(plan.component, "control");
        assert_eq!(plan.package_id, crate::legacy_compat::CONTROL_ID);
        assert_eq!(plan.entry, crate::legacy_compat::CONTROL_ENTRY);
        assert_eq!(plan.folder_name(), "0.4.0-linux-x86_64");
        let ctx = InstallContext::new(tmp.path().join("components"));
        let result = install(&ctx, &plan).await.unwrap();
        assert_eq!(result.status, InstallStatus::Installed);
        assert_eq!(
            status_of(&result.steps, InstallStepKind::Download),
            StepStatus::Completed
        );
        let live = ctx.live_dir("control").join("0.4.0-linux-x86_64");
        assert_eq!(fs::read(live.join("pkg/util.py")).unwrap(), util);
        let state = InstallerState::load(&ctx).unwrap();
        let record = state
            .component("control")
            .unwrap()
            .versions
            .get("0.4.0-linux-x86_64")
            .unwrap();
        assert_eq!(record.kind, ComponentKind::Control);
        assert_eq!(record.artifact_sha256, sha256_hex(&gzip));
        assert_eq!(record.entry, crate::legacy_compat::CONTROL_ENTRY);
        drop(server);
    }

    #[tokio::test]
    async fn app_release_installs_from_feed_and_rolls_back() {
        let tmp = tempfile::tempdir().unwrap();
        let app_bin = b"#!/bin/sh\necho app 0.5.0\n";
        let index = b"<html>app 0.5.0</html>";
        let tar = make_tar(&[
            ("app.bin", app_bin.as_slice(), 0o755, b'0'),
            ("resources/index.html", index.as_slice(), 0o644, b'0'),
        ]);
        let gzip = make_gzip_stored(&tar);
        let server = TestServer::start("/app-0.5.0.tar.gz", gzip.clone()).await;
        let mut platforms = BTreeMap::new();
        platforms.insert(
            "macos-arm64".to_string(),
            crate::feed::AppPlatformEntry {
                url: server.url.clone(),
                signature: "sig".to_string(),
                sha256: sha256_hex(&gzip),
                size: gzip.len() as i64,
                target: "macos-arm64".to_string(),
            },
        );
        let release = AppRelease {
            version: "0.5.0".to_string(),
            notes: String::new(),
            pub_date: String::new(),
            platforms,
        };
        let installed_bytes = (app_bin.len() + index.len()) as u64;
        let plan = InstallPlan::from_app_release(&release, "macos-arm64", installed_bytes)
            .unwrap()
            .expect("a plan for the platform");
        assert_eq!(plan.kind, ComponentKind::App);
        assert_eq!(plan.component, "app");
        assert_eq!(plan.package_id, crate::legacy_compat::APP_ID);
        assert_eq!(plan.folder_name(), "0.5.0-macos-arm64");
        assert!(
            InstallPlan::from_app_release(&release, "windows-x64", installed_bytes)
                .unwrap()
                .is_none()
        );

        let root = tmp.path().join("components");
        let ctx = InstallContext::new(&root);
        let first = install(&ctx, &plan).await.unwrap();
        assert_eq!(first.status, InstallStatus::Installed);
        assert_eq!(first.active_folder.as_deref(), Some("0.5.0-macos-arm64"));
        let live = ctx.live_dir("app").join("0.5.0-macos-arm64");
        assert_eq!(fs::read(live.join("app.bin")).unwrap(), app_bin);
        assert_eq!(fs::read(live.join("resources/index.html")).unwrap(), index);
        let state = InstallerState::load(&ctx).unwrap();
        let section = state.component("app").unwrap();
        assert_eq!(section.kind, ComponentKind::App);
        let record = section.versions.get("0.5.0-macos-arm64").unwrap();
        assert_eq!(record.kind, ComponentKind::App);
        assert_eq!(record.entry, "");
        assert_eq!(record.package_id, crate::legacy_compat::APP_ID);
        assert_eq!(record.payload_sha256.len(), 64);

        // A second App version from a staged directory, then rollback.
        let staged = tmp.path().join("sources/app-0.6.0");
        fs::create_dir_all(staged.join("resources")).unwrap();
        fs::write(staged.join("app.bin"), b"#!/bin/sh\necho app 0.6.0\n").unwrap();
        fs::write(
            staged.join("resources/index.html"),
            b"<html>app 0.6.0</html>",
        )
        .unwrap();
        let plan2 = InstallPlan::from_staged_component(
            ComponentKind::App,
            "app",
            crate::legacy_compat::APP_ID,
            "0.6.0",
            "macos-arm64",
            &staged,
        )
        .unwrap();
        let second = install(&ctx, &plan2).await.unwrap();
        assert_eq!(second.active_folder.as_deref(), Some("0.6.0-macos-arm64"));
        assert_eq!(second.previous_version.as_deref(), Some("0.5.0"));
        let rolled = rollback(&ctx, "app").unwrap();
        assert_eq!(rolled.status, InstallStatus::RolledBack);
        assert_eq!(rolled.version, "0.5.0");
        assert_eq!(rolled.active_folder.as_deref(), Some("0.5.0-macos-arm64"));
        assert_eq!(rolled.pinned.as_deref(), Some("0.5.0-macos-arm64"));
        assert_eq!(rolled.previous_version.as_deref(), Some("0.6.0"));

        // An installer image URL is not an archive this slice unpacks.
        let mut bad_platforms = BTreeMap::new();
        bad_platforms.insert(
            "macos-arm64".to_string(),
            crate::feed::AppPlatformEntry {
                url: "https://example.invalid/App-0.6.0.dmg".to_string(),
                signature: String::new(),
                sha256: sha256_hex(b"dmg"),
                size: 100,
                target: "macos-arm64".to_string(),
            },
        );
        let bad_release = AppRelease {
            version: "0.6.0".to_string(),
            notes: String::new(),
            pub_date: String::new(),
            platforms: bad_platforms,
        };
        let error = InstallPlan::from_app_release(&bad_release, "macos-arm64", 100).unwrap_err();
        assert!(matches!(error.kind, InstallErrorKind::InvalidPlan(_)));
        drop(server);
    }

    #[test]
    fn component_record_normalization_infers_kind_and_clears_dangling_pointers() {
        let mut record = ComponentRecord::default();
        assert_eq!(record.kind, ComponentKind::Engine);
        record.versions.insert(
            "0.2.0-linux-x86_64".to_string(),
            InstalledVersion {
                package_id: crate::legacy_compat::CONTROL_ID.to_string(),
                version: "0.2.0".to_string(),
                manifest_sha256: String::new(),
                artifact_sha256: String::new(),
                installed_at: "t".to_string(),
                installed_bytes: 3,
                payload_sha256: "a".repeat(64),
                entry: crate::legacy_compat::CONTROL_ENTRY.to_string(),
                kind: ComponentKind::Control,
            },
        );
        record
            .versions
            .insert("../escape".to_string(), InstalledVersion::default());
        record.active = Some("0.2.0-linux-x86_64".to_string());
        record.previous = Some("missing-folder".to_string());
        record.pinned = Some("0.2.0-linux-x86_64".to_string());
        record.normalize();
        assert_eq!(record.kind, ComponentKind::Control);
        assert_eq!(record.active.as_deref(), Some("0.2.0-linux-x86_64"));
        assert_eq!(record.previous, None);
        assert_eq!(record.pinned.as_deref(), Some("0.2.0-linux-x86_64"));
        assert!(!record.versions.contains_key("../escape"));
        assert_eq!(record.versions.len(), 1);
        // previous cannot be the active folder
        record.previous = Some("0.2.0-linux-x86_64".to_string());
        record.normalize();
        assert_eq!(record.previous, None);

        // A JSON record written before `kind` existed reads as Engine and is
        // left alone when the tracked version is an engine version.
        let legacy = serde_json::json!({
            "schema_version": 1,
            "components": {
                "engine": {
                    "active": "0.1.0-linux-x86_64-cpu",
                    "previous": null,
                    "pinned": null,
                    "versions": {
                        "0.1.0-linux-x86_64-cpu": {
                            "package_id": crate::legacy_compat::ENGINE_ID,
                            "version": "0.1.0",
                            "manifest_sha256": "m",
                            "artifact_sha256": "",
                            "installed_at": "t",
                            "installed_bytes": 10
                        }
                    }
                }
            },
            "history": []
        });
        let mut state: InstallerState = serde_json::from_value(legacy).unwrap();
        state.normalize();
        let engine = state.component("engine").unwrap();
        assert_eq!(engine.kind, ComponentKind::Engine);
        assert_eq!(engine.active.as_deref(), Some("0.1.0-linux-x86_64-cpu"));
        let version = engine.versions.get("0.1.0-linux-x86_64-cpu").unwrap();
        assert_eq!(version.kind, ComponentKind::Engine);
        assert_eq!(version.payload_sha256, "");
        assert_eq!(version.entry, "");
    }
}
