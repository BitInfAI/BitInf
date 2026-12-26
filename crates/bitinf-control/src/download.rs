//! Download planning and file-safety helpers.
//!
//! Ported from Upstream `terminal/control` at commit `4f07a6b18`:
//!
//! - [`plan_downloads`] follows the "files that are already whole are not fetched again" rule of
//!   `download_service.add` / `add_from_scan`, driven by local file metadata. With
//!   [`VerifyMode::Size`] (the default of `model_scan`) a same-size file counts as present; with
//!   [`VerifyMode::Sha256`] a pinned hash (or one of `alt_sha256`) must also match. Upstream's
//!   scan reports a same-size, wrong-hash file as `have` with `verified: mismatch`; this planner
//!   puts it in `missing` in SHA mode so a bad file is fetched again.
//! - [`sha256_file`] / [`sha256_reader`] stream in fixed-size chunks like `transfer.sha256_file`.
//! - [`verify_file_hashes`] mirrors `download_files`' `verify_sha256` check (size first, then the
//!   pinned SHA-256 or an earlier published revision in `alt_sha256`).
//! - [`safe_destination`] is an addition required for this port: destinations must stay inside
//!   the download root, reject `..` / absolute escapes / symlink escapes, and never target a
//!   symbolic link.
//! - [`atomic_replace`] / [`atomic_write`] / [`atomic_write_text`] port `atomic.py`: a
//!   neighbouring temporary file and `rename`, with Windows `PermissionDenied` retries. The
//!   temp writer additionally refuses a symlinked temp path (not checked by the Python code).
//! - [`megabytes`] and [`archive_format`] are the pure updater helpers from `updater.py`.
//!
//! Network transfer, resumable `.part` pieces, the download queue/worker, cancellation and
//! staging/signature checks stay outside this slice.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

/// Read size for streaming hashes (`transfer.py` uses a fixed chunk too).
const HASH_CHUNK_SIZE: usize = 64 * 1024;

/// How long a held file is waited for before the rename error is returned (`atomic.PATIENCE_S`).
pub const REPLACE_PATIENCE: Duration = Duration::from_secs(5);
/// First wait between rename attempts (`atomic.STEP_S`).
pub const REPLACE_STEP: Duration = Duration::from_millis(20);
/// Largest wait between rename attempts (`atomic.replace` caps the backoff at 0.25 s).
pub const REPLACE_MAX_STEP: Duration = Duration::from_millis(250);

/// Errors from download planning and file helpers.
#[derive(Debug)]
pub enum DownloadError {
    Io(io::Error),
    /// The spec/manifest could not be read or is malformed.
    InvalidSpec(String),
    /// A destination (or atomic temp target) is outside the allowed root or is a symlink.
    UnsafePath(String),
    /// A file's length differs from the pinned length.
    SizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    /// A file's SHA-256 differs from the pinned hash and every alternate hash.
    Checksum {
        path: PathBuf,
        expected: String,
        actual: String,
    },
}

impl fmt::Display for DownloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DownloadError::Io(err) => write!(f, "io error: {err}"),
            DownloadError::InvalidSpec(message) => write!(f, "invalid download spec: {message}"),
            DownloadError::UnsafePath(message) => write!(f, "unsafe path: {message}"),
            DownloadError::SizeMismatch {
                path,
                expected,
                actual,
            } => write!(
                f,
                "{} is {actual} bytes; the published file is {expected} bytes",
                path.display()
            ),
            DownloadError::Checksum {
                path,
                expected,
                actual,
            } => write!(
                f,
                "{} is not the published file (its checksum differs: expected {expected}, got {actual})",
                path.display()
            ),
        }
    }
}

impl std::error::Error for DownloadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DownloadError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for DownloadError {
    fn from(err: io::Error) -> Self {
        DownloadError::Io(err)
    }
}

/// How much local evidence is required before a file counts as present.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyMode {
    /// Existing regular file with the pinned length when one is given (Upstream's scan default).
    #[default]
    Size,
    /// Also stream the file and compare its SHA-256 with `sha256` or `alt_sha256`.
    Sha256,
}

/// One file of a download job/manifest (`download_files.py`'s file spec).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSpec {
    /// Display/event name; also the default destination file name under the root.
    pub name: String,
    /// Destination: relative to the root, or absolute inside the root. Absent/empty uses `name`.
    #[serde(default)]
    pub to: Option<PathBuf>,
    /// Published size; `0` means unknown.
    #[serde(default)]
    pub bytes: u64,
    /// Published SHA-256, lowercase or uppercase hex.
    #[serde(default)]
    pub sha256: Option<String>,
    /// Earlier published revisions accepted as whole (`alt_sha256` in the Python spec).
    #[serde(default)]
    pub alt_sha256: Vec<String>,
    /// Source key `family|model|role|name`, kept for callers that resolve sources.
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
}

impl FileSpec {
    fn destination(&self) -> &Path {
        match &self.to {
            Some(to) if !to.as_os_str().is_empty() => to.as_path(),
            _ => Path::new(&self.name),
        }
    }
}

/// The JSON spec handed to `download_files.main` (`{"files": [...], "family", "model"}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadSpec {
    #[serde(default)]
    pub files: Vec<FileSpec>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

impl DownloadSpec {
    /// Plan this spec against `root` with the given verification mode.
    pub fn plan(&self, root: &Path, verify: VerifyMode) -> Result<DownloadPlan, DownloadError> {
        plan_downloads(root, &self.files, verify)
    }
}

/// Why a file is not considered whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MissingReason {
    Absent,
    NotRegularFile,
    SizeMismatch { expected: u64, actual: u64 },
    HashMismatch { expected: String, actual: String },
}

/// A file that the plan would fetch, with its validated destination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedDownload {
    pub file: FileSpec,
    pub destination: PathBuf,
    pub reason: MissingReason,
}

/// Result of comparing the manifest with the local files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DownloadPlan {
    /// Names that are already whole; their `bytes` are not in `total_missing_bytes`.
    pub present: Vec<String>,
    pub missing: Vec<PlannedDownload>,
    /// Sum of `bytes` over `missing` entries (as `download_service.add` sums file bytes).
    pub total_missing_bytes: u64,
}

impl DownloadPlan {
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty()
    }
}

/// Compute which files are missing from local file metadata (and hashes in SHA mode).
///
/// Every destination is validated against `root` first, including files that turn out to be
/// present, so an unsafe manifest entry fails the plan even when the file exists.
pub fn plan_downloads(
    root: &Path,
    files: &[FileSpec],
    verify: VerifyMode,
) -> Result<DownloadPlan, DownloadError> {
    let mut plan = DownloadPlan::default();
    for file in files {
        if file.name.is_empty() {
            return Err(DownloadError::InvalidSpec(
                "file entry has an empty name".to_string(),
            ));
        }
        let destination = safe_destination(root, file.destination())?;
        let Some(reason) = missing_reason(&destination, file, verify)? else {
            plan.present.push(file.name.clone());
            continue;
        };
        plan.total_missing_bytes = plan.total_missing_bytes.saturating_add(file.bytes);
        plan.missing.push(PlannedDownload {
            file: file.clone(),
            destination,
            reason,
        });
    }
    Ok(plan)
}

fn missing_reason(
    path: &Path,
    file: &FileSpec,
    verify: VerifyMode,
) -> Result<Option<MissingReason>, DownloadError> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(Some(MissingReason::Absent));
        }
        Err(err) => return Err(err.into()),
    };
    if !metadata.file_type().is_file() {
        return Ok(Some(MissingReason::NotRegularFile));
    }
    let actual = metadata.len();
    if file.bytes > 0 && actual != file.bytes {
        return Ok(Some(MissingReason::SizeMismatch {
            expected: file.bytes,
            actual,
        }));
    }
    if verify == VerifyMode::Sha256 {
        if let Some(expected) = file.sha256.as_deref() {
            let actual = sha256_file(path)?;
            if !hash_matches(&actual, expected, &file.alt_sha256) {
                return Ok(Some(MissingReason::HashMismatch {
                    expected: expected.to_ascii_lowercase(),
                    actual,
                }));
            }
        }
    }
    Ok(None)
}

fn hash_matches(actual: &str, primary: &str, alternates: &[String]) -> bool {
    actual.eq_ignore_ascii_case(primary)
        || alternates
            .iter()
            .any(|alternate| actual.eq_ignore_ascii_case(alternate))
}

/// Parse a download job/manifest JSON. Unknown fields such as `skip` are ignored like in Python.
pub fn parse_download_spec(bytes: &[u8]) -> Result<DownloadSpec, DownloadError> {
    serde_json::from_slice(bytes)
        .map_err(|err| DownloadError::InvalidSpec(format!("download spec JSON: {err}")))
}

/// Read and parse a download job/manifest JSON file.
pub fn read_download_spec(path: &Path) -> Result<DownloadSpec, DownloadError> {
    let bytes = fs::read(path)?;
    parse_download_spec(&bytes)
}

/// Result of comparing a file's SHA-256 with the pinned hash list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HashMatch {
    /// Matched the primary published hash.
    Primary,
    /// Matched an earlier published revision; the index is into the `alternates` slice.
    Alternate(usize),
}

/// Verify a downloaded file like `download_files.py`'s `verify_sha256`: length first, then the
/// primary SHA-256, then each earlier published revision.
pub fn verify_file_hashes(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
    alternates: &[String],
) -> Result<HashMatch, DownloadError> {
    if expected_sha256.is_empty() {
        return Err(DownloadError::InvalidSpec(
            "expected sha256 is empty".to_string(),
        ));
    }
    let actual_bytes = fs::metadata(path)?.len();
    if expected_bytes > 0 && actual_bytes != expected_bytes {
        return Err(DownloadError::SizeMismatch {
            path: path.to_path_buf(),
            expected: expected_bytes,
            actual: actual_bytes,
        });
    }
    let actual = sha256_file(path)?;
    if actual.eq_ignore_ascii_case(expected_sha256) {
        return Ok(HashMatch::Primary);
    }
    if let Some(index) = alternates
        .iter()
        .position(|alternate| actual.eq_ignore_ascii_case(alternate))
    {
        return Ok(HashMatch::Alternate(index));
    }
    Err(DownloadError::Checksum {
        path: path.to_path_buf(),
        expected: expected_sha256.to_string(),
        actual,
    })
}

/// Hash a reader in fixed-size chunks (never loads the whole file into memory).
pub fn sha256_reader<R: Read>(reader: &mut R) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; HASH_CHUNK_SIZE];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        hasher.update(&buffer[..read]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Stream a file through SHA-256 and return lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String, DownloadError> {
    let mut file = File::open(path)?;
    Ok(sha256_reader(&mut file)?)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Validate a download destination and resolve it to a path inside `root`.
///
/// `destination` may be relative (resolved against `root`) or absolute (accepted only when the
/// resolved path is inside `root`). The check rejects:
///
/// - an empty destination or one naming no file (`""`, `.`, `..`),
/// - any `..` component, including absolute paths that would leave the root,
/// - absolute paths outside the root (lexically or through a symlink),
/// - a destination that is itself a symbolic link,
/// - on non-Windows hosts, backslashes (a Windows-style `..\` cannot hide in a file name).
///
/// `root` must exist as a directory, or its longest existing ancestor is resolved and the
/// remaining components are kept. The returned path is absolute with existing ancestors
/// canonicalized.
pub fn safe_destination(root: &Path, destination: &Path) -> Result<PathBuf, DownloadError> {
    if destination.as_os_str().is_empty() {
        return Err(unsafe_path("destination is empty"));
    }
    #[cfg(not(windows))]
    if destination.to_string_lossy().contains('\\') {
        return Err(unsafe_path(format!(
            "destination contains a backslash: {}",
            destination.display()
        )));
    }

    let base = resolve_root(root)?;
    let candidate = if destination.is_absolute() {
        clean_absolute(destination)?
    } else {
        let mut relative = PathBuf::new();
        let mut has_normal = false;
        for component in destination.components() {
            match component {
                Component::Normal(part) => {
                    relative.push(part);
                    has_normal = true;
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(unsafe_path(format!(
                        "destination is not a plain relative path: {}",
                        destination.display()
                    )));
                }
            }
        }
        if !has_normal {
            return Err(unsafe_path(format!(
                "destination names no file: {}",
                destination.display()
            )));
        }
        base.join(relative)
    };

    match fs::symlink_metadata(&candidate) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(unsafe_path(format!(
                "destination is a symbolic link: {}",
                candidate.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }

    let resolved = canonical_with_missing_tail(&candidate)?;
    if resolved == base || !resolved.starts_with(&base) {
        return Err(unsafe_path(format!(
            "destination escapes the download root: {}",
            destination.display()
        )));
    }
    Ok(resolved)
}

fn unsafe_path(message: impl Into<String>) -> DownloadError {
    DownloadError::UnsafePath(message.into())
}

fn resolve_root(root: &Path) -> Result<PathBuf, DownloadError> {
    if root.as_os_str().is_empty() {
        return Err(unsafe_path("download root is empty"));
    }
    match fs::metadata(root) {
        Ok(metadata) if !metadata.is_dir() => {
            return Err(unsafe_path(format!(
                "download root is not a directory: {}",
                root.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let absolute = absolute_lexical(root)?;
    Ok(canonical_with_missing_tail(&absolute)?)
}

/// Make `path` absolute and resolve `.` / `..` components lexically (no symlink lookups).
fn absolute_lexical(path: &Path) -> io::Result<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    Ok(out)
}

/// Rebuild an absolute path without `.` components, rejecting `..`.
fn clean_absolute(destination: &Path) -> Result<PathBuf, DownloadError> {
    let mut out = PathBuf::new();
    for component in destination.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::Normal(part) => out.push(part),
            Component::ParentDir => {
                return Err(unsafe_path(format!(
                    "destination contains '..': {}",
                    destination.display()
                )));
            }
        }
    }
    Ok(out)
}

/// Canonicalize the longest existing ancestor of an absolute path and append the missing tail.
fn canonical_with_missing_tail(path: &Path) -> io::Result<PathBuf> {
    let mut existing = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match fs::symlink_metadata(&existing) {
            Ok(_) => {
                let mut resolved = fs::canonicalize(&existing)?;
                for part in tail.iter().rev() {
                    resolved.push(part);
                }
                return Ok(resolved);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                match (existing.file_name(), existing.parent()) {
                    (Some(name), Some(parent)) => {
                        tail.push(name.to_os_string());
                        existing = parent.to_path_buf();
                    }
                    _ => return Ok(path.to_path_buf()),
                }
            }
            Err(err) => return Err(err),
        }
    }
}

/// Replace `dst` with `src` like `os.replace`, retrying a held file on Windows for up to
/// [`REPLACE_PATIENCE`]. On other platforms the first error is returned immediately, exactly
/// like `atomic.replace` (`os.name != "nt"`).
pub fn atomic_replace(src: &Path, dst: &Path) -> io::Result<()> {
    let start = Instant::now();
    let mut ops = ReplaceOps {
        rename: &mut |from: &Path, to: &Path| fs::rename(from, to),
        sleep: &mut |step: Duration| std::thread::sleep(step),
        now: &mut || start.elapsed(),
        on_wait: &mut || {},
    };
    replace_with(src, dst, REPLACE_PATIENCE, cfg!(windows), &mut ops)
}

struct ReplaceOps<'a> {
    rename: &'a mut dyn FnMut(&Path, &Path) -> io::Result<()>,
    sleep: &'a mut dyn FnMut(Duration),
    now: &'a mut dyn FnMut() -> Duration,
    on_wait: &'a mut dyn FnMut(),
}

fn replace_with(
    src: &Path,
    dst: &Path,
    patience: Duration,
    retry_permission: bool,
    ops: &mut ReplaceOps<'_>,
) -> io::Result<()> {
    let deadline = (ops.now)() + patience;
    let mut step = REPLACE_STEP;
    let mut told = false;
    loop {
        match (ops.rename)(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let retry = retry_permission && err.kind() == io::ErrorKind::PermissionDenied;
                if !retry || (ops.now)() >= deadline {
                    return Err(err);
                }
                if !told {
                    told = true;
                    (ops.on_wait)();
                }
                (ops.sleep)(step);
                step = (step * 3 / 2).min(REPLACE_MAX_STEP);
            }
        }
    }
}

/// Write `bytes` to `path` through a neighbouring `<name>.tmp` file and an atomic rename, so a
/// reader never sees half a record. The parent directory must already exist.
///
/// Unlike `atomic.write_text`, an existing symbolic link at the temp path is rejected rather
/// than followed. A failed write or rename removes the temp file and leaves the target alone.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), DownloadError> {
    let temp = atomic_temp_path(path)?;
    if let Ok(metadata) = fs::symlink_metadata(&temp) {
        if metadata.file_type().is_symlink() {
            return Err(unsafe_path(format!(
                "temporary file is a symbolic link: {}",
                temp.display()
            )));
        }
    }
    let written = (|| -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp)?;
        file.write_all(bytes)?;
        drop(file);
        atomic_replace(&temp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written.map_err(DownloadError::from)
}

/// UTF-8 convenience wrapper around [`atomic_write`] (`atomic.write_text`).
pub fn atomic_write_text(path: &Path, text: &str) -> Result<(), DownloadError> {
    atomic_write(path, text.as_bytes())
}

fn atomic_temp_path(path: &Path) -> Result<PathBuf, DownloadError> {
    let Some(name) = path.file_name() else {
        return Err(unsafe_path(format!(
            "atomic write target has no file name: {}",
            path.display()
        )));
    };
    let mut temp_name = name.to_os_string();
    temp_name.push(".tmp");
    Ok(path.with_file_name(temp_name))
}

/// Decimal megabytes (1 MB = 1,000,000 bytes), rounded half up, at least 1 (`updater.megabytes`).
#[must_use]
pub fn megabytes(n: u64) -> u64 {
    n.saturating_add(500_000).saturating_div(1_000_000).max(1)
}

/// Archive formats the updater can unpack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveFormat {
    TarGz,
    TarXz,
    Zip,
}

impl ArchiveFormat {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ArchiveFormat::TarGz => "tar.gz",
            ArchiveFormat::TarXz => "tar.xz",
            ArchiveFormat::Zip => "zip",
        }
    }
}

/// Recognise an engine package by suffix, case-insensitively (`updater._archive_format`).
pub fn archive_format(archive: &Path) -> Result<ArchiveFormat, DownloadError> {
    let name = archive
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        Ok(ArchiveFormat::TarGz)
    } else if name.ends_with(".tar.xz") {
        Ok(ArchiveFormat::TarXz)
    } else if name.ends_with(".zip") {
        Ok(ArchiveFormat::Zip)
    } else {
        Err(DownloadError::InvalidSpec(format!(
            concat!("not a Str", "ata engine package (it should be a .tar.gz or .zip file from the release page): {}"),
            archive.display()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    // Independently computed with `python3 -c 'hashlib.sha256(...)'`.
    const SHA_ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const SHA_ABD: &str = "a52d159f262b2c6ddb724a61840befc36eb30c88877a4030b65cbe86298449c9";
    const SHA_EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const SHA_PATTERN_100K: &str =
        "cd2df694e424bc7968cc37f47751019e5ca0cd1bdf2e479ea537c3a1c32ee1aa";

    fn spec(name: &str, bytes: u64, sha256: Option<&str>) -> FileSpec {
        FileSpec {
            name: name.to_string(),
            to: None,
            bytes,
            sha256: sha256.map(str::to_string),
            alt_sha256: Vec::new(),
            key: None,
            role: None,
        }
    }

    fn canonical(dir: &tempfile::TempDir) -> PathBuf {
        fs::canonicalize(dir.path()).unwrap()
    }

    #[test]
    fn safe_destination_accepts_relative_and_absolute_paths_inside_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        fs::create_dir(root.join("sub")).unwrap();

        assert_eq!(
            safe_destination(dir.path(), Path::new("model.gguf")).unwrap(),
            root.join("model.gguf")
        );
        assert_eq!(
            safe_destination(dir.path(), Path::new("sub/model.gguf")).unwrap(),
            root.join("sub").join("model.gguf")
        );
        assert_eq!(
            safe_destination(dir.path(), &root.join("sub").join("model.gguf")).unwrap(),
            root.join("sub").join("model.gguf")
        );
        // Differences in `.` spelling normalize to the same path.
        assert_eq!(
            safe_destination(dir.path(), Path::new("./sub/./model.gguf")).unwrap(),
            root.join("sub").join("model.gguf")
        );
    }

    #[test]
    fn safe_destination_rejects_traversal_empty_and_absolute_escapes() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        let outside = tempfile::tempdir().unwrap();
        let outside_file = canonical(&outside).join("model.gguf");

        for bad in [
            Path::new("../model.gguf"),
            Path::new("sub/../../model.gguf"),
            Path::new("sub/../model.gguf"),
            Path::new("..\\model.gguf"),
            Path::new("C:\\evil\\model.gguf"),
            Path::new(""),
            Path::new("."),
            Path::new(".."),
            Path::new("/"),
        ] {
            let got = safe_destination(dir.path(), bad);
            assert!(
                matches!(got, Err(DownloadError::UnsafePath(_))),
                "expected UnsafePath for {bad:?}, got {got:?}"
            );
        }

        let got = safe_destination(dir.path(), &outside_file);
        assert!(
            matches!(got, Err(DownloadError::UnsafePath(_))),
            "outside absolute path: {got:?}"
        );
        let got = safe_destination(dir.path(), &root.join("..").join("escape.bin"));
        assert!(
            matches!(got, Err(DownloadError::UnsafePath(_))),
            "absolute path containing '..': {got:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn safe_destination_rejects_symlink_escapes_and_symlink_targets() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();

        symlink(outside.path(), dir.path().join("link")).unwrap();
        let got = safe_destination(dir.path(), Path::new("link/model.gguf"));
        assert!(
            matches!(got, Err(DownloadError::UnsafePath(_))),
            "symlinked parent: {got:?}"
        );

        let outside_file = outside.path().join("target.gguf");
        fs::write(&outside_file, b"outside").unwrap();
        symlink(&outside_file, dir.path().join("target.gguf")).unwrap();
        let got = safe_destination(dir.path(), Path::new("target.gguf"));
        assert!(
            matches!(got, Err(DownloadError::UnsafePath(_))),
            "symlink target: {got:?}"
        );
        assert_eq!(fs::read(&outside_file).unwrap(), b"outside");
    }

    #[test]
    fn sha256_file_streams_known_vectors() {
        let dir = tempfile::tempdir().unwrap();

        let abc = dir.path().join("abc.bin");
        fs::write(&abc, b"abc").unwrap();
        assert_eq!(sha256_file(&abc).unwrap(), SHA_ABC);

        let empty = dir.path().join("empty.bin");
        fs::write(&empty, b"").unwrap();
        assert_eq!(sha256_file(&empty).unwrap(), SHA_EMPTY);

        // Larger than HASH_CHUNK_SIZE so more than one read is exercised.
        let pattern: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let big = dir.path().join("pattern.bin");
        fs::write(&big, &pattern).unwrap();
        assert_eq!(sha256_file(&big).unwrap(), SHA_PATTERN_100K);

        let mut cursor = io::Cursor::new(&pattern);
        assert_eq!(sha256_reader(&mut cursor).unwrap(), SHA_PATTERN_100K);

        assert!(matches!(
            sha256_file(&dir.path().join("missing.bin")),
            Err(DownloadError::Io(_))
        ));
    }

    #[test]
    fn verify_file_hashes_checks_size_primary_alternate_and_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("abc.bin");
        fs::write(&path, b"abc").unwrap();

        assert_eq!(
            verify_file_hashes(&path, 3, SHA_ABC, &[]).unwrap(),
            HashMatch::Primary
        );
        assert_eq!(
            verify_file_hashes(&path, 3, &SHA_ABC.to_uppercase(), &[]).unwrap(),
            HashMatch::Primary
        );
        assert_eq!(
            verify_file_hashes(&path, 0, SHA_ABC, &[]).unwrap(),
            HashMatch::Primary,
            "expected_bytes 0 means the length is not pinned"
        );
        assert_eq!(
            verify_file_hashes(&path, 3, SHA_ABD, &[SHA_ABC.to_string()]).unwrap(),
            HashMatch::Alternate(0)
        );

        let err = verify_file_hashes(&path, 2, SHA_ABC, &[]).unwrap_err();
        match err {
            DownloadError::SizeMismatch {
                expected, actual, ..
            } => assert_eq!((expected, actual), (2, 3)),
            other => panic!("expected SizeMismatch, got {other:?}"),
        }

        let err = verify_file_hashes(&path, 3, SHA_ABD, &[]).unwrap_err();
        match err {
            DownloadError::Checksum {
                expected, actual, ..
            } => {
                assert_eq!(expected, SHA_ABD);
                assert_eq!(actual, SHA_ABC);
            }
            other => panic!("expected Checksum, got {other:?}"),
        }

        assert!(matches!(
            verify_file_hashes(&path, 3, "", &[]),
            Err(DownloadError::InvalidSpec(_))
        ));
    }

    #[test]
    fn plan_downloads_size_mode_uses_existence_and_length() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        fs::write(root.join("present.bin"), b"abc").unwrap();
        fs::write(root.join("wrong-hash.bin"), b"abd").unwrap();
        fs::write(root.join("wrong-size.bin"), b"abcd").unwrap();
        fs::create_dir(root.join("directory.bin")).unwrap();

        let files = vec![
            spec("present.bin", 3, Some(SHA_ABC)),
            // Same size but a different hash: present in Size mode, like model_scan's default.
            spec("wrong-hash.bin", 3, Some(SHA_ABC)),
            spec("wrong-size.bin", 3, Some(SHA_ABC)),
            spec("absent.bin", 7, None),
            spec("directory.bin", 0, None),
        ];
        let plan = plan_downloads(dir.path(), &files, VerifyMode::Size).unwrap();

        assert_eq!(plan.present, vec!["present.bin", "wrong-hash.bin"]);
        assert!(!plan.is_complete());
        assert_eq!(plan.missing.len(), 3);
        assert_eq!(plan.total_missing_bytes, 3 + 7);

        assert_eq!(plan.missing[0].file.name, "wrong-size.bin");
        assert_eq!(plan.missing[0].destination, root.join("wrong-size.bin"));
        assert_eq!(
            plan.missing[0].reason,
            MissingReason::SizeMismatch {
                expected: 3,
                actual: 4
            }
        );

        assert_eq!(plan.missing[1].file.name, "absent.bin");
        assert_eq!(plan.missing[1].reason, MissingReason::Absent);
        assert_eq!(plan.missing[2].file.name, "directory.bin");
        assert_eq!(plan.missing[2].reason, MissingReason::NotRegularFile);
    }

    #[test]
    fn plan_downloads_sha_mode_rejects_bad_hash_and_accepts_alternates() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        fs::write(root.join("present.bin"), b"abc").unwrap();
        fs::write(root.join("wrong-hash.bin"), b"abd").unwrap();
        fs::write(root.join("alt.bin"), b"abc").unwrap();

        let mut alt_entry = spec("alt.bin", 3, Some(SHA_ABD));
        alt_entry.alt_sha256 = vec![SHA_ABC.to_string()];

        let files = vec![
            spec("present.bin", 3, Some(SHA_ABC)),
            spec("wrong-hash.bin", 3, Some(SHA_ABC)),
            alt_entry,
        ];
        let plan = plan_downloads(dir.path(), &files, VerifyMode::Sha256).unwrap();

        assert_eq!(plan.present, vec!["present.bin", "alt.bin"]);
        assert_eq!(plan.missing.len(), 1);
        assert_eq!(plan.total_missing_bytes, 3);
        assert_eq!(
            plan.missing[0].reason,
            MissingReason::HashMismatch {
                expected: SHA_ABC.to_string(),
                actual: SHA_ABD.to_string(),
            }
        );
    }

    #[test]
    fn plan_reads_download_spec_json_and_falls_back_to_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        fs::write(root.join("from-name.bin"), b"abc").unwrap();

        let json = format!(
            r#"{{
                "schema_version": 1,
                "family": "f",
                "model": "m",
                "files": [
                    {{"name": "from-name.bin", "bytes": 3, "sha256": "{}", "key": "f|m|model|from-name.bin", "role": "model", "skip": true}},
                    {{"name": "to-rel.bin", "to": "to-rel.bin", "bytes": 5}},
                    {{"name": "missing.bin", "bytes": 2, "sha256": null, "alt_sha256": []}}
                ]
            }}"#,
            SHA_ABC.to_uppercase()
        );
        let spec = parse_download_spec(json.as_bytes()).unwrap();
        assert_eq!(spec.family.as_deref(), Some("f"));
        assert_eq!(spec.model.as_deref(), Some("m"));
        assert_eq!(spec.files.len(), 3);
        assert!(spec.files[0].to.is_none());
        assert_eq!(spec.files[0].role.as_deref(), Some("model"));

        let spec_file = dir.path().join("job.json");
        fs::write(&spec_file, &json).unwrap();
        let read_back = read_download_spec(&spec_file).unwrap();
        assert_eq!(read_back, spec);

        let plan = spec.plan(dir.path(), VerifyMode::Sha256).unwrap();
        assert_eq!(plan.present, vec!["from-name.bin"]);
        assert_eq!(plan.missing.len(), 2);
        assert_eq!(plan.missing[0].file.name, "to-rel.bin");
        assert_eq!(plan.missing[0].destination, root.join("to-rel.bin"));
        assert_eq!(plan.missing[1].file.name, "missing.bin");
        assert_eq!(plan.total_missing_bytes, 7);
    }

    #[test]
    fn plan_handles_explicit_absolute_destination_and_empty_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let root = canonical(&dir);
        let present = root.join("absolute.bin");
        fs::write(&present, b"abc").unwrap();

        let mut entry = spec("absolute.bin", 3, None);
        entry.to = Some(present.clone());
        let plan = plan_downloads(dir.path(), &[entry], VerifyMode::Sha256).unwrap();
        assert!(plan.is_complete());
        assert_eq!(plan.present, vec!["absolute.bin"]);

        let empty = plan_downloads(dir.path(), &[], VerifyMode::Sha256).unwrap();
        assert!(empty.is_complete());
        assert_eq!(empty.total_missing_bytes, 0);
    }

    #[test]
    fn plan_rejects_empty_names_unsafe_destinations_and_bad_json() {
        let dir = tempfile::tempdir().unwrap();

        let empty_name = spec("", 0, None);
        assert!(matches!(
            plan_downloads(dir.path(), &[empty_name], VerifyMode::Size),
            Err(DownloadError::InvalidSpec(_))
        ));

        let traversal_name = spec("../escape.bin", 1, None);
        assert!(matches!(
            plan_downloads(dir.path(), &[traversal_name], VerifyMode::Size),
            Err(DownloadError::UnsafePath(_))
        ));

        let mut traversal_to = spec("safe.bin", 1, None);
        traversal_to.to = Some(PathBuf::from("../escape.bin"));
        assert!(matches!(
            plan_downloads(dir.path(), &[traversal_to], VerifyMode::Size),
            Err(DownloadError::UnsafePath(_))
        ));

        assert!(matches!(
            parse_download_spec(b"{not json"),
            Err(DownloadError::InvalidSpec(_))
        ));
    }

    #[test]
    fn atomic_write_replaces_existing_file_and_cleans_temp() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("queue.json");
        fs::write(&target, b"old").unwrap();

        atomic_write(&target, b"new record").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"new record");
        assert!(!dir.path().join("queue.json.tmp").exists());

        // A name without a suffix gets the same `<name>.tmp` sibling.
        let bare = dir.path().join("record");
        atomic_write(&bare, b"x").unwrap();
        assert_eq!(fs::read(&bare).unwrap(), b"x");
        assert!(!dir.path().join("record.tmp").exists());

        atomic_write_text(&target, "utf8 文本").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "utf8 文本");
        assert!(!dir.path().join("queue.json.tmp").exists());
    }

    #[test]
    fn atomic_write_requires_parent_and_keeps_target_on_failure() {
        let dir = tempfile::tempdir().unwrap();

        let missing_parent = dir.path().join("nope").join("state.json");
        assert!(matches!(
            atomic_write(&missing_parent, b"x"),
            Err(DownloadError::Io(_))
        ));
        assert!(!dir.path().join("nope").exists());

        // Renaming a file onto a directory fails; the temp file is cleaned up and the directory stays.
        let target_dir = dir.path().join("target");
        fs::create_dir(&target_dir).unwrap();
        let err = atomic_write(&target_dir, b"x").unwrap_err();
        assert!(matches!(err, DownloadError::Io(_)), "{err:?}");
        assert!(target_dir.is_dir());
        assert!(!dir.path().join("target.tmp").exists());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_refuses_a_symlinked_temp_path() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.txt");
        fs::write(&victim, b"keep").unwrap();
        symlink(&victim, dir.path().join("state.json.tmp")).unwrap();

        let err = atomic_write(&dir.path().join("state.json"), b"new").unwrap_err();
        assert!(matches!(err, DownloadError::UnsafePath(_)), "{err:?}");
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        assert!(!dir.path().join("state.json").exists());
    }

    #[test]
    fn atomic_replace_moves_file_and_reports_missing_source() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("record.tmp");
        let dst = dir.path().join("record.json");
        fs::write(&src, b"one").unwrap();
        fs::write(&dst, b"old").unwrap();

        atomic_replace(&src, &dst).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"one");
        assert!(!src.exists());

        let err = atomic_replace(&src, &dst).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    struct ReplaceHarness {
        attempts: Cell<usize>,
        sleeps: RefCell<Vec<Duration>>,
        waits: Cell<usize>,
    }

    fn run_replace(
        retry_permission: bool,
        patience: Duration,
        mut rename: impl FnMut(usize, &Path, &Path) -> io::Result<()>,
    ) -> (io::Result<()>, ReplaceHarness) {
        let harness = ReplaceHarness {
            attempts: Cell::new(0),
            sleeps: RefCell::new(Vec::new()),
            waits: Cell::new(0),
        };
        let clock = Cell::new(Duration::ZERO);
        let result = {
            let mut rename_closure = |src: &Path, dst: &Path| {
                let attempt = harness.attempts.get() + 1;
                harness.attempts.set(attempt);
                rename(attempt, src, dst)
            };
            let mut sleep = |step: Duration| {
                harness.sleeps.borrow_mut().push(step);
                clock.set(clock.get() + step);
            };
            let mut now = || clock.get();
            let mut on_wait = || harness.waits.set(harness.waits.get() + 1);
            let mut ops = ReplaceOps {
                rename: &mut rename_closure,
                sleep: &mut sleep,
                now: &mut now,
                on_wait: &mut on_wait,
            };
            replace_with(
                Path::new("src"),
                Path::new("dst"),
                patience,
                retry_permission,
                &mut ops,
            )
        };
        (result, harness)
    }

    fn denied() -> io::Error {
        io::Error::new(io::ErrorKind::PermissionDenied, "held by another program")
    }

    #[test]
    fn replace_with_retries_permission_denied_then_succeeds() {
        let (result, harness) = run_replace(true, Duration::from_secs(5), |attempt, _, _| {
            if attempt < 3 {
                Err(denied())
            } else {
                Ok(())
            }
        });
        assert!(result.is_ok());
        assert_eq!(harness.attempts.get(), 3);
        assert_eq!(
            harness.sleeps.borrow().as_slice(),
            &[Duration::from_millis(20), Duration::from_millis(30)]
        );
        assert_eq!(harness.waits.get(), 1);
    }

    #[test]
    fn replace_with_stops_at_deadline_after_backoff() {
        let (result, harness) =
            run_replace(true, Duration::from_millis(50), |_, _, _| Err(denied()));
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        // 20 ms + 30 ms of backoff reaches the 50 ms deadline; the third try is the last.
        assert_eq!(harness.attempts.get(), 3);
        assert_eq!(
            harness.sleeps.borrow().as_slice(),
            &[Duration::from_millis(20), Duration::from_millis(30)]
        );
        assert_eq!(harness.waits.get(), 1);
    }

    #[test]
    fn replace_with_does_not_retry_other_errors_or_when_retry_is_disabled() {
        let (result, harness) = run_replace(true, Duration::from_secs(5), |_, _, _| {
            Err(io::Error::new(io::ErrorKind::NotFound, "gone"))
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(harness.attempts.get(), 1);
        assert!(harness.sleeps.borrow().is_empty());
        assert_eq!(harness.waits.get(), 0);

        let (result, harness) = run_replace(false, Duration::from_secs(5), |_, _, _| Err(denied()));
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(harness.attempts.get(), 1);
        assert!(harness.sleeps.borrow().is_empty());
        assert_eq!(harness.waits.get(), 0);
    }

    #[test]
    fn megabytes_rounds_half_up_and_is_never_zero() {
        assert_eq!(megabytes(0), 1);
        assert_eq!(megabytes(1), 1);
        assert_eq!(megabytes(499_999), 1);
        assert_eq!(megabytes(500_000), 1);
        assert_eq!(megabytes(1_000_000), 1);
        assert_eq!(megabytes(1_499_999), 1);
        assert_eq!(megabytes(1_500_000), 2);
        assert_eq!(megabytes(2_500_000), 3);
        assert_eq!(megabytes(u64::MAX), u64::MAX / 1_000_000);
    }

    #[test]
    fn archive_format_matches_suffixes_case_insensitively() {
        assert_eq!(
            archive_format(Path::new("engine-0.1.0.tar.gz")).unwrap(),
            ArchiveFormat::TarGz
        );
        assert_eq!(
            archive_format(Path::new("ENGINE.TGZ")).unwrap(),
            ArchiveFormat::TarGz
        );
        assert_eq!(
            archive_format(Path::new("control.tar.xz")).unwrap(),
            ArchiveFormat::TarXz
        );
        assert_eq!(
            archive_format(Path::new("app.zip")).unwrap(),
            ArchiveFormat::Zip
        );
        assert_eq!(ArchiveFormat::TarGz.as_str(), "tar.gz");
        assert!(matches!(
            archive_format(Path::new("notes.txt")),
            Err(DownloadError::InvalidSpec(_))
        ));
    }
}
