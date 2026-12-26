//! Real models-folder move with a journal, resume and rollback.
//!
//! Offline counterpart of the packaged "Models folder" move
//! (`native-control.mjs` `planModelsFolder` / `startModelsFolder` /
//! `interruptedMove` / `finishInterruptedMove` / `leaveInterruptedMove`).
//! Files are copied to a temporary name next to the target, flushed, renamed
//! and then the source is removed. A journal (`models-move.json`) is rewritten
//! after every file so an interrupted move can be resumed or rolled back.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::host_store::{atomic_write_json, now_iso8601, StoreError};

fn validation(message: impl Into<String>) -> StoreError {
    StoreError::Validation(message.into())
}

fn io_failure(path: &Path, error: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        source: error,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MoveEntry {
    /// Path relative to the move's source folder.
    pub path: String,
    pub bytes: u64,
    /// `pending` or `moved`.
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MoveJournal {
    pub state: String,
    pub from: String,
    pub to: String,
    pub moved: Vec<MoveEntry>,
    pub started_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MoveFile {
    pub path: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MovePlan {
    pub total_bytes: u64,
    pub files: Vec<MoveFile>,
    pub same_drive: bool,
    pub free_bytes: u64,
    pub needed_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MoveOutcome {
    pub done: bool,
    pub from: String,
    pub to: String,
    pub moved: usize,
    pub remaining: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RollbackOutcome {
    pub done: bool,
    pub folder: String,
    pub partial: String,
    pub removed: usize,
    pub restored: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InterruptedMove {
    #[serde(flatten)]
    pub journal: MoveJournal,
    pub remaining: usize,
    pub moved_count: usize,
}

fn walk_files(root: &Path, prefix: &Path, out: &mut Vec<MoveFile>) -> Result<(), StoreError> {
    let mut entries: Vec<_> = fs::read_dir(root)
        .map_err(|error| io_failure(root, error))?
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let metadata = match entry.metadata() {
            Ok(metadata) => metadata,
            Err(_) => continue,
        };
        let relative = prefix.join(entry.file_name());
        if metadata.is_dir() {
            walk_files(&path, &relative, out)?;
        } else if metadata.is_file() {
            out.push(MoveFile {
                path: relative.to_string_lossy().replace('\\', "/"),
                bytes: metadata.len(),
            });
        }
    }
    Ok(())
}

/// Files under `from` as relative paths with byte sizes.
pub fn collect_move_files(from: &Path) -> Result<Vec<MoveFile>, StoreError> {
    let metadata = fs::metadata(from).map_err(|error| io_failure(from, error))?;
    if !metadata.is_dir() {
        return Err(validation("Choose a folder, not a file."));
    }
    let mut files = Vec::new();
    walk_files(from, Path::new(""), &mut files)?;
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(files)
}

fn existing_ancestor(path: &Path) -> PathBuf {
    let mut current = path.to_path_buf();
    loop {
        if current.exists() {
            return current;
        }
        match current.parent() {
            Some(parent) if parent != current => current = parent.to_path_buf(),
            _ => return current,
        }
    }
}

/// Free bytes available for a folder, via `df -kP` on Unix. Returns 0 when
/// the value cannot be determined.
pub fn free_bytes(path: &Path) -> u64 {
    #[cfg(unix)]
    {
        let existing = existing_ancestor(path);
        let Ok(output) = std::process::Command::new("df")
            .arg("-kP")
            .arg(&existing)
            .output()
        else {
            return 0;
        };
        if !output.status.success() {
            return 0;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let Some(last) = text.lines().last() else {
            return 0;
        };
        let columns: Vec<&str> = last.split_whitespace().collect();
        if columns.len() < 4 {
            return 0;
        }
        columns[3]
            .parse::<u64>()
            .ok()
            .and_then(|blocks| blocks.checked_mul(1024))
            .unwrap_or(0)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        0
    }
}

/// True when `from` and `to` sit on the same filesystem (so a move does not
/// need extra space).
pub fn same_drive(from: &Path, to: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let from = fs::metadata(existing_ancestor(from))
            .map(|metadata| metadata.dev())
            .ok();
        let to = fs::metadata(existing_ancestor(to))
            .map(|metadata| metadata.dev())
            .ok();
        match (from, to) {
            (Some(left), Some(right)) => left == right,
            _ => true,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (from, to);
        true
    }
}

/// Plan a move: every regular file under `from`, total bytes, whether the
/// destination is on the same drive, free space and extra space needed.
pub fn plan_models_move(from: &Path, to: &Path) -> Result<MovePlan, StoreError> {
    let files = collect_move_files(from)?;
    let total_bytes: u64 = files.iter().map(|file| file.bytes).sum();
    let same = same_drive(from, to);
    let needed_bytes = if same { 0 } else { total_bytes };
    Ok(MovePlan {
        total_bytes,
        files,
        same_drive: same,
        free_bytes: free_bytes(to),
        needed_bytes,
    })
}

pub fn read_journal(path: &Path) -> Option<MoveJournal> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str::<MoveJournal>(&text).ok()
}

fn write_journal(path: &Path, journal: &MoveJournal) -> Result<(), StoreError> {
    let value = serde_json::to_value(journal)?;
    atomic_write_json(path, &value)
}

fn target_temp(target: &Path) -> PathBuf {
    let name = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model");
    target.with_file_name(format!("{name}.models-move-part"))
}

fn move_one(source: &Path, target: &Path) -> Result<u64, StoreError> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|error| io_failure(parent, error))?;
    }
    let temp = target_temp(target);
    let _ = fs::remove_file(&temp);
    if source.exists() {
        let source_size = fs::metadata(source)
            .map_err(|error| io_failure(source, error))?
            .len();
        if target.exists()
            && fs::metadata(target)
                .map(|metadata| metadata.len() == source_size)
                .unwrap_or(false)
        {
            fs::remove_file(source).map_err(|error| io_failure(source, error))?;
            return Ok(source_size);
        }
        fs::copy(source, &temp).map_err(|error| io_failure(&temp, error))?;
        if let Ok(file) = fs::OpenOptions::new().write(true).open(&temp) {
            let _ = file.sync_all();
        }
        fs::rename(&temp, target).map_err(|error| io_failure(target, error))?;
        let copied = fs::metadata(target)
            .map_err(|error| io_failure(target, error))?
            .len();
        if copied != source_size {
            let _ = fs::remove_file(target);
            return Err(validation(format!(
                "Copying {} was incomplete. Nothing was lost; try again.",
                source.display()
            )));
        }
        fs::remove_file(source).map_err(|error| io_failure(source, error))?;
        Ok(copied)
    } else if target.exists() {
        fs::metadata(target)
            .map(|metadata| metadata.len())
            .map_err(|error| io_failure(target, error))
    } else {
        Err(validation(format!(
            "{} is missing. Nothing was lost; try again.",
            source.display()
        )))
    }
}

fn outcome(journal: &MoveJournal) -> MoveOutcome {
    let moved = journal
        .moved
        .iter()
        .filter(|entry| entry.status == "moved")
        .count();
    MoveOutcome {
        done: moved == journal.moved.len(),
        from: journal.from.clone(),
        to: journal.to.clone(),
        moved,
        remaining: journal.moved.len() - moved,
        bytes: journal
            .moved
            .iter()
            .filter(|entry| entry.status == "moved")
            .map(|entry| entry.bytes)
            .sum(),
    }
}

/// Start a move. `interrupt_after` stops after that many files and leaves the
/// journal in the `moving` state (used by tests and interruption recovery; the
/// HTTP callers pass `None`). On success the journal file is removed.
pub fn perform_models_move(
    journal_path: &Path,
    from: &Path,
    to: &Path,
    interrupt_after: Option<usize>,
) -> Result<MoveOutcome, StoreError> {
    if read_journal(journal_path).is_some() {
        return Err(validation("Finish or leave the interrupted move first."));
    }
    let plan = plan_models_move(from, to)?;
    if !plan.same_drive && plan.free_bytes < plan.needed_bytes {
        return Err(validation(
            "There is not enough free space in the new folder for your models.",
        ));
    }
    fs::create_dir_all(to).map_err(|error| io_failure(to, error))?;
    let journal = MoveJournal {
        state: "moving".into(),
        from: from.to_string_lossy().into_owned(),
        to: to.to_string_lossy().into_owned(),
        moved: plan
            .files
            .into_iter()
            .map(|file| MoveEntry {
                path: file.path,
                bytes: file.bytes,
                status: "pending".into(),
            })
            .collect(),
        started_at: now_iso8601(),
        error: None,
    };
    write_journal(journal_path, &journal)?;
    resume_models_move(journal_path, interrupt_after)
}

/// Continue the journaled move from its first `pending` entry.
pub fn resume_models_move(
    journal_path: &Path,
    interrupt_after: Option<usize>,
) -> Result<MoveOutcome, StoreError> {
    let mut journal =
        read_journal(journal_path).ok_or_else(|| validation("No move was interrupted."))?;
    if journal.state == "done" {
        return Ok(outcome(&journal));
    }
    let from = PathBuf::from(&journal.from);
    let to = PathBuf::from(&journal.to);
    let mut processed = 0_usize;
    let mut failure: Option<StoreError> = None;
    for index in 0..journal.moved.len() {
        if journal.moved[index].status == "moved" {
            continue;
        }
        if let Some(limit) = interrupt_after {
            if processed >= limit {
                break;
            }
        }
        let relative = journal.moved[index].path.clone();
        let source = from.join(&relative);
        let target = to.join(&relative);
        match move_one(&source, &target) {
            Ok(_) => {
                journal.moved[index].status = "moved".into();
            }
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
        processed += 1;
        let _ = write_journal(journal_path, &journal);
    }
    if let Some(error) = failure {
        journal.state = "failed".into();
        journal.error = Some(error.to_string());
        let _ = write_journal(journal_path, &journal);
        return Err(error);
    }
    let result = outcome(&journal);
    if result.done {
        journal.state = "done".into();
        let _ = write_journal(journal_path, &journal);
        let _ = fs::remove_file(journal_path);
    } else {
        let _ = write_journal(journal_path, &journal);
    }
    Ok(result)
}

/// Undo a partial or failed move: put every moved file back under `from`,
/// remove target copies (including a copy finished just before an unclean
/// stop) and delete the journal. Returns how many target files were removed
/// and how many source files were restored.
pub fn rollback_models_move(journal_path: &Path) -> Result<RollbackOutcome, StoreError> {
    let journal =
        read_journal(journal_path).ok_or_else(|| validation("No move was interrupted."))?;
    let from = PathBuf::from(&journal.from);
    let to = PathBuf::from(&journal.to);
    let mut removed = 0_usize;
    let mut restored = 0_usize;
    for entry in &journal.moved {
        let source = from.join(&entry.path);
        let target = to.join(&entry.path);
        let temp = target_temp(&target);
        let _ = fs::remove_file(&temp);
        if source.exists() {
            if target.exists() {
                fs::remove_file(&target).map_err(|error| io_failure(&target, error))?;
                removed += 1;
            }
            continue;
        }
        if target.exists() {
            if let Some(parent) = source.parent() {
                fs::create_dir_all(parent).map_err(|error| io_failure(parent, error))?;
            }
            let temp_source = target_temp(&source);
            let _ = fs::remove_file(&temp_source);
            fs::copy(&target, &temp_source).map_err(|error| io_failure(&temp_source, error))?;
            if let Ok(file) = fs::OpenOptions::new().write(true).open(&temp_source) {
                let _ = file.sync_all();
            }
            fs::rename(&temp_source, &source).map_err(|error| io_failure(&source, error))?;
            fs::remove_file(&target).map_err(|error| io_failure(&target, error))?;
            removed += 1;
            restored += 1;
        }
    }
    let _ = fs::remove_file(journal_path);
    Ok(RollbackOutcome {
        done: true,
        folder: journal.from,
        partial: journal.to,
        removed,
        restored,
    })
}

/// Read an unfinished journal as the `/api/native/models-folder/interrupted`
/// response, or `None` when nothing is pending.
pub fn interrupted_move(path: &Path) -> Option<InterruptedMove> {
    let journal = read_journal(path)?;
    if journal.state == "done" {
        return None;
    }
    let moved_count = journal
        .moved
        .iter()
        .filter(|entry| entry.status == "moved")
        .count();
    Some(InterruptedMove {
        remaining: journal.moved.len() - moved_count,
        moved_count,
        journal,
    })
}

/// JSON form used by the HTTP responses (kept typed through serialization).
pub fn journal_json(path: &Path) -> Option<Value> {
    interrupted_move(path).and_then(|interrupted| serde_json::to_value(interrupted).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "bitinf-host-move-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn make_files(root: &Path, files: &[(&str, &[u8])]) {
        for (name, bytes) in files {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
    }

    #[test]
    fn move_interrupt_resume_moves_every_file() {
        let dir = temp_dir();
        let from = dir.join("old");
        let to = dir.join("new");
        let journal = dir.join("models-move.json");
        let legacy_file = format!("c.{}", crate::compat::MODEL_EXTENSION);
        make_files(
            &from,
            &[
                ("a.gguf", b"aaaa"),
                ("sub/b.gguf", b"bbbbbbbb"),
                (legacy_file.as_str(), b"cc"),
            ],
        );
        let plan = plan_models_move(&from, &to).unwrap();
        assert_eq!(plan.total_bytes, 14);
        assert_eq!(plan.files.len(), 3);
        assert!(plan.same_drive);

        let outcome = perform_models_move(&journal, &from, &to, Some(1)).unwrap();
        assert!(!outcome.done);
        assert_eq!(outcome.moved, 1);
        assert_eq!(outcome.remaining, 2);
        let interrupted = interrupted_move(&journal).unwrap();
        assert_eq!(interrupted.remaining, 2);
        assert_eq!(interrupted.moved_count, 1);
        assert_eq!(interrupted.journal.from, from.to_string_lossy());

        let resumed = resume_models_move(&journal, None).unwrap();
        assert!(resumed.done);
        assert_eq!(resumed.moved, 3);
        assert_eq!(resumed.bytes, 14);
        assert!(!journal.exists());
        assert!(!from.join("a.gguf").exists());
        assert!(!from.join("sub/b.gguf").exists());
        assert_eq!(fs::read(to.join("a.gguf")).unwrap(), b"aaaa");
        assert_eq!(fs::read(to.join("sub/b.gguf")).unwrap(), b"bbbbbbbb");
        assert_eq!(fs::read(to.join(&legacy_file)).unwrap(), b"cc");
        assert!(interrupted_move(&journal).is_none());
    }

    #[test]
    fn rollback_restores_moved_files_and_cleans_target_copies() {
        let dir = temp_dir();
        let from = dir.join("old");
        let to = dir.join("new");
        let journal = dir.join("models-move.json");
        make_files(&from, &[("a.gguf", b"aaaa"), ("b.gguf", b"bbbbbbbb")]);
        perform_models_move(&journal, &from, &to, Some(1)).unwrap();
        // Simulate a copy that completed just before the journal learned it.
        fs::write(to.join("b.gguf"), b"bbbbbbbb").unwrap();
        assert!(interrupted_move(&journal).is_some());
        let rollback = rollback_models_move(&journal).unwrap();
        assert!(rollback.done);
        assert_eq!(rollback.folder, from.to_string_lossy());
        assert_eq!(rollback.partial, to.to_string_lossy());
        assert_eq!(rollback.removed, 2);
        assert_eq!(rollback.restored, 1);
        assert!(!journal.exists());
        assert_eq!(fs::read(from.join("a.gguf")).unwrap(), b"aaaa");
        assert_eq!(fs::read(from.join("b.gguf")).unwrap(), b"bbbbbbbb");
        assert!(!to.join("a.gguf").exists());
        assert!(!to.join("b.gguf").exists());
        assert!(rollback_models_move(&journal).is_err());
    }

    #[test]
    fn move_refuses_when_journal_exists_and_leaves_nothing_from_old() {
        let dir = temp_dir();
        let from = dir.join("old");
        let to = dir.join("new");
        let journal = dir.join("models-move.json");
        make_files(&from, &[("a.gguf", b"aaaa")]);
        perform_models_move(&journal, &from, &to, None).unwrap();
        assert!(!journal.exists());
        fs::write(from.join("b.gguf"), b"bb").unwrap();
        perform_models_move(&journal, &from, &to, Some(0)).unwrap();
        // The second move put a journal back; a third start is refused.
        fs::write(from.join("c.gguf"), b"cc").unwrap();
        let error = perform_models_move(&journal, &from, &to, None).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Finish or leave the interrupted move first."
        );
    }
}
