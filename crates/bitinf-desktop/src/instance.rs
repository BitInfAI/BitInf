//! Single-instance lock for the desktop shell.
//!
//! One `bitinf-desktop` process owns the local server/window. The lock is an
//! advisory whole-file lock (`std::fs::File::try_lock`, flock on Unix and
//! `LockFileEx` on Windows) on a per-user file in the OS temp directory, so a
//! crashed process releases it automatically. The owning process publishes the
//! URL it is serving into a sibling `*.url` file (not the locked file, because
//! a byte-range lock on Windows can block reads of the locked bytes); a second
//! instance reads that URL and opens it in the system browser instead of
//! starting a second server or engine.
//!
//! A second instance also writes a nonce to a sibling `*.focus` file. The
//! primary native window polls that file and focuses/unminimizes itself, which
//! gives a small cross-platform second-instance focus signal without sockets
//! or platform-specific window enumeration.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static FOCUS_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Outcome of trying to become the single running instance.
#[derive(Debug)]
pub enum AcquireOutcome {
    /// This process owns the lock; keep the guard alive for its lifetime.
    Acquired(SingleInstance),
    /// Another process owns the lock. `Some(url)` is the URL it published.
    AlreadyRunning(Option<String>),
}

/// Held for the life of the primary instance. Dropping it releases the lock.
#[derive(Debug)]
pub struct SingleInstance {
    _file: File,
    path: PathBuf,
    url_path: PathBuf,
    focus_path: PathBuf,
}

impl Drop for SingleInstance {
    fn drop(&mut self) {
        // Keep the lock file itself: unlinking a held lock file lets another
        // process create a fresh file and acquire a second "single" instance.
        let _ = std::fs::remove_file(&self.url_path);
        let _ = std::fs::remove_file(&self.focus_path);
    }
}

/// Per-user lock file path in the OS temp directory.
pub fn lock_path() -> PathBuf {
    std::env::temp_dir().join(format!("bitinf-desktop-{}.lock", user_tag()))
}

fn url_path_for(lock: &Path) -> PathBuf {
    lock.with_extension("url")
}

fn focus_path_for(lock: &Path) -> PathBuf {
    lock.with_extension("focus")
}

fn user_tag() -> String {
    let raw = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_else(|_| "user".to_owned());
    let sanitized: String = raw
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
        .take(32)
        .collect();
    if sanitized.is_empty() {
        "user".to_owned()
    } else {
        sanitized
    }
}

/// Try to become the single running instance using the per-user lock file.
pub fn acquire() -> Result<AcquireOutcome, String> {
    acquire_at(&lock_path())
}

/// Ask the primary instance to focus its window by writing a fresh nonce to
/// the per-user focus file. Safe to call when no primary is listening.
pub fn request_focus() -> Result<(), String> {
    request_focus_at(&focus_path_for(&lock_path()))
}

fn request_focus_at(path: &Path) -> Result<(), String> {
    let nonce = format!(
        "{}-{}\n",
        std::process::id(),
        FOCUS_COUNTER.fetch_add(1, Ordering::SeqCst)
    );
    let mut options = OpenOptions::new();
    options.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .map_err(|error| format!("could not open focus file {}: {error}", path.display()))?;
    file.write_all(nonce.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|error| format!("could not request focus via {}: {error}", path.display()))
}

fn acquire_at(path: &Path) -> Result<AcquireOutcome, String> {
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(|error| format!("could not open instance lock {}: {error}", path.display()))?;
    let url_path = url_path_for(path);
    let focus_path = focus_path_for(path);

    match file.try_lock() {
        Ok(()) => {
            // Drop a stale URL/focus signal left by a crashed/previous owner
            // before anyone can observe it as belonging to this new instance.
            let _ = std::fs::remove_file(&url_path);
            let _ = std::fs::remove_file(&focus_path);
            Ok(AcquireOutcome::Acquired(SingleInstance {
                _file: file,
                path: path.to_path_buf(),
                url_path,
                focus_path,
            }))
        }
        Err(TryLockError::WouldBlock) => {
            let url = std::fs::read_to_string(&url_path).unwrap_or_default();
            let url = url.trim();
            Ok(AcquireOutcome::AlreadyRunning(
                (!url.is_empty()).then(|| url.to_owned()),
            ))
        }
        Err(TryLockError::Error(error)) => Err(format!(
            "could not lock instance file {}: {error}",
            path.display()
        )),
    }
}

impl SingleInstance {
    /// Publish the URL the primary instance is serving so a second instance
    /// can open it in the system browser.
    pub fn publish_url(&mut self, url: &str) -> Result<(), String> {
        let mut options = OpenOptions::new();
        options.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&self.url_path).map_err(|error| {
            format!(
                "could not open instance URL file {}: {error}",
                self.url_path.display()
            )
        })?;
        file.write_all(url.as_bytes())
            .and_then(|()| file.flush())
            .map_err(|error| {
                format!(
                    "could not publish URL to instance file {}: {error}",
                    self.url_path.display()
                )
            })
    }

    /// Path of the lock file (useful for diagnostics/tests).
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// File the primary instance watches for second-instance focus requests.
    pub fn focus_path(&self) -> &Path {
        &self.focus_path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_lock(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "bitinf-desktop-instance-{label}-{}-{}.lock",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ))
    }

    #[test]
    fn second_instance_reads_published_url_and_drop_releases_lock() {
        let path = unique_lock("primary");
        let url_path = url_path_for(&path);
        let focus_path = focus_path_for(&path);
        let _ = std::fs::remove_file(&url_path);
        let _ = std::fs::remove_file(&focus_path);

        let mut first = match acquire_at(&path).expect("first acquire") {
            AcquireOutcome::Acquired(guard) => guard,
            AcquireOutcome::AlreadyRunning(url) => panic!("unexpected running instance {url:?}"),
        };
        assert_eq!(first.path(), path.as_path());
        assert_eq!(first.focus_path(), focus_path.as_path());
        assert!(matches!(
            acquire_at(&path).expect("second acquire"),
            AcquireOutcome::AlreadyRunning(None)
        ));

        first
            .publish_url("http://127.0.0.1:8123/")
            .expect("publish URL");
        match acquire_at(&path).expect("third acquire") {
            AcquireOutcome::AlreadyRunning(Some(url)) => {
                assert_eq!(url, "http://127.0.0.1:8123/");
            }
            other => panic!("expected published URL, got {other:?}"),
        }

        // A second instance's focus request is a fresh nonce each time.
        assert!(!focus_path.exists());
        request_focus_at(&focus_path).expect("first focus request");
        let first_nonce = std::fs::read_to_string(&focus_path).expect("read focus nonce");
        request_focus_at(&focus_path).expect("second focus request");
        let second_nonce = std::fs::read_to_string(&focus_path).expect("read focus nonce");
        assert!(!first_nonce.is_empty());
        assert_ne!(first_nonce, second_nonce);
        assert!(second_nonce.starts_with(&format!("{}-", std::process::id())));

        drop(first);
        // Dropping the primary removes its URL/focus files.
        assert!(!url_path.exists());
        assert!(!focus_path.exists());

        // A stale focus file is cleared by the next owner on acquire.
        std::fs::write(&focus_path, "stale-focus\n").expect("write stale focus");
        // flock release can be observed a hair later than File::drop on some
        // kernels under load; retry briefly instead of assuming instant release.
        let mut replacement = acquire_at(&path).expect("acquire after drop");
        for _ in 0..50 {
            if matches!(replacement, AcquireOutcome::Acquired(_)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            replacement = acquire_at(&path).expect("acquire after drop");
        }
        match replacement {
            AcquireOutcome::Acquired(guard) => {
                assert!(!focus_path.exists(), "acquire clears stale focus file");
                // The stale URL from the previous owner is cleared on acquire.
                assert!(matches!(
                    acquire_at(&path).expect("second acquire after replacement"),
                    AcquireOutcome::AlreadyRunning(None)
                ));
                drop(guard);
            }
            other => panic!("expected released lock, got {other:?}"),
        }
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(url_path);
        let _ = std::fs::remove_file(focus_path);
    }
}
