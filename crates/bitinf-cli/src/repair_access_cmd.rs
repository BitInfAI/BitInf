//! `bitinf repair-access`: read-only, dry-run path/access check for legacy's
//! per-user data folders.
//!
//! Reference: legacy `4f07a6b18` `repair-access` in `legacy_cli/cli.py` and
//! `legacy_control/private_files.py` (`known_roots`, `repair_known_roots`).
//! The baseline repairs Windows ACLs; this port checks whether saved paths can
//! be listed/opened and reports failures without changing ownership, ACLs, or
//! file contents. Repair writes are an unsupported live action.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use clap::Args;
use serde_json::{json, Value};

use crate::a5_common::{
    connection_dir, finish, json_compact, profile_dir, CmdResult, OutputFormat, SCHEMA_VERSION,
};

const WALK_LIMIT: usize = 20_000;
const SKIP_DIRS: &[&str] = &[
    "models",
    "node_modules",
    "harness",
    "python",
    "host",
    "node",
    "control",
    "__pycache__",
    ".git",
];
const SKIP_SUFFIXES: &[&str] = &[
    ".gguf",
    ".part",
    ".bin",
    ".safetensors",
    ".zip",
    ".exe",
    ".dll",
];

/// Arguments for `bitinf repair-access`.
#[derive(Debug, Args)]
#[command(
    after_help = "Dry run only: no ownership or ACL changes. Windows ACL repair writes are not implemented."
)]
pub struct RepairAccessArgs {
    /// Check only this path (repeatable). Default: known legacy per-user data folders
    #[arg(long = "path", value_name = "PATH")]
    paths: Vec<PathBuf>,
    /// Explicit no-op marking the read-only dry run (the default and only mode)
    #[arg(long)]
    dry_run: bool,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

fn known_roots(platform: &Platform) -> CmdResult<Vec<PathBuf>> {
    let mut candidates = Vec::new();
    for key in ["APPDATA", "LOCALAPPDATA"] {
        if let Some(value) = platform.env_value(key) {
            candidates.push(PathBuf::from(value).join(crate::a5_common::legacy_title()));
        }
    }
    candidates.push(
        platform
            .home
            .join(format!(".{}", crate::a5_common::legacy_name())),
    );
    for suffix in [
        "HOME",
        "PROFILE_DIR",
        "RUNTIME_DIR",
        "STATE_DIR",
        "INSTALL_DIR",
    ] {
        let key = crate::a5_common::legacy_env(suffix);
        if let Some(value) = platform.env_value(&key) {
            candidates.push(discovery::expand_tilde(Path::new(value), platform));
        }
    }
    candidates.push(profile_dir(platform));
    candidates.push(connection_dir(platform)?);
    candidates.push(discovery::components_dir(platform));

    let mut seen = BTreeSet::new();
    let mut roots = Vec::new();
    for root in candidates {
        let key = root.to_string_lossy().into_owned();
        if seen.insert(key) && fs::symlink_metadata(&root).is_ok() {
            roots.push(root);
        }
    }
    roots.sort();
    Ok(roots)
}

struct Checker {
    checked: usize,
    failed: usize,
    skipped_symlinks: usize,
    skipped_files: usize,
    issues: Vec<Value>,
    roots: Vec<Value>,
}

impl Checker {
    fn issue(&mut self, path: &Path, message: impl Into<String>) {
        self.failed += 1;
        self.issues.push(json!({
            "path": path.to_string_lossy(),
            "message": message.into(),
        }));
    }

    fn check_file(&mut self, path: &Path, label: &str) {
        self.checked += 1;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if SKIP_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
            self.skipped_files += 1;
            return;
        }
        if let Err(error) = File::open(path) {
            self.issue(path, format!("could not open {label}: {error}"));
        }
    }

    fn walk_root(&mut self, root: &Path, explicit: bool) -> bool {
        let meta = match fs::symlink_metadata(root) {
            Ok(meta) => meta,
            Err(error) => {
                self.roots.push(json!({
                    "path": root.to_string_lossy(),
                    "exists": false,
                }));
                if explicit {
                    self.issue(root, format!("path cannot be inspected: {error}"));
                }
                return false;
            }
        };
        if meta.file_type().is_symlink() {
            self.skipped_symlinks += 1;
            self.roots.push(json!({
                "path": root.to_string_lossy(),
                "exists": true,
                "kind": "symlink",
                "skipped": true,
            }));
            return true;
        }
        if meta.is_file() {
            self.check_file(root, "path");
            self.roots.push(json!({
                "path": root.to_string_lossy(),
                "exists": true,
                "kind": "file",
            }));
            return true;
        }
        if !meta.is_dir() {
            self.roots.push(json!({
                "path": root.to_string_lossy(),
                "exists": true,
                "kind": "other",
            }));
            if explicit {
                self.issue(root, "path is neither a regular file nor a directory");
            }
            return false;
        }
        if let Err(error) = fs::read_dir(root) {
            self.roots.push(json!({
                "path": root.to_string_lossy(),
                "exists": true,
                "kind": "directory",
                "readable": false,
            }));
            self.issue(root, format!("could not list folder: {error}"));
            return false;
        }
        self.roots.push(json!({
            "path": root.to_string_lossy(),
            "exists": true,
            "kind": "directory",
            "readable": true,
        }));
        let mut stack = vec![root.to_path_buf()];
        while let Some(folder) = stack.pop() {
            let entries = match fs::read_dir(&folder) {
                Ok(entries) => entries,
                Err(error) => {
                    self.issue(&folder, format!("could not list folder: {error}"));
                    continue;
                }
            };
            let mut children: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
            children.sort();
            for child in children {
                if self.checked >= WALK_LIMIT {
                    return true;
                }
                self.checked += 1;
                let Ok(meta) = fs::symlink_metadata(&child) else {
                    self.issue(&child, "path cannot be inspected");
                    continue;
                };
                if meta.file_type().is_symlink() {
                    self.skipped_symlinks += 1;
                    continue;
                }
                if meta.is_dir() {
                    if let Err(error) = fs::read_dir(&child) {
                        self.issue(&child, format!("could not list folder: {error}"));
                        continue;
                    }
                    let name = child
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if !SKIP_DIRS.contains(&name.as_str()) {
                        stack.push(child);
                    }
                    continue;
                }
                if meta.is_file() {
                    self.checked -= 1;
                    self.check_file(&child, "file");
                } else {
                    self.issue(&child, "path is neither a regular file nor a directory");
                }
            }
        }
        true
    }
}

fn build_report(platform: &Platform, args: &RepairAccessArgs) -> CmdResult<(Value, String, u8)> {
    let _ = args.dry_run;
    let (roots, explicit) = if args.paths.is_empty() {
        (known_roots(platform)?, false)
    } else {
        (
            args.paths
                .iter()
                .map(|path| discovery::expand_tilde(path, platform))
                .collect::<Vec<_>>(),
            true,
        )
    };
    let mut checker = Checker {
        checked: 0,
        failed: 0,
        skipped_symlinks: 0,
        skipped_files: 0,
        issues: Vec::new(),
        roots: Vec::new(),
    };
    for root in &roots {
        checker.walk_root(root, explicit);
    }
    let ok = checker.failed == 0;
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "dry_run": true,
        "checked": checker.checked,
        "repaired": 0,
        "failed": checker.failed,
        "skipped_symlinks": checker.skipped_symlinks,
        "skipped_files": checker.skipped_files,
        "walk_limit": WALK_LIMIT,
        "roots": checker.roots,
        "issues": checker.issues,
        "unsupported_live": ["ACL/ownership repair writes", "elevated Windows token handling"],
    });
    let mut human = vec![
        format!(
            "checked {} entries, repaired 0, could not repair {} (dry run)",
            checker.checked, checker.failed
        ),
        "No files, ownership, or ACLs were changed.".to_string(),
    ];
    if roots.is_empty() {
        human.push(format!(
            "No {} data folders exist to check.",
            crate::a5_common::legacy_title()
        ));
    }
    for issue in &checker.issues {
        human.push(format!(
            "  {}  {}",
            issue["path"].as_str().unwrap_or(""),
            issue["message"].as_str().unwrap_or("")
        ));
    }
    Ok((report, human.join("\n"), if ok { 0 } else { 5 }))
}

fn execute_repair<W: Write, E: Write>(
    platform: &Platform,
    args: RepairAccessArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let result = build_report(platform, &args).and_then(|(report, human, code)| {
        let text = match output {
            OutputFormat::Human => human,
            OutputFormat::Json => json_compact(&report)?,
        };
        Ok((text, code))
    });
    finish(result, output, stdout, stderr)
}

/// Run `bitinf repair-access`.
pub fn run(args: RepairAccessArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_repair(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::env;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("bitinf-a5-repair-{label}-{}-{id}", process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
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

    fn platform(home: &Path) -> Platform {
        Platform::new(false, home, EnvMap::new())
    }

    fn run_repair_on(platform: &Platform, args: RepairAccessArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_repair(platform, args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    fn run_repair(args: RepairAccessArgs) -> (u8, String, String) {
        let temp_home = env::temp_dir();
        run_repair_on(&platform(&temp_home), args)
    }

    #[test]
    fn dry_run_checks_explicit_paths_and_reports_missing_without_repairing() {
        let temp = TempDir::new("explicit");
        let good = temp.path().join("readable.txt");
        fs::write(&good, "ok").unwrap();
        let (code, stdout, stderr) = run_repair(RepairAccessArgs {
            paths: vec![good.clone()],
            dry_run: true,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["dry_run"], true);
        assert_eq!(value["repaired"], 0);
        assert_eq!(value["checked"], 1);

        let missing = temp.path().join("missing-folder");
        let (code, stdout, _stderr) = run_repair(RepairAccessArgs {
            paths: vec![good, missing],
            dry_run: true,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["failed"], 1);
        assert_eq!(
            value["issues"][0]["path"],
            temp.path()
                .join("missing-folder")
                .to_string_lossy()
                .as_ref()
        );
    }

    #[test]
    fn default_roots_are_checked_and_dry_run_is_always_read_only() {
        let temp = TempDir::new("default");
        let bitinf_home = temp
            .path()
            .join(format!(".{}", crate::a5_common::legacy_name()));
        fs::create_dir_all(&bitinf_home).unwrap();
        fs::write(bitinf_home.join("readable.txt"), "ok").unwrap();
        let (code, stdout, stderr) = run_repair_on(
            &platform(temp.path()),
            RepairAccessArgs {
                paths: Vec::new(),
                dry_run: false,
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["dry_run"], true);
        assert_eq!(value["repaired"], 0);
        assert_eq!(value["checked"], 1);
        assert_eq!(value["roots"].as_array().unwrap().len(), 1);
        assert_eq!(
            value["roots"][0]["path"],
            bitinf_home.to_string_lossy().as_ref()
        );
    }
}
