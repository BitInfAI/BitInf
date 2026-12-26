//! `bitinf components [list]`: read-only inventory of local engine component
//! package folders and their `engine-component.json` manifests.
//!
//! Reference: legacy `4f07a6b18` `legacy_control/engine_component.py`
//! (`scan`, `read_manifest`, `verify`) and the `components` command family in
//! `legacy_cli/cli.py`. Discovery uses the control crate's
//! `inspect_extra::scan_component_packages`; optional quick/full integrity
//! verification uses `inspect_extra::verify_component_package`. Nothing is
//! downloaded, selected, executed, or written.

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect_extra::{
    scan_component_packages, verify_component_package, ComponentPackage, PackageScan,
    PackageVerifyMode, BITINF_ENGINE_COMPONENT_ID,
};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{finish, json_compact, CmdError, CmdResult, OutputFormat, SCHEMA_VERSION};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ComponentsAction {
    /// List local package folders and manifests (default)
    List,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum VerifyArg {
    /// Do not hash package files
    None,
    /// Hash the entrypoint and check every listed file's size (legacy quick)
    Quick,
    /// Hash every listed file (legacy full)
    Full,
}

/// Arguments for `bitinf components`.
#[derive(Debug, Args)]
#[command(
    after_help = "Read-only. Not implemented: component download, engine selection/start, signature verification."
)]
pub struct ComponentsArgs {
    /// Optional action: list (default)
    #[arg(value_enum)]
    action: Option<ComponentsAction>,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    /// Verify package integrity while listing
    #[arg(long, value_enum, default_value_t = VerifyArg::None)]
    verify: VerifyArg,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

fn shape_component_id(shape: &str) -> String {
    if shape == "inkling2" {
        format!("{}-inkling", crate::a5_common::legacy_name())
    } else {
        format!(
            "{}-{}",
            crate::a5_common::legacy_name(),
            shape.replace('_', "-")
        )
    }
}

fn verify_mode(value: VerifyArg) -> Option<PackageVerifyMode> {
    match value {
        VerifyArg::None => None,
        VerifyArg::Quick => Some(PackageVerifyMode::Quick),
        VerifyArg::Full => Some(PackageVerifyMode::Full),
    }
}

fn package_row(
    kind: &str,
    shape: Option<&str>,
    package: &ComponentPackage,
    mode: Option<PackageVerifyMode>,
) -> (Value, bool) {
    let (verified, error) = match mode {
        None => ("not_checked", None),
        Some(mode) => match verify_component_package(package, mode) {
            Ok(()) => ("ok", None),
            Err(problem) => ("failed", Some(problem.to_string())),
        },
    };
    let row = json!({
        "kind": kind,
        "shape": shape,
        "folder": package.root.to_string_lossy(),
        "id": package.id,
        "version": package.version,
        "platform": package.platform,
        "backend": package.backend,
        "entrypoint": package.entrypoint,
        "files": package.files.len(),
        "archs": package.archs,
        "min_driver": package.min_driver,
        "min_runtime": package.min_runtime,
        "build_id": package.build_id,
        "variant": package.variant,
        "local": package.local,
        "has_signature": package.has_signature,
        "verified": verified,
        "verify_error": error,
    });
    (row, verified != "failed")
}

fn collect_scan(
    scan: &PackageScan,
    kind: &str,
    shape: Option<&str>,
    mode: Option<PackageVerifyMode>,
    rows: &mut Vec<Value>,
    problems: &mut Vec<Value>,
) -> bool {
    let mut ok = true;
    for package in &scan.packages {
        let (row, verified_ok) = package_row(kind, shape, package, mode);
        ok &= verified_ok;
        rows.push(row);
    }
    for problem in &scan.problems {
        ok = false;
        problems.push(json!({
            "folder": problem.folder.to_string_lossy(),
            "message": problem.problem.to_string(),
        }));
    }
    ok
}

fn build_report(platform: &Platform, args: &ComponentsArgs) -> CmdResult<(Value, String, u8)> {
    let raw_dir = args
        .components_dir
        .clone()
        .unwrap_or_else(|| discovery::components_dir(platform));
    let root = discovery::expand_tilde(&raw_dir, platform);
    let mode = verify_mode(args.verify);
    let mut rows = Vec::new();
    let mut problems = Vec::new();
    let exists = match fs::symlink_metadata(&root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(CmdError::data(format!(
                    "components folder {} must be a directory",
                    root.display()
                )));
            }
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(CmdError::data(format!(
                "could not inspect components folder {}: {error}",
                root.display()
            )))
        }
    };
    let mut ok = true;
    let mut shape_names = Vec::new();
    if exists {
        let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
        ok &= collect_scan(&scan, "engine", None, mode, &mut rows, &mut problems);

        let shapes_dir = root.join("shapes");
        if let Ok(entries) = fs::read_dir(&shapes_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let Some(name) = name.to_str() else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                let is_dir = fs::metadata(&path)
                    .map(|meta| meta.is_dir())
                    .unwrap_or(false);
                if is_dir {
                    shape_names.push(name.to_string());
                }
            }
        }
        shape_names.sort();
        for shape in &shape_names {
            let expected = shape_component_id(shape);
            let scan =
                scan_component_packages(&root.join("shapes").join(shape).join("engine"), &expected);
            ok &= collect_scan(&scan, "shape", Some(shape), mode, &mut rows, &mut problems);
        }
    }
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "components_dir": root.to_string_lossy(),
        "exists": exists,
        "verify": match args.verify {
            VerifyArg::None => "none",
            VerifyArg::Quick => "quick",
            VerifyArg::Full => "full",
        },
        "package_count": rows.len(),
        "packages": rows,
        "problems": problems,
        "unsupported_live": ["component download", "engine selection/start", "signature verification"],
    });
    let mut human = vec![format!("Components dir: {}", root.display())];
    if !exists {
        human.push("No installed component packages (directory does not exist)".to_string());
    } else {
        human.push(format!("Packages: {}", report["package_count"]));
        for row in report["packages"].as_array().into_iter().flatten() {
            let shape = row["shape"]
                .as_str()
                .map(|shape| format!(" shape={shape}"))
                .unwrap_or_default();
            let mut line = format!(
                "  {}  {}  {}  {}  {}{}  {}  verified={}",
                row["id"].as_str().unwrap_or(""),
                row["version"].as_str().unwrap_or(""),
                row["platform"].as_str().unwrap_or(""),
                row["backend"].as_str().unwrap_or(""),
                row["kind"].as_str().unwrap_or(""),
                shape,
                row["folder"].as_str().unwrap_or(""),
                row["verified"].as_str().unwrap_or(""),
            );
            if let Some(error) = row["verify_error"].as_str() {
                line.push_str(&format!("  error: {error}"));
            }
            human.push(line);
        }
        for problem in report["problems"].as_array().into_iter().flatten() {
            human.push(format!(
                "  problem  {}  {}",
                problem["folder"].as_str().unwrap_or(""),
                problem["message"].as_str().unwrap_or("")
            ));
        }
    }
    let code = if ok { 0 } else { 5 };
    Ok((report, human.join("\n"), code))
}

fn execute_components<W: Write, E: Write>(
    platform: &Platform,
    args: ComponentsArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let result: CmdResult<(String, u8)> =
        build_report(platform, &args).and_then(|(report, human, code)| {
            let text = match output {
                OutputFormat::Human => human,
                OutputFormat::Json => json_compact(&report)?,
            };
            Ok((text, code))
        });
    finish(result, output, stdout, stderr)
}

/// Run `bitinf components`.
pub fn run(args: ComponentsArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_components(
        &platform,
        args,
        &mut stdout,
        &mut stderr,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use serde_json::{json, Value};
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "bitinf-a5-components-{label}-{}-{id}",
                process::id()
            ));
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

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_components(args: ComponentsArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_components(&platform(), args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn lists_installed_engine_package_and_verifies_it() {
        let temp = TempDir::new("engine");
        let package_dir = temp.path().join("engine").join("0.1.45-linux-x86_64-cpu");
        fs::create_dir_all(&package_dir).unwrap();
        let program = package_dir.join("engine-bin");
        fs::write(&program, b"engine-bin").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let digest = bitinf_control::feed_fetch::sha256_hex(b"engine-bin");
        fs::write(
            package_dir.join("engine-component.json"),
            serde_json::to_string(&json!({
                "schema_version": 2,
                "id": crate::a5_common::legacy_dash("engine"),
                "version": "0.1.45",
                "platform": "linux-x86_64",
                "backend": "cpu",
                "entrypoint": "engine-bin",
                "build_id": "fixture",
                "archs": [],
                "files": [{"path": "engine-bin", "sha256": digest, "bytes": 10}],
            }))
            .unwrap(),
        )
        .unwrap();

        let (code, stdout, stderr) = run_components(ComponentsArgs {
            action: Some(ComponentsAction::List),
            components_dir: Some(temp.path().to_path_buf()),
            verify: VerifyArg::Quick,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["exists"], true);
        assert_eq!(value["package_count"], 1);
        assert_eq!(
            value["packages"][0]["id"],
            crate::a5_common::legacy_dash("engine")
        );
        assert_eq!(value["packages"][0]["verified"], "ok");
        assert_eq!(value["problems"], json!([]));
    }

    #[test]
    fn missing_components_dir_is_an_empty_inventory_and_bad_manifest_is_reported() {
        let temp = TempDir::new("missing");
        let (code, stdout, _stderr) = run_components(ComponentsArgs {
            action: None,
            components_dir: Some(temp.path().join("absent")),
            verify: VerifyArg::None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["exists"], false);
        assert_eq!(value["package_count"], 0);

        let broken = temp.path().join("engine").join("broken");
        fs::create_dir_all(&broken).unwrap();
        fs::write(broken.join("engine-component.json"), "{not json").unwrap();
        let (code, stdout, _stderr) = run_components(ComponentsArgs {
            action: None,
            components_dir: Some(temp.path().to_path_buf()),
            verify: VerifyArg::None,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["problems"].as_array().unwrap().len(), 1);
    }
}
