//! Embed the Windows icon, application manifest and version resource on
//! Windows targets. No Rust dependencies are needed: MSVC uses the Windows
//! SDK `rc.exe` and GNU targets use `windres` when available. Targets without
//! either resource compiler build without Windows resources.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icons/icon.ico");
    println!("cargo:rerun-if-changed=../../scripts/desktop/windows/bitinf-desktop.exe.manifest");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_gnu = target_env == "gnu";
    let is_msvc = target_env == "msvc";
    if !is_gnu && !is_msvc {
        println!("cargo:warning=Windows resources skipped for unsupported toolchain {target_env}");
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let icon = manifest_dir.join("assets/icons/icon.ico");
    let manifest = manifest_dir.join("../../scripts/desktop/windows/bitinf-desktop.exe.manifest");
    if !icon.is_file() || !manifest.is_file() {
        println!(
            "cargo:warning=Windows icon or manifest missing; building without embedded resources"
        );
        return;
    }

    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_owned());
    let mut parts = version
        .split('.')
        .map(|part| part.parse::<u16>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    let patch = parts.next().unwrap_or(0);

    let icon_path = icon.to_string_lossy().replace('\\', "/");
    let manifest_path = manifest.to_string_lossy().replace('\\', "/");
    let rc = format!(
        r#"1 ICON "{icon_path}"
1 24 "{manifest_path}"

1 VERSIONINFO
FILEVERSION {major},{minor},{patch},0
PRODUCTVERSION {major},{minor},{patch},0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "BitInf contributors\0"
      VALUE "FileDescription", "BitInf Desktop\0"
      VALUE "FileVersion", "{version}\0"
      VALUE "InternalName", "bitinf-desktop\0"
      VALUE "OriginalFilename", "bitinf-desktop.exe\0"
      VALUE "ProductName", "BitInf\0"
      VALUE "ProductVersion", "{version}\0"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#
    );
    let rc_path = out_dir.join("bitinf-desktop.rc");
    if let Err(error) = fs::write(&rc_path, rc) {
        println!("cargo:warning=could not write Windows resource script: {error}");
        return;
    }
    if is_msvc {
        let resource = out_dir.join("bitinf-desktop-resource.res");
        let mut candidates: Vec<OsString> = Vec::new();
        if let Some(rc_env) = env::var_os("RC") {
            candidates.push(rc_env);
        }
        candidates.push(OsString::from("rc.exe"));
        candidates.push(OsString::from("rc"));
        candidates.extend(find_msvc_resource_compilers());
        for candidate in candidates {
            if candidate.is_empty() {
                continue;
            }
            let output = Command::new(&candidate)
                .arg("/nologo")
                .arg("/fo")
                .arg(&resource)
                .arg(&rc_path)
                .output();
            match output {
                Ok(output) if output.status.success() => {
                    println!("cargo:rustc-link-arg-bins={}", resource.display());
                    println!("cargo:rerun-if-changed={}", rc_path.display());
                    return;
                }
                Ok(output) => {
                    println!(
                        "cargo:warning=rc {} failed: {}",
                        candidate.to_string_lossy(),
                        String::from_utf8_lossy(&output.stderr).trim()
                    );
                }
                Err(_) => {}
            }
        }
        println!(
            "cargo:warning=MSVC rc.exe not found; building without embedded Windows icon/manifest/version"
        );
        return;
    }
    let object = out_dir.join("bitinf-desktop-resource.o");
    let candidates: [OsString; 3] = [
        env::var_os("WINDRES").unwrap_or_default(),
        OsString::from("x86_64-w64-mingw32-windres"),
        OsString::from("windres"),
    ];
    for candidate in candidates {
        if candidate.is_empty() {
            continue;
        }
        let output = Command::new(&candidate)
            .arg("--input")
            .arg(&rc_path)
            .arg("--output")
            .arg(&object)
            .arg("--input-format=rc")
            .arg("--output-format=coff")
            .output();
        match output {
            Ok(output) if output.status.success() => {
                println!("cargo:rustc-link-arg-bins={}", object.display());
                return;
            }
            Ok(output) => {
                println!(
                    "cargo:warning=windres {} failed: {}",
                    candidate.to_string_lossy(),
                    String::from_utf8_lossy(&output.stderr).trim()
                );
            }
            Err(_) => {}
        }
    }
    println!(
        "cargo:warning=windres not found; building without embedded Windows icon/manifest/version"
    );
}

/// Find `rc.exe` under the Windows SDK when the build is launched outside a
/// Visual Studio developer prompt. Newest installed SDK version is preferred.
fn find_msvc_resource_compilers() -> Vec<OsString> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(sdk) = env::var_os("WindowsSdkDir") {
        roots.push(PathBuf::from(sdk).join("bin"));
    }
    if let Some(program_files) = env::var_os("ProgramFiles(x86)") {
        roots.push(PathBuf::from(program_files).join("Windows Kits/10/bin"));
    }
    if let Some(program_files) = env::var_os("ProgramFiles") {
        roots.push(PathBuf::from(program_files).join("Windows Kits/10/bin"));
    }
    let arch = if env::var("TARGET")
        .map(|t| t.starts_with("aarch64"))
        .unwrap_or(false)
    {
        "arm64"
    } else if env::var("TARGET")
        .map(|t| t.starts_with("i686"))
        .unwrap_or(false)
    {
        "x86"
    } else {
        "x64"
    };
    let mut found = Vec::new();
    for root in roots {
        let mut versions: Vec<PathBuf> = fs::read_dir(&root)
            .map(|entries| {
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir())
                    .collect()
            })
            .unwrap_or_default();
        versions.sort();
        for version in versions.into_iter().rev() {
            let candidate = version.join(arch).join("rc.exe");
            if candidate.is_file() {
                found.push(candidate.into_os_string());
            }
        }
    }
    found
}
