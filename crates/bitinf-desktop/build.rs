//! Embed the Windows icon, application manifest and version resource when
//! cross-compiling the GNU Windows target. No Rust dependencies are needed;
//! GNU windres (mingw-w64) is invoked when available. Other targets and
//! toolchains without windres simply build without Windows resources.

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
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu") {
        println!(
            "cargo:warning=Windows resources are only embedded for the GNU toolchain (windres unavailable for this target)"
        );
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
