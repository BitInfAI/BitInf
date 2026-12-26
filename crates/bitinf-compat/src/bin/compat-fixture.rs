//! Deterministic child process used by the bitinf-compat tests.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

fn expand_legacy(text: &str) -> String {
    text.replace("@LEGACY@", bitinf_compat::legacy_command_name())
        .replace("@LEGACY_CAP@", bitinf_compat::legacy_display_name())
        .replace(
            "@LEGACY_UPPER@",
            &bitinf_compat::legacy_command_name().to_ascii_uppercase(),
        )
}

fn read_golden(name: &str) -> io::Result<Vec<u8>> {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let local = crate_dir.join("tests/cases").join(name);
    if local.is_file() {
        let text = fs::read_to_string(&local)?;
        return Ok(expand_legacy(&text).into_bytes());
    }
    fs::read(crate_dir.join("../../tests/golden").join(name))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("golden") | Some("golden-corrupt") => {
            let Some(name) = args.get(1) else {
                return usage("golden needs a file name");
            };
            let mut bytes = match read_golden(name) {
                Ok(bytes) => bytes,
                Err(error) => return usage(&format!("golden: {error}")),
            };
            if args[0] == "golden-corrupt" {
                bytes.push(b'!');
            }
            emit(&bytes, b"", 0)
        }
        Some("emit") => {
            let (Some(stdout), Some(stderr), Some(code)) = (args.get(1), args.get(2), args.get(3))
            else {
                return usage("emit needs <stdout> <stderr> <exit-code>");
            };
            let Ok(code) = code.parse::<u8>() else {
                return usage(&format!("emit: invalid exit code {code:?}"));
            };
            emit(stdout.as_bytes(), stderr.as_bytes(), code)
        }
        Some("stdin-echo") => {
            let mut bytes = Vec::new();
            if let Err(error) = io::stdin().read_to_end(&mut bytes) {
                return usage(&format!("stdin-echo: {error}"));
            }
            emit(&bytes, b"", 0)
        }
        Some("raw-bytes") => emit(&[0x00, 0xff, b'\n', b'h', b'i'], b"", 0),
        _ => usage("usage: compat-fixture <golden|golden-corrupt|emit|stdin-echo|raw-bytes> ..."),
    }
}

fn emit(stdout: &[u8], stderr: &[u8], code: u8) -> ExitCode {
    let mut out = io::stdout().lock();
    let mut err = io::stderr().lock();
    let _ = out.write_all(stdout).and_then(|()| out.flush());
    let _ = err.write_all(stderr).and_then(|()| err.flush());
    ExitCode::from(code)
}

fn usage(message: &str) -> ExitCode {
    eprintln!("compat-fixture: {message}");
    ExitCode::from(2)
}
