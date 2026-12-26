//! Opening the Web UI with the operating system's default browser.
//!
//! This is used with `--browser`, on builds/targets without the native WebView
//! backend, and as the runtime fallback when the native window cannot be
//! created:
//!
//! * macOS: `open URL`
//! * Linux/BSD: `xdg-open URL`
//! * Windows: `cmd /C start "" URL`
//!
//! The launcher process keeps owning the local server while it waits for
//! Ctrl+C (or SIGTERM on Unix), then shuts the server down gracefully.

use std::process::{Command, Stdio};

/// Operating systems with a known system-browser opener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    MacOs,
    Linux,
    Windows,
    Other,
}

/// The platform this binary was compiled for.
pub const fn current_platform() -> Platform {
    if cfg!(target_os = "macos") {
        Platform::MacOs
    } else if cfg!(target_os = "windows") {
        Platform::Windows
    } else if cfg!(target_os = "linux")
        || cfg!(target_os = "freebsd")
        || cfg!(target_os = "openbsd")
    {
        Platform::Linux
    } else {
        Platform::Other
    }
}

/// Build the opener program and arguments for `url` on `platform`.
pub fn browser_command(platform: Platform, url: &str) -> Result<(String, Vec<String>), String> {
    match platform {
        Platform::MacOs => Ok(("open".to_owned(), vec![url.to_owned()])),
        Platform::Linux => Ok(("xdg-open".to_owned(), vec![url.to_owned()])),
        Platform::Windows => Ok((
            "cmd".to_owned(),
            vec![
                "/C".to_owned(),
                "start".to_owned(),
                String::new(),
                url.to_owned(),
            ],
        )),
        Platform::Other => Err(format!(
            "no system browser opener is known for this operating system; open {url} manually"
        )),
    }
}

/// Open `url` in the system browser.
pub fn open_in_browser(url: &str) -> Result<(), String> {
    let (program, args) = browser_command(current_platform(), url)?;
    let mut command = Command::new(&program);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
        .spawn()
        .map_err(|error| format!("could not start {program} for {url}: {error}"))?;
    eprintln!("bitinf-desktop: opened {url} in the system browser");
    Ok(())
}

/// Block until Ctrl+C, or SIGTERM/SIGHUP on Unix. The caller drops its
/// [`crate::server::LocalServer`] guard afterwards to shut down gracefully.
pub fn wait_for_shutdown() {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("bitinf-desktop: could not start the signal runtime: {error}");
            return;
        }
    };
    runtime.block_on(async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};

            let mut terminate = signal(SignalKind::terminate()).ok();
            let mut hangup = signal(SignalKind::hangup()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    match terminate.as_mut() {
                        Some(terminate) => {
                            terminate.recv().await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                _ = async {
                    match hangup.as_mut() {
                        Some(hangup) => {
                            hangup.recv().await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_commands_match_the_documented_platform_invocations() {
        assert_eq!(
            browser_command(Platform::MacOs, "http://127.0.0.1:8080/").expect("macOS opener"),
            ("open".to_owned(), vec!["http://127.0.0.1:8080/".to_owned()])
        );
        assert_eq!(
            browser_command(Platform::Linux, "http://127.0.0.1:8080/").expect("Linux opener"),
            (
                "xdg-open".to_owned(),
                vec!["http://127.0.0.1:8080/".to_owned()]
            )
        );
        assert_eq!(
            browser_command(Platform::Windows, "http://127.0.0.1:8080/").expect("Windows opener"),
            (
                "cmd".to_owned(),
                vec![
                    "/C".to_owned(),
                    "start".to_owned(),
                    String::new(),
                    "http://127.0.0.1:8080/".to_owned(),
                ]
            )
        );

        let error = browser_command(Platform::Other, "http://127.0.0.1:8080/")
            .expect_err("unknown platform has no opener");
        assert!(error.contains("http://127.0.0.1:8080/"), "{error}");
    }

    #[test]
    fn current_platform_is_one_of_the_known_targets() {
        let platform = current_platform();
        #[cfg(target_os = "macos")]
        assert_eq!(platform, Platform::MacOs);
        #[cfg(target_os = "windows")]
        assert_eq!(platform, Platform::Windows);
        #[cfg(target_os = "linux")]
        assert_eq!(platform, Platform::Linux);
    }
}
