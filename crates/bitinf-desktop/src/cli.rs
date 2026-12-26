//! Command-line surface for the desktop shell and the headless check mode.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use clap::Parser;

/// Default loopback address for the local BitInf server.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default port for the local BitInf server.
pub const DEFAULT_PORT: u16 = 8080;

/// BitInf desktop shell: a native WebView over the local BitInf Web UI.
#[derive(Parser, Debug, Clone, PartialEq, Eq)]
#[command(
    name = "bitinf-desktop",
    version,
    about = "BitInf desktop shell: a native WebView over the local BitInf Web UI",
    long_about = "Open the BitInf Web UI from a local BitInf server.\n\n\
By default the shell starts an in-process BitInf HTTP server on 127.0.0.1:8080 \
(the embedded reference web assets are built into that server) and opens a native \
WebView window (wry + tao) at that origin. Closing the window stops the server. \
With --model/--tokenizer the shell instead spawns `bitinf serve` so the \
engine-backed API is available. With --url it opens a window for a server that \
is already running. --browser uses the system browser instead of the native \
WebView; builds/targets without the native backend fall back to the browser."
)]
pub struct Args {
    /// Open this already-running server instead of starting a local server
    #[arg(
        long,
        value_name = "URL",
        conflicts_with_all = ["model", "tokenizer", "server_bin"]
    )]
    pub url: Option<String>,

    /// Loopback address for the local server (default: 127.0.0.1)
    #[arg(long, value_name = "HOST")]
    pub host: Option<String>,

    /// Port for the local server; 0 lets the OS pick a free port (default: 8080)
    #[arg(long, value_name = "PORT")]
    pub port: Option<u16>,

    /// Local GGUF model served by a spawned `bitinf serve` (requires --tokenizer)
    #[arg(long, value_name = "PATH", requires = "tokenizer")]
    pub model: Option<PathBuf>,

    /// Tokenizer directory for --model (alias: --tokenizer-dir)
    #[arg(long = "tokenizer", alias = "tokenizer-dir", value_name = "PATH")]
    pub tokenizer: Option<PathBuf>,

    /// `bitinf` executable used with --model (default: BITINF_BIN, sibling, PATH)
    #[arg(long, value_name = "PATH")]
    pub server_bin: Option<PathBuf>,

    /// Use the system browser instead of the native WebView window
    #[arg(long)]
    pub browser: bool,

    /// Compatibility flag; the native window is the default
    #[arg(long, hide = true, conflicts_with = "browser")]
    pub window: bool,

    /// Validate the configuration/local server headlessly and exit without opening a window
    #[arg(long)]
    pub check: bool,

    /// Print the macOS Info.plist for the bundle script and exit
    #[arg(long, hide = true)]
    pub print_info_plist: bool,
}

/// What the shell should connect the window to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerPlan {
    /// An already-running server supplied with `--url`.
    External { url: String },
    /// An in-process `bitinf-serve` instance (embedded web UI + API scaffold).
    Embedded { addr: SocketAddr },
    /// A spawned `bitinf serve` process (engine-backed API).
    Spawn {
        addr: SocketAddr,
        model: PathBuf,
        tokenizer: PathBuf,
        server_bin: Option<PathBuf>,
    },
}

/// Validated launch configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    pub server: ServerPlan,
    /// Use the system browser instead of the native WebView window.
    pub browser: bool,
    pub check: bool,
}

impl Args {
    /// Validate the flags and turn them into an executable plan.
    pub fn plan(&self) -> Result<LaunchPlan, String> {
        if let Some(raw_url) = &self.url {
            if self.host.is_some() || self.port.is_some() {
                return Err("--url cannot be combined with --host or --port".to_owned());
            }
            let url = parse_http_url(raw_url)?;
            return Ok(LaunchPlan {
                server: ServerPlan::External { url },
                browser: self.browser,
                check: self.check,
            });
        }

        if self.tokenizer.is_some() && self.model.is_none() {
            return Err("--tokenizer requires --model PATH".to_owned());
        }
        if self.server_bin.is_some() && self.model.is_none() {
            return Err("--server-bin requires --model and --tokenizer".to_owned());
        }

        let ip = loopback_ip(self.host.as_deref().unwrap_or(DEFAULT_HOST))?;
        let port = self.port.unwrap_or(DEFAULT_PORT);
        let addr = SocketAddr::new(ip, port);

        match (&self.model, &self.tokenizer) {
            (Some(model), Some(tokenizer)) => Ok(LaunchPlan {
                server: ServerPlan::Spawn {
                    addr,
                    model: model.clone(),
                    tokenizer: tokenizer.clone(),
                    server_bin: self.server_bin.clone(),
                },
                browser: self.browser,
                check: self.check,
            }),
            (None, None) => Ok(LaunchPlan {
                server: ServerPlan::Embedded { addr },
                browser: self.browser,
                check: self.check,
            }),
            // `--model` without `--tokenizer` is rejected by clap; this arm is
            // a defensive error for programmatic callers.
            (Some(_), None) => Err("--model requires --tokenizer PATH".to_owned()),
            (None, Some(_)) => Err("--tokenizer requires --model PATH".to_owned()),
        }
    }
}

fn parse_http_url(raw: &str) -> Result<String, String> {
    let url = raw.trim();
    if url.is_empty() || url.chars().any(char::is_whitespace) || url.chars().any(char::is_control) {
        return Err(format!(
            "invalid --url {raw:?}: URL contains whitespace or control characters"
        ));
    }
    let Some((scheme, rest)) = url.split_once("://") else {
        return Err(format!(
            "invalid --url {raw:?}: expected http:// or https://"
        ));
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return Err(format!(
            "--url must use http or https, got scheme {scheme:?}"
        ));
    }
    let authority = rest
        .split('/')
        .next()
        .unwrap_or("")
        .split(['?', '#'])
        .next()
        .unwrap_or("");
    if authority.is_empty() {
        return Err(format!("invalid --url {raw:?}: URL has no host"));
    }
    Ok(url.to_owned())
}

fn loopback_ip(raw: &str) -> Result<IpAddr, String> {
    if raw.eq_ignore_ascii_case("localhost") {
        return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    let ip: IpAddr = raw
        .parse()
        .map_err(|_| format!("--host must be a loopback IP address or localhost, got {raw:?}"))?;
    if !ip.is_loopback() {
        return Err(format!(
            "--host must be a loopback IP address or localhost, got {raw:?}"
        ));
    }
    Ok(ip)
}

#[cfg(test)]
mod tests {
    use super::*;

    use clap::error::ErrorKind;

    fn parse(args: &[&str]) -> Args {
        let mut full = vec!["bitinf-desktop"];
        full.extend_from_slice(args);
        Args::try_parse_from(full).expect("valid desktop arguments")
    }

    #[test]
    fn defaults_to_embedded_loopback_server_on_8080() {
        let args = parse(&[]);
        assert!(!args.check);
        let plan = args.plan().expect("default plan");
        assert_eq!(
            plan.server,
            ServerPlan::Embedded {
                addr: "127.0.0.1:8080".parse().expect("valid address")
            }
        );
        assert!(!plan.check);
        assert!(!plan.browser);
    }

    #[test]
    fn parses_url_mode_and_rejects_mixed_local_options() {
        let args = parse(&["--url", "http://127.0.0.1:9000"]);
        let plan = args.plan().expect("external plan");
        match plan.server {
            ServerPlan::External { url } => assert_eq!(url, "http://127.0.0.1:9000"),
            other => panic!("expected external plan, got {other:?}"),
        }
        assert!(!plan.browser);

        let args = parse(&["--url", "https://example.test/ui?x=1#frag", "--browser"]);
        let plan = args.plan().expect("external plan");
        assert!(plan.browser);
        match plan.server {
            ServerPlan::External { url } => {
                assert_eq!(url, "https://example.test/ui?x=1#frag");
            }
            other => panic!("expected external plan, got {other:?}"),
        }

        let mixed = parse(&["--url", "http://127.0.0.1:9000", "--port", "9001"]);
        assert!(mixed.plan().expect_err("mixed url/port").contains("--url"));

        let mixed = parse(&["--url", "http://127.0.0.1:9000", "--host", "127.0.0.1"]);
        assert!(mixed.plan().expect_err("mixed url/host").contains("--url"));

        assert!(Args::try_parse_from([
            "bitinf-desktop",
            "--url",
            "http://127.0.0.1:9000",
            "--model",
            "/tmp/model.gguf",
        ])
        .is_err());
    }

    #[test]
    fn rejects_bad_urls_and_non_loopback_hosts() {
        for raw in [
            "ftp://127.0.0.1/ui",
            "http://",
            "https://?x=1",
            "http://exa mple.test/",
            "not a url",
        ] {
            let args = parse(&["--url", raw]);
            assert!(args.plan().is_err(), "{raw} must be rejected");
        }
        for host in ["0.0.0.0", "192.168.1.10", "example.com", "::"] {
            let args = parse(&["--host", host]);
            let error = args.plan().expect_err("non-loopback host must be rejected");
            assert!(error.contains("loopback"), "{host}: {error}");
        }
        for host in ["localhost", "127.0.0.1", "127.0.0.2", "::1"] {
            let args = parse(&["--host", host, "--port", "0"]);
            let plan = args.plan().expect("loopback host accepted");
            match plan.server {
                ServerPlan::Embedded { addr } => {
                    assert!(addr.ip().is_loopback(), "{host}");
                    assert_eq!(addr.port(), 0, "{host}");
                }
                other => panic!("expected embedded plan, got {other:?}"),
            }
        }
    }

    #[test]
    fn model_and_tokenizer_build_spawn_plan_and_aliases_work() {
        let missing_tokenizer =
            Args::try_parse_from(["bitinf-desktop", "--model", "/models/model.gguf", "--check"]);
        assert!(missing_tokenizer.is_err(), "--model requires --tokenizer");

        let tokenizer_only = parse(&["--tokenizer", "/models/tokenizer"]);
        assert!(
            tokenizer_only.plan().is_err(),
            "--tokenizer requires --model"
        );

        let args = parse(&[
            "--model",
            "/models/model.gguf",
            "--tokenizer-dir",
            "/models/tokenizer",
            "--host",
            "localhost",
            "--port",
            "0",
            "--server-bin",
            "/opt/bitinf/bin/bitinf",
            "--check",
        ]);
        assert_eq!(
            args.tokenizer.as_deref(),
            Some(std::path::Path::new("/models/tokenizer"))
        );
        assert!(args.check);
        assert_eq!(
            args.plan().expect("spawn plan"),
            LaunchPlan {
                server: ServerPlan::Spawn {
                    addr: "127.0.0.1:0".parse().expect("valid address"),
                    model: PathBuf::from("/models/model.gguf"),
                    tokenizer: PathBuf::from("/models/tokenizer"),
                    server_bin: Some(PathBuf::from("/opt/bitinf/bin/bitinf")),
                },
                browser: false,
                check: true,
            }
        );

        let binary_only = parse(&["--server-bin", "/opt/bitinf/bin/bitinf"]);
        assert!(binary_only
            .plan()
            .expect_err("--server-bin requires --model")
            .contains("--server-bin"));
    }

    #[test]
    fn legacy_window_flag_selects_native_and_conflicts_with_browser() {
        let args = parse(&["--window"]);
        assert!(!args.browser);
        let plan = args.plan().expect("window compatibility plan");
        assert!(!plan.browser);

        assert!(Args::try_parse_from(["bitinf-desktop", "--window", "--browser"]).is_err());
    }

    #[test]
    fn hidden_plist_flag_is_available_for_packaging() {
        let args = parse(&["--print-info-plist"]);
        assert!(args.print_info_plist);
        assert!(!args.check);
        assert!(!args.browser);
    }

    #[test]
    fn help_is_available_without_a_display() {
        let help = Args::try_parse_from(["bitinf-desktop", "--help"]).expect_err("help exits");
        assert_eq!(help.kind(), ErrorKind::DisplayHelp);
        let text = help.to_string();
        for flag in [
            "--url",
            "--host",
            "--port",
            "--model",
            "--tokenizer",
            "--tokenizer-dir",
            "--server-bin",
            "--browser",
            "--check",
        ] {
            assert!(text.contains(flag), "help must document {flag}");
        }
    }
}
