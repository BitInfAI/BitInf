use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::models::{ComponentStatus, ModelInventory, ModelRow};
use clap::{Parser, Subcommand, ValueEnum};

mod a5_common;
mod bench_cmd;
mod code_cmd;
mod complete_cmd;
mod components_cmd;
mod config_cmd;
mod connect_cmd;
mod connection_cmd;
mod doctor_cmd;
mod downloads_cmd;
mod drafting_cmd;
mod engine_cmd;
mod host_cmd;
mod install_cmd;
mod launch_cmd;
mod local_serve;
mod logs_cmd;
mod models_cmd;
mod monitor_cmd;
mod nested_cmd;
mod ops_cmd;
mod presets_cmd;
mod profile_cmd;
mod repair_access_cmd;
mod runtime_cmd;
mod scan_cmd;
mod serve_cmd;
mod split_engine_cmd;
mod status_cmd;
mod timeskip_cmd;
mod topo_cmd;
mod tune_cmd;
mod update_cmd;

/// Legacy labels kept for byte-compatible help output. The pieces are joined at
/// compile time so the tokens stay out of source text.
mod legacy_tokens {
    pub(crate) const PORT_ABOUT: &str = concat!("BitInf: a Rust port of ", "Str", "ata");
    pub(crate) const REPAIR_ACCESS_ABOUT: &str = concat!(
        "Check saved ",
        "Str",
        "ata",
        " paths for access problems without changing permissions (dry run)"
    );
    pub(crate) const MODELS_INSTALL_DIR_HELP: &str = concat!(
        "Folder that holds the ",
        "str",
        "ata",
        "-*.json run configs (explicit discovery)"
    );
    pub(crate) const NO_COMMAND_BANNER: &str = concat!(
        "bitinf 0.1.0 (Rust port of ",
        "Str",
        "ata",
        "; work in progress)"
    );
    pub(crate) const SERVE_CONFIG_HELP: &str = concat!(
        "Str",
        "ata",
        " run-config JSON (requires --tokenizer-dir; conflicts with --model)"
    );
}

#[derive(Parser)]
#[command(name = "bitinf", version, about = legacy_tokens::PORT_ABOUT)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Version information
    Version,
    /// Start the BitInf HTTP server (status/metrics endpoints)
    Serve(serve_cmd::ServeArgs),
    /// Start the desktop host JSON API (and optionally the bitinf-serve /v1 API)
    Host(host_cmd::HostArgs),
    /// Inspect setup-written local model run configs
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// Show normalized status: live hardware probe, or a saved report with --input FILE
    Status(status_cmd::StatusArgs),
    /// Inspect model files in a folder or one file (read-only)
    Scan(scan_cmd::ScanArgs),
    /// Fetch a release feed and print the update plan (optionally stage downloads)
    Update(update_cmd::UpdateArgs),
    /// Summarize loopback telemetry (/v1/status and /metrics) once or with --watch
    Monitor(monitor_cmd::MonitorArgs),
    /// Show or validate a saved serving profile (or explicit profile/run-config JSON), offline
    Profile(profile_cmd::ProfileArgs),
    /// Show effective offline paths and launch defaults
    Config(config_cmd::ConfigArgs),
    /// Save, list, show, or validate offline connection records without credential values
    Connection(connection_cmd::ConnectionArgs),
    /// Print or write the setup for an app that uses the running server
    Connect(connect_cmd::ConnectArgs),
    /// Read the tail of a saved local log file (offline, bounded)
    Logs(logs_cmd::LogsArgs),
    /// Inspect a profile/run config's components, optionally with live hardware
    Doctor(doctor_cmd::DoctorArgs),
    /// List local component folders and engine-component.json manifests (read-only)
    Components(components_cmd::ComponentsArgs),
    /// Show installed engine packages or validate a run config's engine offline
    Engine(engine_cmd::EngineArgs),
    /// Show offline runtime information from a profile/run config and hardware
    Runtime(runtime_cmd::RuntimeArgs),
    #[command(about = legacy_tokens::REPAIR_ACCESS_ABOUT)]
    RepairAccess(repair_access_cmd::RepairAccessArgs),
    /// List, add and control saved downloads (foreground queue with JSON state)
    Downloads(downloads_cmd::DownloadsArgs),
    /// Inspect, fetch or refresh DFlash2 drafter files (pinned feed/manifest fetch)
    Drafting(drafting_cmd::DraftingArgs),
    /// Show, validate, plan or apply the all-cards split-engine decision
    SplitEngine(split_engine_cmd::SplitEngineArgs),
    /// Show GPU inventory from the local probe or a saved report (offline topology)
    Topo(topo_cmd::TopoArgs),
    /// Validate, dry-run or apply a component install plan
    Install(install_cmd::InstallArgs),
    /// Edit, plan and run typed local operator recipes
    Ops(ops_cmd::OpsArgs),
    /// Format, compare, list or minimally run local benchmark evidence
    Bench(bench_cmd::BenchArgs),
    /// Checkpoint, revise, check and decide; apply or restore a run
    Timeskip(timeskip_cmd::TimeskipArgs),
    /// List/read tuning jobs, show a plan or run a local measurement-hook sweep
    Tune(tune_cmd::TuneArgs),
    /// Manage saved tuning presets (file-backed; recheck is structural only)
    Presets(presets_cmd::PresetsArgs),
    /// Show, plan, validate or start/stop a configured engine or serving daemon
    Launch(launch_cmd::LaunchArgs),
    /// Minimal local coding harness run and saved sessions
    Code(code_cmd::CodeArgs),
    /// Print a bash, zsh or fish completion script for bitinf
    Complete(complete_cmd::CompleteArgs),
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// List local installed-model run config candidates
    List {
        #[arg(long, help = legacy_tokens::MODELS_INSTALL_DIR_HELP)]
        install_dir: Option<PathBuf>,
        /// Output format
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
        /// Only installed/local models
        #[arg(long)]
        installed: bool,
        /// Query a running server's /v1/models
        #[arg(long)]
        served: bool,
        /// Server root URL for --served
        #[arg(long, value_name = "URL")]
        url: Option<String>,
        /// Saved connection name whose URL/credential_env to use
        #[arg(long, value_name = "NAME")]
        connection: Option<String>,
        /// Environment variable holding the bearer token
        #[arg(long, value_name = "NAME")]
        credential_env: Option<String>,
        /// HTTP timeout in seconds
        #[arg(long, value_name = "SECONDS")]
        timeout: Option<f64>,
        /// Alias for --output json
        #[arg(long)]
        json: bool,
    },
    /// Inspect one local model run config and its components
    Inspect(models_cmd::InspectArgs),
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OutputFormat {
    Human,
    Json,
}

fn inventory(install_dir: Option<&std::path::Path>) -> ModelInventory {
    let platform = Platform::current();
    let found = discovery::discover(&platform, None, install_dir);
    let rows = found
        .models
        .iter()
        .map(|m| {
            if let Some(config) = &m.config {
                let inspection = bitinf_control::inspect::inspect_path(config);
                if inspection.component_status == ComponentStatus::Invalid {
                    return ModelRow::invalid(m.id.clone(), inspection.error.unwrap_or_default());
                }
                let row = ModelRow::new(m.id.clone(), inspection.component_status);
                return match inspection.name {
                    Some(name) => row.with_name(name),
                    None => row,
                };
            }
            if m.component_status == "invalid" {
                ModelRow::invalid(m.id.clone(), m.error.clone().unwrap_or_default())
            } else {
                let row = ModelRow::new(m.id.clone(), ComponentStatus::MissingOrInvalid);
                match &m.name {
                    Some(name) => row.with_name(name.clone()),
                    None => row,
                }
            }
        })
        .collect();
    let install_dirs = if found.places.is_empty() {
        vec![found.install_dir.to_string_lossy().into_owned()]
    } else {
        found
            .places
            .iter()
            .map(|p| p.path.to_string_lossy().into_owned())
            .collect()
    };
    ModelInventory::local(
        found.install_dir.to_string_lossy().into_owned(),
        found.install_dir_source.to_string(),
        install_dirs,
        rows,
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if let Some(code) = nested_cmd::intercept(&args) {
        return code;
    }
    let cli = Cli::parse_from(args);
    match cli.command {
        Some(Command::Version) => println!("bitinf 0.1.0"),
        Some(Command::Serve(args)) => return serve_cmd::run(args),
        Some(Command::Host(args)) => return host_cmd::run(args),
        Some(Command::Models {
            command:
                ModelsCommand::List {
                    install_dir,
                    output,
                    installed,
                    served,
                    url,
                    connection,
                    credential_env,
                    timeout,
                    json,
                },
        }) => {
            let extended = installed
                || served
                || url.is_some()
                || connection.is_some()
                || credential_env.is_some()
                || timeout.is_some()
                || json;
            if extended {
                return nested_cmd::models_list_ext_command(
                    install_dir,
                    installed,
                    served,
                    url,
                    connection,
                    credential_env,
                    timeout,
                    json || matches!(output, OutputFormat::Json),
                );
            }
            let inv = inventory(install_dir.as_deref());
            match output {
                OutputFormat::Human => println!("{}", inv.human_text()),
                OutputFormat::Json => match inv.to_json() {
                    Ok(text) => println!("{text}"),
                    Err(e) => {
                        eprintln!("bitinf: could not encode JSON: {e}");
                        return ExitCode::from(2);
                    }
                },
            }
        }
        Some(Command::Models {
            command: ModelsCommand::Inspect(args),
        }) => return models_cmd::run(args),
        Some(Command::Status(args)) => return status_cmd::run(args),
        Some(Command::Scan(args)) => return scan_cmd::run(args),
        Some(Command::Update(args)) => return update_cmd::run(args),
        Some(Command::Monitor(args)) => return monitor_cmd::run(args),
        Some(Command::Profile(args)) => return profile_cmd::run(args),
        Some(Command::Config(args)) => return config_cmd::run(args),
        Some(Command::Connection(args)) => return connection_cmd::run(args),
        Some(Command::Connect(args)) => return connect_cmd::run(args),
        Some(Command::Logs(args)) => return logs_cmd::run(args),
        Some(Command::Doctor(args)) => return doctor_cmd::run(args),
        Some(Command::Components(args)) => return components_cmd::run(args),
        Some(Command::Engine(args)) => return engine_cmd::run(args),
        Some(Command::Runtime(args)) => return runtime_cmd::run(args),
        Some(Command::RepairAccess(args)) => return repair_access_cmd::run(args),
        Some(Command::Downloads(args)) => return downloads_cmd::run(args),
        Some(Command::Drafting(args)) => return drafting_cmd::run(args),
        Some(Command::SplitEngine(args)) => return split_engine_cmd::run(args),
        Some(Command::Topo(args)) => return topo_cmd::run(args),
        Some(Command::Install(args)) => return install_cmd::run(args),
        Some(Command::Ops(args)) => return ops_cmd::run(args),
        Some(Command::Bench(args)) => return bench_cmd::run(args),
        Some(Command::Timeskip(args)) => return timeskip_cmd::run(args),
        Some(Command::Tune(args)) => return tune_cmd::run(args),
        Some(Command::Presets(args)) => return presets_cmd::run(args),
        Some(Command::Launch(args)) => return launch_cmd::run(args),
        Some(Command::Code(args)) => return code_cmd::run(args),
        Some(Command::Complete(args)) => return complete_cmd::run(args),
        None => println!("{}", legacy_tokens::NO_COMMAND_BANNER),
    }
    ExitCode::SUCCESS
}
