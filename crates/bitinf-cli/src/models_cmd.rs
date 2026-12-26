//! `bitinf models inspect`: read-only inspection of one local model run config.
//!
//! The model is located with the same install discovery `models list` uses,
//! then inspected by `bitinf_control::inspect`. The JSON form keeps legacy's
//! `legacy models inspect` layout and field names where the control layer
//! exposes them; legacy fields this binary has no data for are listed in
//! `unsupported_fields` instead of being filled with guessed values.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect::{inspect_path, list_installed, ModelInspection};
use bitinf_control::models::ComponentStatus;
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

const INVALID_MODEL_ID: &str = "model ID must be a setup config name without a path";

/// legacy `legacy models inspect` fields that `bitinf_control::inspect` does
/// not provide. They are omitted from the JSON and named here explicitly.
pub const UNSUPPORTED_FIELDS: &[&str] = &[
    "components.schema_version",
    "components.profile",
    "components.devices_selected",
    "components.live_gpu_probe",
    "components.integrity",
    "components.components[].build_metadata",
    "components.components[].local_build",
    "components.components[].version",
    "components.components[].check",
    "components.components[].expected_version",
    "components.components[].tool",
    "components.components[monitor_tui]",
    "components.components[gpu_driver_probe]",
    "components.issues[GPU_DEVICE_ACCESS]",
    "components.issues[INTEL_ARC_REBAR_DISABLED]",
    "components.issues[CPU_PACK_NEEDS_AVX512]",
    "model.custom",
    "model.display_name",
    "model.base_family",
    "model.base_model",
    "model.custom_bytes",
    "model.display_family",
    "model.badge",
    "model.alias",
    "model.retired",
    "model.retired_line",
    "model.refusal",
];

const UNSUPPORTED_HUMAN: &str = "components.schema_version, components.profile, components.devices_selected, components.live_gpu_probe, components.integrity, component metadata (build_metadata/local_build/version/check/expected_version/tool), optional monitor_tui/gpu_driver_probe entries, extra device/CPU diagnostics, model custom/retired fields";

/// Output format for `bitinf models inspect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum InspectOutput {
    Human,
    Json,
}

/// Arguments for `bitinf models inspect`.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Model ID: the `<id>` in `legacy-<id>.json`
    pub model_id: String,
    /// Folder that holds the legacy-*.json run configs (explicit discovery)
    #[arg(long)]
    pub install_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = InspectOutput::Human)]
    pub output: InspectOutput,
}

#[derive(Debug)]
enum InspectError {
    InvalidModelId,
    NotConfigured(String),
    InvalidInspection(String),
    Encode(serde_json::Error),
}

impl InspectError {
    fn code(&self) -> u8 {
        match self {
            Self::InvalidModelId => 2,
            Self::NotConfigured(_) | Self::InvalidInspection(_) => 5,
            Self::Encode(_) => 2,
        }
    }

    fn message(&self) -> String {
        match self {
            Self::InvalidModelId => INVALID_MODEL_ID.to_string(),
            Self::NotConfigured(model_id) => {
                format!("model '{model_id}' is not configured in this installation")
            }
            Self::InvalidInspection(message) => message.clone(),
            Self::Encode(error) => format!("could not encode inspection JSON: {error}"),
        }
    }
}

/// Locate `model_id` through install discovery and inspect its run config.
///
/// `discovery` picks the winning place (and its source label) exactly as
/// `models list` does. A discovered config path is inspected directly with
/// `inspect_path`; place-level discovery errors have no config path, so the
/// folder's `list_installed` rows supply the matching invalid row instead.
fn inspect_model(
    model_id: &str,
    install_dir: Option<&std::path::Path>,
) -> Result<ModelInspection, InspectError> {
    if !discovery::valid_model_id(model_id) {
        return Err(InspectError::InvalidModelId);
    }
    let platform = Platform::current();
    let found = discovery::discover(&platform, None, install_dir);
    let located = found
        .models
        .into_iter()
        .find(|model| model.id == model_id)
        .ok_or_else(|| InspectError::NotConfigured(model_id.to_string()))?;
    let mut inspection = match &located.config {
        Some(config_path) => inspect_path(config_path),
        None => list_installed(&located.install_dir)
            .models
            .into_iter()
            .find(|row| row.id.as_deref() == Some(model_id))
            .ok_or_else(|| InspectError::NotConfigured(model_id.to_string()))?,
    };
    if inspection.id.is_none() {
        inspection.id = Some(model_id.to_string());
    }
    inspection.install_dir = Some(located.install_dir.to_string_lossy().into_owned());
    inspection.install_dir_source = Some(located.source.as_str().to_string());
    if inspection.component_status == ComponentStatus::Invalid {
        return Err(InspectError::InvalidInspection(
            inspection
                .error
                .unwrap_or_else(|| "run config is invalid".to_string()),
        ));
    }
    Ok(inspection)
}

fn missing_json(inspection: &ModelInspection) -> Vec<Value> {
    inspection
        .missing
        .iter()
        .map(|part| {
            json!({
                "part": part.part.as_str(),
                "file": part.file.as_deref(),
                "status": part.status.as_str(),
            })
        })
        .collect()
}

/// Normalize one `ModelInspection` into legacy's `models inspect` JSON shape.
fn inspection_json(inspection: &ModelInspection, model_id: &str) -> Value {
    // doctor.py::inspect uses this fallback for the component report's backend,
    // while the model summary keeps a missing backend as null.
    let report_backend = inspection
        .backend
        .as_deref()
        .filter(|backend| !backend.is_empty())
        .unwrap_or("cuda_or_cpu_unverified");
    let model = json!({
        "id": model_id,
        "name": inspection.name.as_deref(),
        "source_config": inspection.source_config.as_deref(),
        "source_sha256": inspection.source_sha256.as_deref(),
        "backend": inspection.backend.as_deref(),
        "context_tokens": inspection.context_tokens,
        "component_status": inspection.component_status.as_str(),
        "issue_codes": &inspection.issue_codes,
        "missing": missing_json(inspection),
        "execution_compatibility": inspection.execution_compatibility.as_str(),
    });
    let components = json!({
        "source_config": inspection.source_config.as_deref(),
        "backend": report_backend,
        "components": &inspection.components,
        "issues": &inspection.issues,
        "ok": inspection.ok,
    });
    json!({
        "schema_version": 1,
        "ok": true,
        "scope": "local_run_config",
        "install_dir": inspection.install_dir.as_deref(),
        "install_dir_source": inspection.install_dir_source.as_deref(),
        "model": model,
        "components": components,
        "unsupported_fields": UNSUPPORTED_FIELDS,
    })
}

/// Human rendering: legacy's three headline lines, then the component
/// details, missing parts and issue list the port's control layer reports.
fn human_text(inspection: &ModelInspection, model_id: &str) -> String {
    let id = inspection.id.as_deref().unwrap_or(model_id);
    let source_config = inspection.source_config.as_deref().unwrap_or("unknown");
    let mut lines = vec![
        format!(
            "{id}: {}; engine compatibility {}",
            inspection.component_status.as_str(),
            inspection.execution_compatibility
        ),
        format!("Config: {source_config}"),
        format!(
            "Components: {}, issues: {}",
            inspection.components.len(),
            inspection.issues.len()
        ),
        "Missing parts:".to_string(),
    ];
    if inspection.missing.is_empty() {
        lines.push("  none".to_string());
    } else {
        for part in &inspection.missing {
            match &part.file {
                Some(file) => lines.push(format!(
                    "  {}  {}  {}",
                    part.part,
                    file,
                    part.status.as_str()
                )),
                None => lines.push(format!("  {}  {}", part.part, part.status.as_str())),
            }
        }
    }
    lines.push("Issues:".to_string());
    if inspection.issues.is_empty() {
        lines.push("  none".to_string());
    } else {
        for issue in &inspection.issues {
            lines.push(format!(
                "  {}  {}  {}  {}",
                issue.severity, issue.code, issue.component, issue.message
            ));
        }
    }
    lines.push("Component details:".to_string());
    if inspection.components.is_empty() {
        lines.push("  none".to_string());
    } else {
        for component in &inspection.components {
            let mut line = format!(
                "  {}  {}  {}  {}",
                component.status.as_str(),
                component.name,
                component.kind,
                if component.required {
                    "required"
                } else {
                    "optional"
                }
            );
            if let Some(path) = &component.path {
                line.push_str("  ");
                line.push_str(path);
            }
            if let Some(reason) = &component.reason {
                line.push_str("  reason: ");
                line.push_str(reason);
            }
            lines.push(line);
        }
    }
    lines.push(format!("Unsupported fields: {UNSUPPORTED_HUMAN}"));
    lines.join("\n")
}

fn render_output(
    inspection: &ModelInspection,
    model_id: &str,
    output: InspectOutput,
) -> Result<String, InspectError> {
    match output {
        InspectOutput::Human => Ok(human_text(inspection, model_id)),
        InspectOutput::Json => {
            let value = inspection_json(inspection, model_id);
            serde_json::to_string(&value).map_err(InspectError::Encode)
        }
    }
}

fn write_error<W: Write, E: Write>(
    error: &InspectError,
    output: InspectOutput,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let code = error.code();
    match output {
        InspectOutput::Human => {
            let _ = writeln!(stderr, "bitinf: {}", error.message());
        }
        InspectOutput::Json => {
            let envelope = json!({
                "schema_version": 1,
                "ok": false,
                "error": { "code": code, "message": error.message() },
            });
            match serde_json::to_string(&envelope) {
                Ok(text) => {
                    if writeln!(stdout, "{text}").is_err() {
                        let _ = writeln!(stderr, "bitinf: {}", error.message());
                    }
                }
                Err(encode_error) => {
                    let _ = writeln!(
                        stderr,
                        "bitinf: could not encode inspection error JSON: {encode_error}"
                    );
                }
            }
        }
    }
    code
}

fn execute<W: Write, E: Write>(args: InspectArgs, stdout: &mut W, stderr: &mut E) -> u8 {
    match inspect_model(&args.model_id, args.install_dir.as_deref()) {
        Ok(inspection) => match render_output(&inspection, &args.model_id, args.output) {
            Ok(text) => {
                if let Err(error) = writeln!(stdout, "{text}") {
                    let _ = writeln!(stderr, "bitinf: could not write model inspection: {error}");
                    return 2;
                }
                0
            }
            Err(error) => write_error(&error, args.output, stdout, stderr),
        },
        Err(error) => write_error(&error, args.output, stdout, stderr),
    }
}

/// Run `bitinf models inspect`, returning legacy's exit codes: 0 on success,
/// 2 for a bad model ID or output failure, 5 for a missing or invalid model.
pub fn run(args: InspectArgs) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute(args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    use clap::{Parser, Subcommand};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("bitinf-cli-models-{label}-{}-{id}", process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp fixture");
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

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fixture parent");
        }
        fs::write(path, contents).expect("write fixture file");
    }

    fn write_engine(path: &Path) {
        write_file(path, "#!/bin/sh\nexit 0\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755))
                .expect("make fixture engine executable");
        }
    }

    fn write_tokenizer(dir: &Path, with_merges: bool) {
        write_file(&dir.join("vocab.json"), "{}");
        if with_merges {
            write_file(&dir.join("merges.txt"), "m");
        }
        write_file(&dir.join("token_type.json"), "{}");
    }

    fn write_config(install_dir: &Path, id: &str, config: &Value) -> PathBuf {
        fs::create_dir_all(install_dir).expect("create fixture install dir");
        let path = install_dir.join(format!("{}-{id}.json", crate::a5_common::legacy_name()));
        write_file(
            &path,
            &serde_json::to_string(config).expect("encode fixture config"),
        );
        path
    }

    struct Fixture {
        _temp: TempDir,
        install: PathBuf,
        engine: PathBuf,
        tokenizer: PathBuf,
        pack: PathBuf,
        config: PathBuf,
    }

    fn fixture(label: &str, with_merges: bool, with_pack: bool) -> Fixture {
        let temp = TempDir::new(label);
        let root = temp.path().to_path_buf();
        let install = root.join("install");
        let engine = root.join("engine").join("engine.bin");
        let tokenizer = root.join("tok");
        let pack = root.join("pack");
        write_engine(&engine);
        write_tokenizer(&tokenizer, with_merges);
        if with_pack {
            fs::create_dir_all(&pack).expect("create fixture pack dir");
        }
        let config = write_config(
            &install,
            "demo",
            &json!({
                "exe": text(&engine),
                "tokenizer": text(&tokenizer),
                "args": ["--pack", text(&pack)],
                "model_name": "Demo Model",
                "backend": "cpu",
            }),
        );
        Fixture {
            _temp: temp,
            install,
            engine,
            tokenizer,
            pack,
            config,
        }
    }

    fn inspect_args(
        model_id: &str,
        install_dir: Option<&Path>,
        output: InspectOutput,
    ) -> InspectArgs {
        InspectArgs {
            model_id: model_id.to_string(),
            install_dir: install_dir.map(Path::to_path_buf),
            output,
        }
    }

    fn run_inspect(args: InspectArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute(args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).expect("stdout is UTF-8"),
            String::from_utf8(stderr).expect("stderr is UTF-8"),
        )
    }

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        command: TestCommand,
    }

    #[derive(Subcommand)]
    enum TestCommand {
        Models {
            #[command(subcommand)]
            command: TestModels,
        },
    }

    #[derive(Subcommand)]
    enum TestModels {
        Inspect(InspectArgs),
    }

    #[test]
    fn parses_inspect_flags_like_the_root_cli() {
        let cli = TestCli::try_parse_from([
            "bitinf",
            "models",
            "inspect",
            "demo",
            "--install-dir",
            "/models/install",
            "--output",
            "json",
        ])
        .expect("parse inspect flags");
        let TestCommand::Models {
            command: TestModels::Inspect(args),
        } = cli.command;
        assert_eq!(args.model_id, "demo");
        assert_eq!(
            args.install_dir.as_deref(),
            Some(Path::new("/models/install"))
        );
        assert_eq!(args.output, InspectOutput::Json);

        let defaults = TestCli::try_parse_from(["bitinf", "models", "inspect", "demo"])
            .expect("parse inspect defaults");
        let TestCommand::Models {
            command: TestModels::Inspect(args),
        } = defaults.command;
        assert_eq!(args.model_id, "demo");
        assert_eq!(args.install_dir, None);
        assert_eq!(args.output, InspectOutput::Human);
    }

    #[test]
    fn human_output_reports_status_missing_parts_issues_and_components() {
        let f = fixture("missing", false, false);
        // A trailing path flag without a value becomes an invalid required
        // component with no path (and a null `file` in the JSON missing row).
        let config = write_config(
            &f.install,
            "demo",
            &json!({
                "exe": text(&f.engine),
                "tokenizer": text(&f.tokenizer),
                "args": ["--pack", text(&f.pack), "--native"],
                "model_name": "Demo Model",
                "backend": "cpu",
            }),
        );
        let (code, stdout, stderr) =
            run_inspect(inspect_args("demo", Some(&f.install), InspectOutput::Human));
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stderr, "");

        let expected = format!(
            concat!(
                "demo: missing_or_invalid; engine compatibility unverified\n",
                "Config: {config}\n",
                "Components: 6, issues: 3\n",
                "Missing parts:\n",
                "  tokenizer/merges.txt  merges.txt  missing\n",
                "  pack  pack  missing\n",
                "  --native  invalid\n",
                "Issues:\n",
                "  error  COMPONENT_MISSING  tokenizer/merges.txt  required component unavailable\n",
                "  error  COMPONENT_MISSING  pack  required component unavailable\n",
                "  error  COMPONENT_INVALID  --native  missing argument value\n",
                "Component details:\n",
                "  ok  engine  file  required  {engine}\n",
                "  ok  tokenizer/vocab.json  file  required  {vocab}\n",
                "  missing  tokenizer/merges.txt  file  required  {merges}\n",
                "  ok  tokenizer/token_type.json  file  required  {token_type}\n",
                "  missing  pack  directory  required  {pack}\n",
                "  invalid  --native  file  required  reason: missing argument value\n",
                "Unsupported fields: {unsupported}\n",
            ),
            config = text(&config),
            engine = text(&f.engine),
            vocab = text(&f.tokenizer.join("vocab.json")),
            merges = text(&f.tokenizer.join("merges.txt")),
            token_type = text(&f.tokenizer.join("token_type.json")),
            pack = text(&f.pack),
            unsupported = UNSUPPORTED_HUMAN,
        );
        assert_eq!(stdout, expected);
    }

    #[test]
    fn json_output_is_bitinf_shaped_normalized_inspection() {
        let f = fixture("valid", true, true);
        // Another broken config in the same folder must not block inspecting
        // the requested model.
        write_file(
            &f.install.join(format!(
                "{}-zz-broken.json",
                crate::a5_common::legacy_name()
            )),
            "{not json",
        );

        let (code, stdout, stderr) =
            run_inspect(inspect_args("demo", Some(&f.install), InspectOutput::Json));
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stderr, "");
        assert_eq!(stdout.lines().count(), 1, "compact single-line JSON");

        let value: Value = serde_json::from_str(&stdout).expect("valid inspection JSON");
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["ok"], true);
        assert_eq!(value["scope"], "local_run_config");
        assert_eq!(value["install_dir"], text(&f.install));
        assert_eq!(value["install_dir_source"], "explicit");

        let model = value["model"].as_object().expect("model object");
        let mut model_keys: Vec<&str> = model.keys().map(String::as_str).collect();
        model_keys.sort_unstable();
        assert_eq!(
            model_keys,
            vec![
                "backend",
                "component_status",
                "context_tokens",
                "execution_compatibility",
                "id",
                "issue_codes",
                "missing",
                "name",
                "source_config",
                "source_sha256",
            ]
        );
        assert_eq!(value["model"]["id"], "demo");
        assert_eq!(value["model"]["name"], "Demo Model");
        assert_eq!(value["model"]["source_config"], text(&f.config));
        assert_eq!(value["model"]["backend"], "cpu");
        assert!(value["model"]["context_tokens"].is_null());
        assert_eq!(value["model"]["component_status"], "present");
        assert_eq!(value["model"]["issue_codes"], json!([]));
        assert_eq!(value["model"]["missing"], json!([]));
        assert_eq!(value["model"]["execution_compatibility"], "unverified");
        let sha = value["model"]["source_sha256"]
            .as_str()
            .expect("source_sha256 string");
        assert_eq!(sha.len(), 64);
        assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));

        let report = value["components"].as_object().expect("components object");
        let mut report_keys: Vec<&str> = report.keys().map(String::as_str).collect();
        report_keys.sort_unstable();
        assert_eq!(
            report_keys,
            vec!["backend", "components", "issues", "ok", "source_config"]
        );
        assert_eq!(value["components"]["ok"], true);
        assert_eq!(value["components"]["backend"], "cpu");
        assert_eq!(value["components"]["source_config"], text(&f.config));
        assert_eq!(value["components"]["issues"], json!([]));

        let components = value["components"]["components"]
            .as_array()
            .expect("component list");
        let names: Vec<&str> = components
            .iter()
            .map(|item| item["name"].as_str().expect("component name"))
            .collect();
        assert_eq!(
            names,
            vec![
                "engine",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
                "tokenizer/token_type.json",
                "pack",
            ]
        );
        assert!(components.iter().all(|item| item["status"] == "ok"));
        assert!(components.iter().all(|item| item["required"] == true));
        assert_eq!(components[0]["path"], text(&f.engine));
        assert_eq!(components[4]["kind"], "directory");

        let unsupported = value["unsupported_fields"]
            .as_array()
            .expect("unsupported_fields array");
        assert!(unsupported
            .iter()
            .any(|field| field == "components.profile"));
        assert!(unsupported.iter().any(|field| field == "model.retired"));
        assert!(value["components"].get("profile").is_none());
    }

    #[test]
    fn json_output_keeps_missing_part_shape_and_invalid_component_reason() {
        let f = fixture("missing-json", false, false);
        write_config(
            &f.install,
            "demo",
            &json!({
                "exe": text(&f.engine),
                "tokenizer": text(&f.tokenizer),
                "args": ["--pack", text(&f.pack), "--native"],
                "model_name": "Demo Model",
                "backend": "cpu",
            }),
        );

        let (code, stdout, stderr) =
            run_inspect(inspect_args("demo", Some(&f.install), InspectOutput::Json));
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).expect("valid inspection JSON");
        assert_eq!(value["model"]["component_status"], "missing_or_invalid");
        assert_eq!(
            value["model"]["issue_codes"],
            json!([
                "COMPONENT_MISSING",
                "COMPONENT_MISSING",
                "COMPONENT_INVALID"
            ])
        );
        assert_eq!(
            value["model"]["missing"],
            json!([
                {"part": "tokenizer/merges.txt", "file": "merges.txt", "status": "missing"},
                {"part": "pack", "file": "pack", "status": "missing"},
                {"part": "--native", "file": null, "status": "invalid"},
            ])
        );
        assert_eq!(
            value["components"]["issues"][2],
            json!({
                "code": "COMPONENT_INVALID",
                "severity": "error",
                "component": "--native",
                "message": "missing argument value",
            })
        );
        let native = value["components"]["components"]
            .as_array()
            .expect("component list")
            .iter()
            .find(|item| item["name"] == "--native")
            .expect("invalid trailing flag component");
        assert_eq!(native["status"], "invalid");
        assert_eq!(native["reason"], "missing argument value");
        assert!(native.get("path").is_none());
    }

    #[test]
    fn unknown_invalid_and_broken_models_report_bitinf_exit_codes() {
        let f = fixture("errors", true, true);
        write_file(
            &f.install
                .join(format!("{}-broken.json", crate::a5_common::legacy_name())),
            "{not json",
        );

        let (code, stdout, stderr) = run_inspect(inspect_args(
            "ghost",
            Some(&f.install),
            InspectOutput::Human,
        ));
        assert_eq!(code, 5);
        assert_eq!(stdout, "");
        assert_eq!(
            stderr,
            "bitinf: model 'ghost' is not configured in this installation\n"
        );

        let (code, stdout, stderr) =
            run_inspect(inspect_args("ghost", Some(&f.install), InspectOutput::Json));
        assert_eq!(code, 5);
        assert_eq!(stderr, "");
        let value: Value = serde_json::from_str(&stdout).expect("error envelope JSON");
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], 5);
        assert_eq!(
            value["error"]["message"],
            "model 'ghost' is not configured in this installation"
        );

        let (code, stdout, stderr) = run_inspect(inspect_args(
            "../demo",
            Some(&f.install),
            InspectOutput::Human,
        ));
        assert_eq!(code, 2);
        assert_eq!(stdout, "");
        assert_eq!(stderr, format!("bitinf: {INVALID_MODEL_ID}\n"),);

        let (code, stdout, stderr) = run_inspect(inspect_args(
            "../demo",
            Some(&f.install),
            InspectOutput::Json,
        ));
        assert_eq!(code, 2);
        assert_eq!(stderr, "");
        let value: Value = serde_json::from_str(&stdout).expect("error envelope JSON");
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], 2);
        assert_eq!(value["error"]["message"], INVALID_MODEL_ID);

        let (code, stdout, stderr) = run_inspect(inspect_args(
            "broken",
            Some(&f.install),
            InspectOutput::Human,
        ));
        assert_eq!(code, 5);
        assert_eq!(stdout, "");
        assert_eq!(stderr, "bitinf: run config is unreadable or invalid JSON\n");

        let (code, stdout, stderr) = run_inspect(inspect_args(
            "broken",
            Some(&f.install),
            InspectOutput::Json,
        ));
        assert_eq!(code, 5);
        assert_eq!(stderr, "");
        let value: Value = serde_json::from_str(&stdout).expect("error envelope JSON");
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], 5);
        assert_eq!(
            value["error"]["message"],
            "run config is unreadable or invalid JSON"
        );
    }
}
