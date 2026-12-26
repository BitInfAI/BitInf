//! `bitinf ops`: typed local operator recipes with file-backed state.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py::_ops` and
//! `legacy_control/recipes.py` (recipes live at
//! `<profile_dir>/.ops/<profile>/<name>.json`, kinds `runtime.restart`,
//! `engine.calibrate.measure`, `components.verify`). This port implements the
//! recipe state machine locally: init/create/show/set/history/rollback/plan,
//! a run journal (runs/result). `components.verify` runs read-only through
//! `bitinf_control::inspect`; `runtime.restart` stops any recorded launch and
//! starts a detached engine supervisor through `launch_cmd`;
//! `engine.calibrate.measure` requires `--exclusive` and writes a typed
//! dry-run preview report (no engine measurement). `edit` is unported.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::download::atomic_write_text;
use bitinf_control::feed_fetch::sha256_hex;
use bitinf_control::inspect::inspect_path;
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{
    finish_ok, profile_dir, read_json_file, resolve_profile_or_config, validate_name, CmdError,
    CmdResult, OutputFormat,
};
use crate::launch_cmd::{start_detached_engine, stop_recorded_launch};

const RECIPE_KINDS: &[&str] = &[
    "runtime.restart",
    "engine.calibrate.measure",
    "components.verify",
];

#[derive(Debug, Args)]
#[command(about = "Edit, plan and run typed local operator recipes")]
#[command(
    after_help = "Recipes are file-backed under <profile_dir>/.ops/<profile>. run executes components.verify read-only, runtime.restart as stop-recorded-launch + detached engine supervisor, and engine.calibrate.measure as a typed dry-run preview report (measured:false). edit is unported."
)]
pub struct OpsArgs {
    #[command(subcommand)]
    command: OpsCommand,
    /// Saved serving profile name whose recipes are inspected
    #[arg(long, value_name = "NAME", global = true)]
    profile: Option<String>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum OpsCommand {
    /// Describe the recipe kinds and what this port supports
    Info,
    /// List saved recipes for --profile
    List,
    /// Show one saved recipe for --profile
    Show {
        /// Recipe name
        name: String,
    },
    /// Initialize the recipe folder with the three default recipes
    Init,
    /// Create a recipe of the given kind
    Create {
        name: String,
        #[arg(long, default_value = "runtime.restart")]
        kind: String,
    },
    /// Edit a recipe in VISUAL/EDITOR (not implemented in this port)
    Edit { name: String },
    /// Set one typed recipe parameter (KEY=VALUE)
    Set { name: String, assignment: String },
    /// List a recipe's saved revisions
    History { name: String },
    /// Restore a saved recipe revision
    Rollback {
        name: String,
        /// Full 16-character revision to restore
        #[arg(long)]
        to: Option<String>,
    },
    /// Show what a recipe would do (nothing is executed)
    Plan { name: String },
    /// Execute a recipe (components.verify runs read-only; others unsupported)
    Run {
        name: String,
        /// Required acknowledgement for calibration recipes (which still do not execute here)
        #[arg(long)]
        exclusive: bool,
    },
    /// List recorded operation runs
    Runs {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Show one recorded operation result
    Result { operation_id: String },
}

fn recipe_dir(platform: &Platform, profile: &str) -> CmdResult<PathBuf> {
    validate_name("profile", profile)?;
    Ok(profile_dir(platform).join(".ops").join(profile))
}

fn parse_profile(args: &OpsArgs) -> CmdResult<String> {
    args.profile
        .clone()
        .ok_or_else(|| CmdError::input("--profile NAME is required for this ops action"))
}

fn revision_of(raw: &[u8]) -> String {
    sha256_hex(raw).chars().take(16).collect()
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

fn validate_recipe(value: &Value, profile: &str, name: &str) -> CmdResult<()> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::input("recipe must contain a JSON object"));
    };
    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    let mut expected = vec!["schema_version", "profile", "id", "kind", "params"];
    expected.sort_unstable();
    let mut actual = keys.clone();
    actual.sort_unstable();
    if actual != expected {
        return Err(CmdError::input(
            "recipe needs schema_version, profile, id, kind and params",
        ));
    }
    if value.get("schema_version").and_then(Value::as_i64) != Some(1) {
        return Err(CmdError::input("unsupported recipe schema version"));
    }
    if value.get("profile").and_then(Value::as_str) != Some(profile)
        || value.get("id").and_then(Value::as_str) != Some(name)
    {
        return Err(CmdError::input(
            "recipe profile or ID does not match its file",
        ));
    }
    let Some(kind) = value.get("kind").and_then(Value::as_str) else {
        return Err(CmdError::input("recipe kind is unsupported"));
    };
    if !RECIPE_KINDS.contains(&kind) {
        return Err(CmdError::input("recipe kind is unsupported"));
    }
    let Some(params) = value.get("params").and_then(Value::as_object) else {
        return Err(CmdError::input("recipe params must be an object"));
    };
    match kind {
        "runtime.restart" => {
            let valid = params.len() == 1
                && params
                    .get("startup_wait_s")
                    .and_then(Value::as_i64)
                    .is_some_and(|value| (1..=600).contains(&value));
            if !valid {
                return Err(CmdError::input(
                    "restart recipe needs startup_wait_s in 1..600",
                ));
            }
        }
        "engine.calibrate.measure" => {
            let dir = params.get("report_dir").and_then(Value::as_str);
            let valid = params.len() == 1
                && dir.is_some_and(|dir| {
                    !dir.is_empty() && !dir.contains('\0') && Path::new(dir).is_absolute()
                });
            if !valid {
                return Err(CmdError::input(
                    "calibration recipe needs an absolute report_dir",
                ));
            }
        }
        "components.verify" => {
            let valid = params.keys().all(|key| key == "live")
                && params
                    .get("live")
                    .map(|value| value.is_boolean())
                    .unwrap_or(true);
            if !valid {
                return Err(CmdError::input(
                    "component verification recipe accepts only live=true|false",
                ));
            }
        }
        _ => unreachable!("kind checked above"),
    }
    Ok(())
}

fn default_recipe(platform: &Platform, profile: &str, name: &str, kind: &str) -> CmdResult<Value> {
    if !RECIPE_KINDS.contains(&kind) {
        return Err(CmdError::input(format!(
            "recipe kind is unsupported; expected one of {}",
            RECIPE_KINDS.join(", ")
        )));
    }
    let params = match kind {
        "runtime.restart" => json!({"startup_wait_s": 300}),
        "engine.calibrate.measure" => {
            let base = profile_dir(platform);
            let dir = base.join(".reports");
            let dir = if dir.is_absolute() {
                dir
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(&dir))
                    .unwrap_or(dir)
            };
            json!({"report_dir": dir.to_string_lossy()})
        }
        _ => json!({}),
    };
    let value = json!({
        "schema_version": 1,
        "profile": profile,
        "id": name,
        "kind": kind,
        "params": params,
    });
    validate_recipe(&value, profile, name)?;
    Ok(value)
}

fn recipe_path(dir: &Path, name: &str) -> CmdResult<PathBuf> {
    validate_name("recipe", name)?;
    Ok(dir.join(format!("{name}.json")))
}

fn write_recipe(path: &Path, value: &Value) -> CmdResult<Vec<u8>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            CmdError::data(format!(
                "could not create recipe folder {}: {error}",
                parent.display()
            ))
        })?;
    }
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| CmdError::new(2, format!("could not encode recipe JSON: {error}")))?;
    text.push('\n');
    atomic_write_text(path, &text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))?;
    Ok(text.into_bytes())
}

fn load_recipe(dir: &Path, profile: &str, name: &str) -> CmdResult<(Value, String, Vec<u8>)> {
    let path = recipe_path(dir, name)?;
    let (value, raw) = read_json_file(&path, "recipe")?;
    validate_recipe(&value, profile, name)?;
    let revision = revision_of(&raw);
    Ok((value, revision, raw))
}

fn history_dir(dir: &Path, name: &str) -> PathBuf {
    dir.join(".history").join(name)
}

fn save_history(dir: &Path, name: &str, raw: &[u8]) -> CmdResult<String> {
    let revision = revision_of(raw);
    let hdir = history_dir(dir, name);
    fs::create_dir_all(&hdir).map_err(|error| {
        CmdError::data(format!(
            "could not create recipe history folder {}: {error}",
            hdir.display()
        ))
    })?;
    let path = hdir.join(format!("{revision}.json"));
    if !path.exists() {
        atomic_write_text(&path, std::str::from_utf8(raw).unwrap_or(""))
            .map_err(|error| CmdError::data(format!("could not save recipe history: {error}")))?;
    }
    Ok(revision)
}

fn runs_dir(dir: &Path) -> PathBuf {
    dir.join(".runs")
}

fn valid_operation_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn execute(
    platform: &Platform,
    args: OpsArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        let human_or_json = |value: Value, human: String| -> CmdResult<String> {
            match output {
                OutputFormat::Human => Ok(human),
                OutputFormat::Json => serde_json::to_string(&value)
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
            }
        };
        match &args.command {
            OpsCommand::Info => {
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "ops_info",
                    "recipe_kinds": RECIPE_KINDS,
                    "supported": ["info", "list", "show", "init", "create", "set", "history", "rollback", "plan", "run", "runs", "result"],
                    "unsupported_live": ["edit"],
                    "storage": "<profile_dir>/.ops/<profile>/<name>.json; history in .history/<name>/<revision>.json; journal in .runs/<operation-id>.json",
                    "note": "components.verify executes the read-only component inspection locally; restart and calibration need runtime/calibration authorities that are not ported",
                });
                let human = format!(
                    "ops info\n  recipe kinds: {}\n  supported: info, list, show, init, create, set, history, rollback, plan, run (components.verify), runs, result\n  unsupported live: edit, run (runtime.restart / engine.calibrate.measure)",
                    RECIPE_KINDS.join(", ")
                );
                human_or_json(value, human)
            }
            OpsCommand::Init => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                fs::create_dir_all(&dir).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", dir.display()))
                })?;
                let mut created = Vec::new();
                for (name, kind) in [
                    ("restart", "runtime.restart"),
                    ("calibrate", "engine.calibrate.measure"),
                    ("check", "components.verify"),
                ] {
                    let path = recipe_path(&dir, name)?;
                    if path.exists() {
                        let (existing, _, _) = load_recipe(&dir, &profile, name)?;
                        if existing.get("kind").and_then(Value::as_str) != Some(kind) {
                            return Err(CmdError::data(format!(
                                "recipe {name:?} exists with a different kind; choose another name"
                            )));
                        }
                        continue;
                    }
                    let value = default_recipe(platform, &profile, name, kind)?;
                    write_recipe(&path, &value)?;
                    created.push(name.to_string());
                }
                let human = if created.is_empty() {
                    "Recipes already initialized".to_string()
                } else {
                    format!("Created: {}", created.join(", "))
                };
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_init",
                        "profile": profile,
                        "directory": dir.to_string_lossy(),
                        "created": created,
                    }),
                    human,
                )
            }
            OpsCommand::Create { name, kind } => {
                let profile = parse_profile(&args)?;
                validate_name("recipe", name)?;
                let dir = recipe_dir(platform, &profile)?;
                fs::create_dir_all(&dir).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", dir.display()))
                })?;
                let path = recipe_path(&dir, name)?;
                if fs::symlink_metadata(&path).is_ok() {
                    return Err(CmdError::data(format!("recipe {name:?} already exists")));
                }
                let value = default_recipe(platform, &profile, name, kind)?;
                let raw = write_recipe(&path, &value)?;
                let revision = revision_of(&raw);
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_create",
                        "recipe": value,
                        "revision": revision,
                        "path": path.to_string_lossy(),
                    }),
                    format!("Created recipe {name} ({kind}) at {revision}"),
                )
            }
            OpsCommand::Edit { .. } => Err(CmdError::data(
                "ops edit needs an interactive editor workflow, which is not ported; use ops set KEY=VALUE or edit the recipe file directly",
            )),
            OpsCommand::List => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let mut items = Vec::new();
                if let Ok(entries) = fs::read_dir(&dir) {
                    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
                    paths.sort();
                    for path in paths {
                        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                            continue;
                        }
                        let Some(name) = path.file_stem().and_then(|stem| stem.to_str()) else {
                            continue;
                        };
                        let item = match load_recipe(&dir, &profile, name) {
                            Ok((recipe, revision, _)) => json!({
                                "id": name,
                                "kind": recipe.get("kind").cloned().unwrap_or(Value::Null),
                                "revision": revision,
                            }),
                            Err(error) => json!({"id": name, "error": error.message}),
                        };
                        items.push(item);
                    }
                }
                let human = if items.is_empty() {
                    format!("No recipes; use bitinf ops init --profile {profile}")
                } else {
                    items
                        .iter()
                        .map(|item| {
                            format!(
                                "{}  {}",
                                item["id"].as_str().unwrap_or(""),
                                item.get("kind")
                                    .and_then(Value::as_str)
                                    .or_else(|| item.get("error").and_then(Value::as_str))
                                    .unwrap_or("")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_list",
                        "profile": profile,
                        "directory": dir.to_string_lossy(),
                        "recipes": items,
                    }),
                    human,
                )
            }
            OpsCommand::Show { name } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (recipe, revision, _) = load_recipe(&dir, &profile, name)?;
                let human = serde_json::to_string_pretty(&recipe)
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))?;
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_recipe",
                        "profile": profile,
                        "id": name,
                        "recipe": recipe,
                        "revision": revision,
                    }),
                    human,
                )
            }
            OpsCommand::Set { name, assignment } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (current, previous_revision, raw) = load_recipe(&dir, &profile, name)?;
                let (key, raw_value) = assignment.split_once('=').ok_or_else(|| {
                    CmdError::input("expected a typed recipe parameter as KEY=VALUE")
                })?;
                if raw_value.is_empty() {
                    return Err(CmdError::input("expected a typed recipe parameter as KEY=VALUE"));
                }
                let kind = current.get("kind").and_then(Value::as_str).unwrap_or("");
                let parsed: Value = match (kind, key) {
                    ("runtime.restart", "startup_wait_s") => Value::from(
                        raw_value.parse::<i64>().map_err(|_| {
                            CmdError::input("startup_wait_s must be a whole number")
                        })?,
                    ),
                    ("engine.calibrate.measure", "report_dir") => Value::String(raw_value.to_string()),
                    ("components.verify", "live") if matches!(raw_value, "true" | "false") => {
                        Value::Bool(raw_value == "true")
                    }
                    _ => {
                        return Err(CmdError::input(
                            "parameter is not supported by this recipe kind",
                        ))
                    }
                };
                let mut proposed = current.clone();
                proposed["params"][key] = parsed;
                validate_recipe(&proposed, &profile, name)?;
                save_history(&dir, name, &raw)?;
                let path = recipe_path(&dir, name)?;
                let new_raw = write_recipe(&path, &proposed)?;
                let new_revision = revision_of(&new_raw);
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_set",
                        "recipe": proposed,
                        "previous_revision": previous_revision,
                        "revision": new_revision,
                    }),
                    format!("Saved recipe {name}: {previous_revision} -> {new_revision}"),
                )
            }
            OpsCommand::History { name } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (_, current_revision, _) = load_recipe(&dir, &profile, name)?;
                let hdir = history_dir(&dir, name);
                let mut saved = Vec::new();
                if let Ok(entries) = fs::read_dir(&hdir) {
                    for entry in entries.flatten() {
                        if let Some(stem) = entry.path().file_stem().and_then(|s| s.to_str()) {
                            if stem.len() == 16
                                && stem.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                            {
                                saved.push(stem.to_string());
                            }
                        }
                    }
                }
                saved.sort();
                saved.reverse();
                let mut entries = vec![json!({"revision": current_revision, "current": true})];
                for revision in saved.into_iter().filter(|r| *r != current_revision) {
                    entries.push(json!({"revision": revision, "current": false}));
                }
                let human = entries
                    .iter()
                    .map(|item| {
                        format!(
                            "{}  {}",
                            item["revision"].as_str().unwrap_or(""),
                            if item["current"].as_bool() == Some(true) {
                                "current"
                            } else {
                                "saved"
                            }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_history",
                        "profile": profile,
                        "recipe": name,
                        "history": entries,
                    }),
                    human,
                )
            }
            OpsCommand::Rollback { name, to } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (_, previous_revision, current_raw) = load_recipe(&dir, &profile, name)?;
                let target = to.as_deref().ok_or_else(|| {
                    CmdError::input("--to REVISION is required (a full 16-character revision)")
                })?;
                if target.len() != 16
                    || !target
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                {
                    return Err(CmdError::input(
                        "rollback target must be a full 16-character lowercase revision",
                    ));
                }
                let path = history_dir(&dir, name).join(format!("{target}.json"));
                let bytes = fs::read(&path).map_err(|_| {
                    CmdError::data(format!("recipe revision {target} was not found"))
                })?;
                if revision_of(&bytes) != target {
                    return Err(CmdError::data(format!(
                        "recipe history content does not match revision {target}"
                    )));
                }
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| CmdError::data("recipe history is not UTF-8"))?;
                let value: Value = serde_json::from_str(text)
                    .map_err(|error| CmdError::data(format!("recipe history JSON is invalid: {error}")))?;
                validate_recipe(&value, &profile, name)?;
                save_history(&dir, name, &current_raw)?;
                let recipe_path = recipe_path(&dir, name)?;
                let new_raw = write_recipe(&recipe_path, &value)?;
                let new_revision = revision_of(&new_raw);
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_rollback",
                        "recipe": value,
                        "previous_revision": previous_revision,
                        "revision": new_revision,
                    }),
                    format!("Restored recipe {name}: {previous_revision} -> {new_revision}"),
                )
            }
            OpsCommand::Plan { name } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (recipe, revision, _) = load_recipe(&dir, &profile, name)?;
                let kind = recipe.get("kind").and_then(Value::as_str).unwrap_or("");
                let operation = match kind {
                    "components.verify" => {
                        let resolved = resolve_profile_or_config(platform, &profile)?;
                        let inspection = inspect_path(&resolved.source_config);
                        let ok = inspection.ok;
                        let inspection_value = serde_json::to_value(&inspection).map_err(|error| {
                            CmdError::new(2, format!("could not encode inspection: {error}"))
                        })?;
                        json!({
                            "ok": ok,
                            "exit_code": if ok { 0 } else { 5 },
                            "kind": kind,
                            "inspection": inspection_value,
                            "run_effects": {"read_components": true, "query_host_gpus": recipe["params"]["live"].as_bool().unwrap_or(false), "write_files": false},
                        })
                    }
                    "runtime.restart" => json!({
                        "ok": true,
                        "exit_code": 0,
                        "kind": kind,
                        "reason": "run stops any recorded launch for the profile and starts a detached engine supervisor; no HTTP server is started by this port",
                        "run_effects": {"stop_recorded_launch": true, "start_detached_engine": true, "available": true},
                    }),
                    _ => json!({
                        "ok": true,
                        "exit_code": 0,
                        "kind": kind,
                        "reason": "run validates the profile and writes a calibration preview report; the engine measurement sweep is not ported (dry_run/measured:false)",
                        "run_effects": {"write_preview_report": true, "start_engine_for_decode_sweep": false, "available": true},
                    }),
                };
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_plan",
                        "profile": profile,
                        "recipe": name,
                        "recipe_revision": revision,
                        "recipe_kind": kind,
                        "operation": operation,
                        "would_execute": false,
                    }),
                    serde_json::to_string_pretty(&operation)
                        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))?,
                )
            }
            OpsCommand::Run { name, exclusive } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let (recipe, revision, _) = load_recipe(&dir, &profile, name)?;
                let kind = recipe.get("kind").and_then(Value::as_str).unwrap_or("");
                if kind == "engine.calibrate.measure" && !exclusive {
                    return Err(CmdError::input(
                        "calibration recipe requires --exclusive for each run",
                    ));
                }
                let started = now_nanos();
                let operation_id = format!("op-{started}-{}", std::process::id());
                let (result, state) = match kind {
                    "components.verify" => {
                        let resolved = resolve_profile_or_config(platform, &profile)?;
                        let inspection = inspect_path(&resolved.source_config);
                        let ok = inspection.ok;
                        let inspection_value = serde_json::to_value(&inspection).map_err(|error| {
                            CmdError::new(2, format!("could not encode inspection: {error}"))
                        })?;
                        (
                            json!({
                                "ok": ok,
                                "exit_code": if ok { 0 } else { 5 },
                                "inspection": inspection_value,
                            }),
                            if ok { "completed" } else { "failed" },
                        )
                    }
                    "runtime.restart" => {
                        let startup_wait = recipe["params"]["startup_wait_s"]
                            .as_u64()
                            .unwrap_or(300)
                            .clamp(1, 600);
                        let stopped = match stop_recorded_launch(platform, &profile) {
                            Ok(value) => Some(value),
                            Err(error) if error.message.contains("no recorded launch") => None,
                            Err(error) => return Err(error),
                        };
                        let started_engine =
                            start_detached_engine(platform, &profile, startup_wait as f64, "127.0.0.1", None)?;
                        (
                            json!({
                                "ok": true,
                                "exit_code": 0,
                                "restarted": true,
                                "stopped": stopped,
                                "started": started_engine,
                                "startup_wait_s": startup_wait,
                                "note": "stopped the recorded engine supervisor and started a detached engine; no HTTP server is started by this port",
                            }),
                            "completed",
                        )
                    }
                    "engine.calibrate.measure" => {
                        // Typed safe dry-run: validate the profile and write a
                        // preview report; no engine sweep or measurement runs.
                        let resolved = resolve_profile_or_config(platform, &profile)?;
                        let report_dir = recipe["params"]["report_dir"]
                            .as_str()
                            .ok_or_else(|| CmdError::data("calibration recipe has no report_dir"))?;
                        let report_dir = PathBuf::from(report_dir);
                        if !report_dir.is_absolute() {
                            return Err(CmdError::data(
                                "calibration recipe report_dir must be absolute",
                            ));
                        }
                        fs::create_dir_all(&report_dir).map_err(|error| {
                            CmdError::data(format!(
                                "could not create report_dir {}: {error}",
                                report_dir.display()
                            ))
                        })?;
                        let report_path = report_dir.join(format!("calibration-preview-{operation_id}.json"));
                        let preview = json!({
                            "schema_version": 1,
                            "kind": "calibration_preview",
                            "profile": profile,
                            "run_config": resolved.source_config.to_string_lossy(),
                            "exclusive_ack": exclusive,
                            "measured": false,
                            "dry_run": true,
                            "note": "the calibration measurement sweep is not ported; this report records the validated profile and acknowledged exclusive run only",
                        });
                        let mut text = serde_json::to_string_pretty(&preview)
                            .map_err(|error| CmdError::new(2, format!("could not encode preview: {error}")))?;
                        text.push('\n');
                        atomic_write_text(&report_path, &text).map_err(|error| {
                            CmdError::data(format!(
                                "could not write calibration preview {}: {error}",
                                report_path.display()
                            ))
                        })?;
                        (
                            json!({
                                "ok": true,
                                "exit_code": 0,
                                "dry_run": true,
                                "measured": false,
                                "report_path": report_path.to_string_lossy(),
                            }),
                            "completed",
                        )
                    }
                    other => {
                        return Err(CmdError::data(format!(
                            "ops run for {other} is not supported (expected runtime.restart, engine.calibrate.measure or components.verify)"
                        )))
                    }
                };
                let record = json!({
                    "schema_version": 1,
                    "kind": "ops_run",
                    "operation_id": operation_id,
                    "profile": profile,
                    "recipe": name,
                    "recipe_revision": revision,
                    "recipe_kind": kind,
                    "state": state,
                    "started_at": started as f64 / 1e9,
                    "finished_at": now_nanos() as f64 / 1e9,
                    "result": result,
                });
                let journal = runs_dir(&dir);
                fs::create_dir_all(&journal).map_err(|error| {
                    CmdError::data(format!("could not create {}: {error}", journal.display()))
                })?;
                let record_path = journal.join(format!("{operation_id}.json"));
                let mut text = serde_json::to_string_pretty(&record)
                    .map_err(|error| CmdError::new(2, format!("could not encode record: {error}")))?;
                text.push('\n');
                atomic_write_text(&record_path, &text).map_err(|error| {
                    CmdError::data(format!("could not write {}: {error}", record_path.display()))
                })?;
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_run",
                        "operation": record,
                        "record_path": record_path.to_string_lossy(),
                    }),
                    serde_json::to_string_pretty(&record)
                        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))?,
                )
            }
            OpsCommand::Runs { limit } => {
                let profile = parse_profile(&args)?;
                let dir = recipe_dir(platform, &profile)?;
                let journal = runs_dir(&dir);
                let mut records = Vec::new();
                if let Ok(entries) = fs::read_dir(&journal) {
                    let mut paths: Vec<PathBuf> = entries
                        .flatten()
                        .map(|entry| entry.path())
                        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
                        .collect();
                    paths.sort();
                    paths.reverse();
                    for path in paths.into_iter().take(*limit) {
                        if let Ok((value, _)) = read_json_file(&path, "operation record") {
                            records.push(value);
                        }
                    }
                }
                let human = if records.is_empty() {
                    "No operation runs recorded".to_string()
                } else {
                    records
                        .iter()
                        .map(|record| {
                            format!(
                                "{}  {}",
                                record.get("operation_id").and_then(Value::as_str).unwrap_or(""),
                                record.get("state").and_then(Value::as_str).unwrap_or("?")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_runs",
                        "profile": profile,
                        "runs": records,
                    }),
                    human,
                )
            }
            OpsCommand::Result { operation_id } => {
                let profile = parse_profile(&args)?;
                if !valid_operation_id(operation_id) {
                    return Err(CmdError::input("invalid operation id"));
                }
                let dir = recipe_dir(platform, &profile)?;
                let path = runs_dir(&dir).join(format!("{operation_id}.json"));
                let (record, _) = read_json_file(&path, "operation record")?;
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "ops_result",
                        "profile": profile,
                        "operation_id": operation_id,
                        "record": record,
                    }),
                    serde_json::to_string_pretty(&record)
                        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))?,
                )
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: OpsArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(execute(&platform, args, &mut out, &mut err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;

    fn platform(home: &Path) -> Platform {
        Platform::new(false, home, EnvMap::new())
    }

    fn run_on(platform: &Platform, args: OpsArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn temp(label: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-ops-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn info_lists_kinds_and_limits() {
        let root = temp("info");
        let (code, out, _) = run_on(
            &platform(&root),
            OpsArgs {
                command: OpsCommand::Info,
                profile: None,
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "ops_info");
        assert_eq!(value["recipe_kinds"][0], "runtime.restart");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn list_reads_recipe_folder_under_profile_dir() {
        let root = temp("list");
        let dir = root
            .join(".config")
            .join(crate::a5_common::legacy_name())
            .join("profiles")
            .join(".ops")
            .join("demo");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("restart.json"),
            r#"{"schema_version":1,"profile":"demo","id":"restart","kind":"runtime.restart","params":{"startup_wait_s":300}}"#,
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(&root),
            OpsArgs {
                command: OpsCommand::List,
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["recipes"][0]["id"], "restart");
        assert_eq!(value["recipes"][0]["kind"], "runtime.restart");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn missing_profile_is_input_error() {
        let root = temp("missing");
        let (code, out, _) = run_on(
            &platform(&root),
            OpsArgs {
                command: OpsCommand::List,
                profile: None,
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn init_create_set_history_rollback_round_trip() {
        let root = temp("state");
        let platform = platform(&root);
        let dir = recipe_dir(&platform, "demo").unwrap();
        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Init,
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["created"], json!(["restart", "calibrate", "check"]));
        assert!(dir.join("check.json").is_file());

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Set {
                    name: "restart".into(),
                    assignment: "startup_wait_s=42".into(),
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let previous = value["previous_revision"].as_str().unwrap().to_string();
        assert_eq!(value["recipe"]["params"]["startup_wait_s"], 42);
        let current = value["revision"].as_str().unwrap().to_string();

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::History {
                    name: "restart".into(),
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["history"][0]["revision"], current);
        assert!(value["history"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["revision"] == previous));

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Rollback {
                    name: "restart".into(),
                    to: Some(previous.clone()),
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["recipe"]["params"]["startup_wait_s"], 300);
        let restored = load_recipe(&dir, "demo", "restart").unwrap();
        assert_eq!(restored.0["params"]["startup_wait_s"], 300);

        // Invalid typed value is rejected and leaves the recipe unchanged.
        let (code, _, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Set {
                    name: "restart".into(),
                    assignment: "startup_wait_s=0".into(),
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn run_components_verify_plans_and_records_journal() {
        let root = temp("run");
        let platform = platform(&root);
        // A saved profile pointing at a run config.
        let profiles = root
            .join(".config")
            .join(crate::a5_common::legacy_name())
            .join("profiles");
        fs::create_dir_all(&profiles).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/opt/engine", "tokenizer": "/opt/tok", "args": []
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            profiles.join("demo.json"),
            serde_json::to_string(&json!({
                "schema_version": 1, "id": "demo", "source_config": config.to_string_lossy(), "overrides": {}
            }))
            .unwrap(),
        )
        .unwrap();
        let dir = recipe_dir(&platform, "demo").unwrap();
        run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Init,
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Plan {
                    name: "check".into(),
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "ops_plan");
        assert_eq!(value["recipe_kind"], "components.verify");
        assert_eq!(value["operation"]["kind"], "components.verify");
        assert_eq!(value["would_execute"], false);

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Run {
                    name: "check".into(),
                    exclusive: false,
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let operation_id = value["operation"]["operation_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(value["operation"]["recipe_kind"], "components.verify");
        assert!(dir
            .join(".runs")
            .join(format!("{operation_id}.json"))
            .is_file());

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Runs { limit: 20 },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["runs"].as_array().unwrap().len(), 1);

        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Result { operation_id },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["record"]["recipe"], "check");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn run_calibrate_requires_exclusive_and_writes_preview() {
        let root = temp("calibrate");
        let platform = platform(&root);
        let profiles = root
            .join(".config")
            .join(crate::a5_common::legacy_name())
            .join("profiles");
        fs::create_dir_all(&profiles).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": "/opt/engine", "tokenizer": "/opt/tok", "args": []
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            profiles.join("demo.json"),
            serde_json::to_string(&json!({
                "schema_version": 1, "id": "demo", "source_config": config.to_string_lossy(), "overrides": {}
            }))
            .unwrap(),
        )
        .unwrap();
        run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Init,
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Run {
                    name: "calibrate".into(),
                    exclusive: false,
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2, "{out}");
        let (code, out, _) = run_on(
            &platform,
            OpsArgs {
                command: OpsCommand::Run {
                    name: "calibrate".into(),
                    exclusive: true,
                },
                profile: Some("demo".into()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["operation"]["state"], "completed");
        assert_eq!(value["operation"]["result"]["dry_run"], true);
        assert_eq!(value["operation"]["result"]["measured"], false);
        let report = value["operation"]["result"]["report_path"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(Path::new(&report).is_file());
        let saved: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
        assert_eq!(saved["kind"], "calibration_preview");
        let _ = fs::remove_dir_all(root);
    }
}
