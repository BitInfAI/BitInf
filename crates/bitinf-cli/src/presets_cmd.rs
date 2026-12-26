//! `bitinf presets`: file-backed management of saved tuning presets.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/tune_commands.py::add_presets`
//! and `legacy_control/presets.py` (schema `legacy.preset/1`, store at
//! `legacy_PRESET_DIR` or `<profile_dir>/../presets`, active slots in
//! `active.json`). This port reads and writes the preset folder itself:
//! list/show/validate/apply/rename/delete/undo/export/import/effective/off.
//! `recheck` records a structural check only (`measured: false`): the engine
//! measurement that legacy's re-check runs is not ported. `status` reports
//! the active preset a configuration would start with.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::download::atomic_write_text;
use bitinf_control::feed_fetch::sha256_hex;
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{
    finish_ok, profile_dir, read_json_file, resolve_profile_or_config, CmdError, CmdResult,
    OutputFormat,
};

fn preset_schema() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| crate::a5_common::legacy_dot("preset/1"))
        .as_str()
}

#[derive(Debug, Args)]
#[command(about = "Manage saved tuning presets (file-backed; recheck is structural only)")]
#[command(
    after_help = "Writes only the preset folder (preset files and active.json). `recheck` does not measure performance (engine measurement is not ported) and records measured:false."
)]
pub struct PresetsArgs {
    #[command(subcommand)]
    command: PresetsCommand,
    /// Preset folder (default: legacy_PRESET_DIR or <profile_dir>/../presets)
    #[arg(long, value_name = "DIR", global = true)]
    dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum PresetsCommand {
    /// List every saved preset (or those matching --model)
    List {
        /// Only presets whose model or quant contains this text
        #[arg(long)]
        model: Option<String>,
    },
    /// Show one preset in full (id, unique id prefix of 4+ chars, or exact name)
    Show {
        /// Preset reference
        preset: String,
    },
    /// Validate one preset file against the preset schema
    Validate {
        /// Preset JSON file
        file: PathBuf,
    },
    /// Which preset a configuration would start with, and whether it still resolves
    Status {
        /// Saved profile name or run-config JSON path
        target: String,
    },
    /// Make a preset the active one for its choices (the previous one is kept for undo)
    Apply {
        /// Preset reference
        preset: String,
    },
    /// Give a preset another name
    Rename {
        /// Preset reference
        preset: String,
        /// New unique name
        name: String,
    },
    /// Delete a preset (its files under the preset folder only)
    Delete {
        /// Preset reference
        preset: String,
    },
    /// Go back to the preset that was active before (or switch the slot off)
    Undo {
        /// Preset reference (omit with --config)
        preset: Option<String>,
        /// Profile name or run config whose slot to undo
        #[arg(long)]
        config: Option<String>,
    },
    /// Write a preset to a NEW file (or print it)
    Export {
        /// Preset reference
        preset: String,
        /// Destination file (must not exist)
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Read a preset from a file under a new id and unique name
    Import {
        /// Preset JSON file
        file: PathBuf,
    },
    /// What a start with these choices would run: the active preset's settings on top of the configuration
    Effective {
        /// Saved profile name or run-config JSON path
        target: String,
    },
    /// Switch the active preset off for these choices (the preset is kept)
    Off {
        /// Saved profile name or run-config JSON path
        target: String,
    },
    /// Recheck a preset against a target: structural check only (no measurement)
    Recheck {
        /// Preset reference
        preset: String,
        /// Saved profile name or run-config JSON path
        target: String,
    },
}

fn preset_dir(platform: &Platform, explicit: Option<&PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path.clone();
    }
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("PRESET_DIR")) {
        return PathBuf::from(path);
    }
    profile_dir(platform)
        .parent()
        .map(|parent| parent.join("presets"))
        .unwrap_or_else(|| profile_dir(platform).join("presets"))
}

fn validate_preset(value: &Value, expected_id: Option<&str>) -> CmdResult<()> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::input("preset must contain a JSON object"));
    };
    if value.get("schema").and_then(Value::as_str) != Some(preset_schema()) {
        return Err(CmdError::input(format!(
            "preset schema must be {:?}",
            preset_schema()
        )));
    }
    if let Some(id) = value.get("id").and_then(Value::as_str) {
        let valid = id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit());
        if !valid {
            return Err(CmdError::input(
                "preset id must be 32 hexadecimal characters",
            ));
        }
        if let Some(expected) = expected_id {
            if id != expected {
                return Err(CmdError::input("preset id does not match its filename"));
            }
        }
    }
    if let Some(name) = object.get("name") {
        if !name.is_string() {
            return Err(CmdError::input("preset name must be a string"));
        }
    }
    for key in ["choices", "identity", "settings"] {
        if let Some(item) = object.get(key) {
            if !item.is_object() {
                return Err(CmdError::input(format!("preset {key} must be an object")));
            }
        }
    }
    Ok(())
}

fn atomic_json(path: &Path, value: &Value) -> CmdResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CmdError::data(format!(
                    "could not create preset folder {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| CmdError::new(2, format!("could not encode preset JSON: {error}")))?;
    text.push('\n');
    atomic_write_text(path, &text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))
}

fn active_ids(dir: &Path) -> Vec<String> {
    let Ok((index, _)) = read_json_file(&dir.join("active.json"), "preset index") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(entries) = index.as_object() {
        for entry in entries.values() {
            if let Some(id) = entry.get("active").and_then(Value::as_str) {
                out.push(id.to_string());
            }
        }
    }
    out
}

fn load_index(dir: &Path) -> Value {
    match read_json_file(&dir.join("active.json"), "preset index") {
        Ok((value, _)) if value.is_object() => value,
        _ => json!({}),
    }
}

fn preset_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map(|entries| entries.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default();
    paths.retain(|path| {
        path.file_name().and_then(|name| name.to_str()) != Some("active.json")
            && path.extension().and_then(|ext| ext.to_str()) == Some("json")
    });
    paths.sort();
    paths
}

fn load_presets(dir: &Path) -> Vec<(PathBuf, Value)> {
    let mut out = Vec::new();
    for path in preset_paths(dir) {
        let Ok((data, _)) = read_json_file(&path, "preset") else {
            continue;
        };
        if data.get("schema").and_then(Value::as_str) != Some(preset_schema()) {
            continue;
        }
        out.push((path, data));
    }
    out
}

fn find_preset(dir: &Path, reference: &str) -> CmdResult<(PathBuf, Value)> {
    let rows = load_presets(dir);
    let exact: Vec<&(PathBuf, Value)> = rows
        .iter()
        .filter(|(_, data)| data.get("id").and_then(Value::as_str) == Some(reference))
        .collect();
    let candidates: Vec<&(PathBuf, Value)> = if !exact.is_empty() {
        exact
    } else {
        rows.iter()
            .filter(|(_, data)| {
                let id = data.get("id").and_then(Value::as_str).unwrap_or("");
                let name = data.get("name").and_then(Value::as_str).unwrap_or("");
                (reference.len() >= 4 && id.starts_with(reference))
                    || name.eq_ignore_ascii_case(reference)
            })
            .collect()
    };
    if candidates.is_empty() {
        return Err(CmdError::data(format!("no preset called '{reference}'")));
    }
    if candidates.len() > 1 {
        return Err(CmdError::input(format!(
            "'{reference}' matches {} presets; use the id",
            candidates.len()
        )));
    }
    Ok(candidates[0].clone())
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .filter(|value| !value.starts_with("--"))
        .cloned()
}

fn quant_of(text: &str) -> Option<String> {
    for token in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let upper = token.to_ascii_uppercase();
        let bytes = upper.as_bytes();
        let quant = upper == "BF16"
            || upper == "F16"
            || (upper.starts_with('Q') && bytes.get(1).is_some_and(u8::is_ascii_digit))
            || (upper.starts_with("IQ") && bytes.get(2).is_some_and(u8::is_ascii_digit));
        if quant {
            return Some(upper);
        }
    }
    None
}

/// The choices a preset belongs to, read from one run config the way
/// `presets.choices_from_config` does for the fields this port knows.
fn choices_from_config(cfg: &Value, use_case: &str) -> Value {
    let args: Vec<String> = cfg
        .get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let native = flag_value(&args, "--native")
        .or_else(|| flag_value(&args, "--model"))
        .unwrap_or_default();
    let model = cfg
        .get("model_name")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or_else(|| {
            Path::new(&native)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "model".to_string());
    let quant = quant_of(&native).or_else(|| quant_of(&model));
    let context = flag_value(&args, "--max-context").and_then(|text| text.parse::<i64>().ok());
    let kv = flag_value(&args, "--kv").unwrap_or_else(|| "int8".to_string());
    let goal = if cfg.get("ui_resource_profile").and_then(Value::as_str) == Some("work") {
        "room"
    } else {
        "speed"
    };
    let reserve_mib = cfg
        .get("vram_reserve_mib")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let vision = cfg.get("ui_vision_enabled").and_then(Value::as_bool) == Some(true)
        || args.iter().any(|arg| arg == "--vision");
    let family = cfg
        .get("family")
        .and_then(Value::as_str)
        .unwrap_or("flash-next")
        .to_string();
    json!({
        "model": model,
        "quant": quant,
        "model_file": native,
        "context": context,
        "kv": kv,
        "vision": vision,
        "goal": goal,
        "reserve_mib": reserve_mib,
        "use": use_case,
        "family": family,
    })
}

fn slot_key(choices: &Value) -> String {
    let canonical = serde_json::to_string(choices).unwrap_or_default();
    sha256_hex(canonical.as_bytes())
}

fn target_choices(platform: &Platform, target: &str) -> CmdResult<(Value, Value)> {
    let resolved = resolve_profile_or_config(platform, target)?;
    let cfg = resolved.run.to_value();
    let choices = choices_from_config(&cfg, "chat");
    Ok((choices, cfg))
}

fn preset_slot(preset: &Value, choices: &Value) -> String {
    preset
        .get("slot")
        .and_then(Value::as_str)
        .filter(|slot| !slot.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| slot_key(choices))
}

fn overlay_config(mut cfg: Value, preset: &Value) -> Value {
    let Some(settings) = preset.get("settings").and_then(Value::as_object) else {
        return cfg;
    };
    if let Some(args_settings) = settings.get("args").and_then(Value::as_object) {
        if let Some(target_args) = cfg.get_mut("args").and_then(Value::as_array_mut) {
            for (key, value) in args_settings {
                let flag = if key.starts_with('-') {
                    key.clone()
                } else {
                    format!("--{key}")
                };
                let old_args = std::mem::take(target_args);
                let mut filtered = Vec::with_capacity(old_args.len() + 1);
                let mut index = 0;
                while index < old_args.len() {
                    if old_args[index].as_str() == Some(flag.as_str()) {
                        index += 1;
                        if index < old_args.len()
                            && old_args[index]
                                .as_str()
                                .is_some_and(|text| !text.starts_with("--"))
                        {
                            index += 1;
                        }
                        continue;
                    }
                    filtered.push(old_args[index].clone());
                    index += 1;
                }
                *target_args = filtered;
                match value {
                    Value::Bool(true) => target_args.push(Value::String(flag)),
                    Value::Bool(false) | Value::Null => {}
                    other => {
                        target_args.push(Value::String(flag));
                        target_args.push(Value::String(match other {
                            Value::String(text) => text.clone(),
                            other => other.to_string(),
                        }));
                    }
                }
            }
        }
    }
    if let Some(env_settings) = settings.get("env").and_then(Value::as_object) {
        let env = cfg
            .as_object_mut()
            .map(|object| object.entry("env".to_string()).or_insert_with(|| json!({})))
            .and_then(Value::as_object_mut);
        if let Some(env) = env {
            for (key, value) in env_settings {
                match value {
                    Value::String(text) => {
                        env.insert(key.clone(), Value::String(text.clone()));
                    }
                    Value::Null => {
                        env.remove(key);
                    }
                    Value::Bool(true) => {
                        env.insert(key.clone(), Value::String("1".to_string()));
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(per_request) = settings.get("per_request").and_then(Value::as_object) {
        let object = cfg.as_object_mut();
        if let Some(object) = object {
            let sampling = object
                .entry("sampling".to_string())
                .or_insert_with(|| json!({}));
            if let Some(sampling) = sampling.as_object_mut() {
                for (key, value) in per_request {
                    sampling.insert(key.clone(), value.clone());
                }
            }
        }
    }
    cfg
}

fn unique_import_name(dir: &Path, wanted: &str) -> String {
    let existing: Vec<String> = load_presets(dir)
        .iter()
        .filter_map(|(_, data)| {
            data.get("name")
                .and_then(Value::as_str)
                .map(|n| n.to_lowercase())
        })
        .collect();
    let base = if wanted.trim().is_empty() {
        "Imported preset".to_string()
    } else {
        wanted.trim().to_string()
    };
    if !existing.contains(&base.to_lowercase()) {
        return base;
    }
    let first = format!("{base} (imported)");
    if !existing.contains(&first.to_lowercase()) {
        return first;
    }
    for index in 2..10_000 {
        let candidate = format!("{base} (imported {index})");
        if !existing.contains(&candidate.to_lowercase()) {
            return candidate;
        }
    }
    format!("{base} (imported)")
}

fn new_preset_id(dir: &Path) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    for salt in 0..10_000u32 {
        let digest = sha256_hex(format!("{nanos}-{salt}").as_bytes());
        let digest: String = digest.chars().take(32).collect();
        if !dir.join(format!("{digest}.json")).exists() {
            return digest;
        }
    }
    sha256_hex(format!("{nanos}-fallback").as_bytes())
        .chars()
        .take(32)
        .collect()
}

fn write_new_file(path: &Path, value: &Value) -> CmdResult<()> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(CmdError::input(format!(
            "refusing to overwrite existing file {}",
            path.display()
        )));
    }
    atomic_json(path, value)
}

fn pretty(value: &Value) -> CmdResult<String> {
    serde_json::to_string_pretty(value)
        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))
}

fn execute(
    platform: &Platform,
    args: PresetsArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let dir = preset_dir(platform, args.dir.as_ref());
    let result = (|| -> CmdResult<String> {
        match args.command {
            PresetsCommand::List { model } => {
                let active = active_ids(&dir);
                let mut rows = Vec::new();
                for (_path, data) in load_presets(&dir) {
                    if let Some(needle) = &model {
                        let choices = data.get("choices").cloned().unwrap_or(json!({}));
                        if !choices
                            .to_string()
                            .to_lowercase()
                            .contains(&needle.to_lowercase())
                        {
                            continue;
                        }
                    }
                    let id = data.get("id").and_then(Value::as_str).unwrap_or("");
                    rows.push(json!({
                        "id": id,
                        "name": data.get("name").cloned().unwrap_or(Value::Null),
                        "created_epoch": data.get("created_epoch").cloned().unwrap_or(json!(0)),
                        "active": active.iter().any(|a| a == id),
                        "choices": data.get("choices").cloned().unwrap_or(json!({})),
                    }));
                }
                rows.sort_by(|a, b| {
                    b["created_epoch"]
                        .as_f64()
                        .unwrap_or(0.0)
                        .partial_cmp(&a["created_epoch"].as_f64().unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let human = if rows.is_empty() {
                    "No saved presets.".to_string()
                } else {
                    rows.iter()
                        .map(|row| {
                            format!(
                                "{}{}  {}",
                                row["id"].as_str().unwrap_or(""),
                                if row["active"].as_bool() == Some(true) {
                                    "*"
                                } else {
                                    " "
                                },
                                row["name"].as_str().unwrap_or("(unnamed)")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "presets_list",
                        "dir": dir.to_string_lossy(),
                        "presets": rows,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Show { preset } => {
                let (path, data) = find_preset(&dir, &preset)?;
                validate_preset(&data, None)?;
                let human = pretty(&data)?;
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset",
                        "path": path.to_string_lossy(),
                        "preset": data,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Validate { file } => {
                let (data, _) = read_json_file(&file, "preset")?;
                validate_preset(&data, None)?;
                let name = data
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("(unnamed)");
                let id = data.get("id").and_then(Value::as_str).unwrap_or("");
                match output {
                    OutputFormat::Human => {
                        Ok(format!("{}: valid preset {id} ({name})", file.display()))
                    }
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_validation",
                        "path": file.to_string_lossy(),
                        "valid": true,
                        "id": id,
                        "name": name,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Status { target } => {
                let (choices, _cfg) = target_choices(platform, &target)?;
                let slot = slot_key(&choices);
                let index = load_index(&dir);
                let active_id = index
                    .get(&slot)
                    .and_then(|entry| entry.get("active"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let (active, valid) = match &active_id {
                    Some(id) => match read_json_file(&dir.join(format!("{id}.json")), "preset") {
                        Ok((data, _)) if validate_preset(&data, None).is_ok() => (Some(data), true),
                        _ => (None, false),
                    },
                    None => (None, true),
                };
                let human = match &active_id {
                    Some(id) if valid => format!(
                        "slot {slot}: active preset {id} ({})",
                        active
                            .as_ref()
                            .and_then(|data| data.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("(unnamed)")
                    ),
                    Some(id) => format!("slot {slot}: active preset {id} is missing or invalid"),
                    None => format!("slot {slot}: no active preset (standard settings)"),
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_status",
                        "target": target,
                        "slot": slot,
                        "choices": choices,
                        "active_id": active_id,
                        "active": active,
                        "valid": valid,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Apply { preset } => {
                let (_path, mut data) = find_preset(&dir, &preset)?;
                validate_preset(&data, None)?;
                let id = data
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CmdError::data("preset has no id"))?
                    .to_string();
                let choices = data.get("choices").cloned().unwrap_or(json!({}));
                let slot = preset_slot(&data, &choices);
                let mut index = load_index(&dir);
                if !index.is_object() {
                    index = json!({});
                }
                let previous = index
                    .get(&slot)
                    .and_then(|entry| entry.get("active"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                index[&slot] = json!({
                    "active": id,
                    "previous": previous,
                });
                atomic_json(&dir.join("active.json"), &index)?;
                // Keep the preset's own slot in sync with the index key.
                data["slot"] = json!(slot);
                let preset_file = dir.join(format!("{id}.json"));
                let _ = atomic_json(&preset_file, &data);
                match output {
                    OutputFormat::Human => Ok(format!(
                        "Activated preset {} for slot {slot}{}",
                        id,
                        previous
                            .map(|prev| format!(" (previous: {prev})"))
                            .unwrap_or_default()
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_apply",
                        "preset": data,
                        "slot": slot,
                        "previous": previous,
                        "active_index": dir.join("active.json").to_string_lossy(),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Rename { preset, name } => {
                let (path, mut data) = find_preset(&dir, &preset)?;
                if name.trim().is_empty() || name.chars().count() > 120 {
                    return Err(CmdError::input(
                        "preset name must contain 1..120 characters",
                    ));
                }
                let id = data
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                for (_, other) in load_presets(&dir) {
                    if other.get("id").and_then(Value::as_str) != Some(id.as_str())
                        && other
                            .get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|existing| existing.eq_ignore_ascii_case(&name))
                    {
                        return Err(CmdError::input("another preset already has that name"));
                    }
                }
                data["name"] = json!(name);
                atomic_json(&path, &data)?;
                match output {
                    OutputFormat::Human => Ok(format!("Renamed preset {id} to {name}")),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_rename",
                        "preset": data,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Delete { preset } => {
                let (path, data) = find_preset(&dir, &preset)?;
                let id = data
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                fs::remove_file(&path).map_err(|error| {
                    CmdError::data(format!("could not delete {}: {error}", path.display()))
                })?;
                let mut index = load_index(&dir);
                if let Some(entries) = index.as_object_mut() {
                    let mut empty_slots = Vec::new();
                    for (slot, entry) in entries.iter_mut() {
                        let mut changed = false;
                        if entry.get("active").and_then(Value::as_str) == Some(id.as_str()) {
                            entry["active"] = Value::Null;
                            changed = true;
                        }
                        if entry.get("previous").and_then(Value::as_str) == Some(id.as_str()) {
                            entry["previous"] = Value::Null;
                            changed = true;
                        }
                        if changed
                            && entry.get("active").map(Value::is_null).unwrap_or(true)
                            && entry.get("previous").map(Value::is_null).unwrap_or(true)
                        {
                            empty_slots.push(slot.clone());
                        }
                    }
                    for slot in empty_slots {
                        entries.remove(&slot);
                    }
                }
                if dir.join("active.json").exists() {
                    atomic_json(&dir.join("active.json"), &index)?;
                }
                match output {
                    OutputFormat::Human => Ok(format!("Deleted preset {id}")),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_delete",
                        "deleted": id,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Undo { preset, config } => {
                let slot = if let Some(target) = &config {
                    let (choices, _cfg) = target_choices(platform, target)?;
                    slot_key(&choices)
                } else {
                    let reference = preset.as_deref().ok_or_else(|| {
                        CmdError::input("presets undo needs a preset or --config TARGET")
                    })?;
                    let (_, data) = find_preset(&dir, reference)?;
                    let choices = data.get("choices").cloned().unwrap_or(json!({}));
                    preset_slot(&data, &choices)
                };
                let mut index = load_index(&dir);
                let previous = index
                    .get(&slot)
                    .and_then(|entry| entry.get("previous"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let restored = match &previous {
                    Some(id) => match read_json_file(&dir.join(format!("{id}.json")), "preset") {
                        Ok((data, _)) if validate_preset(&data, None).is_ok() => Some(data),
                        _ => None,
                    },
                    None => None,
                };
                if let Some(entries) = index.as_object_mut() {
                    match &previous {
                        Some(id) if restored.is_some() => {
                            entries.insert(slot.clone(), json!({"active": id}));
                        }
                        _ => {
                            entries.remove(&slot);
                        }
                    }
                }
                atomic_json(&dir.join("active.json"), &index)?;
                match output {
                    OutputFormat::Human => Ok(match (&previous, &restored) {
                        (Some(id), Some(_)) => format!("Restored preset {id} for slot {slot}"),
                        _ => format!("Slot {slot} is back to the standard settings"),
                    }),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_undo",
                        "slot": slot,
                        "active": previous,
                        "restored": restored,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Export { preset, file } => {
                let (_path, data) = find_preset(&dir, &preset)?;
                validate_preset(&data, None)?;
                if let Some(file) = &file {
                    write_new_file(file, &data)?;
                }
                match output {
                    OutputFormat::Human => pretty(&data),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_export",
                        "preset": data,
                        "file": file.as_ref().map(|path| path.to_string_lossy()),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Import { file } => {
                let (raw, bytes) = read_json_file(&file, "preset import")?;
                validate_preset(&raw, None)?;
                let _ = bytes;
                let mut data = raw;
                let id = new_preset_id(&dir);
                let wanted = data
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("Imported preset")
                    .to_string();
                let name = unique_import_name(&dir, &wanted);
                data["id"] = json!(id);
                data["name"] = json!(name);
                if data.get("slot").is_none() {
                    let choices = data.get("choices").cloned().unwrap_or(json!({}));
                    data["slot"] = json!(slot_key(&choices));
                }
                let path = dir.join(format!("{id}.json"));
                atomic_json(&path, &data)?;
                match output {
                    OutputFormat::Human => Ok(format!("Imported preset {id} as {name}")),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_import",
                        "path": path.to_string_lossy(),
                        "preset": data,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Effective { target } => {
                let (choices, cfg) = target_choices(platform, &target)?;
                let slot = slot_key(&choices);
                let index = load_index(&dir);
                let active_id = index
                    .get(&slot)
                    .and_then(|entry| entry.get("active"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let active = match &active_id {
                    Some(id) => match read_json_file(&dir.join(format!("{id}.json")), "preset") {
                        Ok((data, _)) if validate_preset(&data, None).is_ok() => Some(data),
                        _ => None,
                    },
                    None => None,
                };
                let effective = match &active {
                    Some(preset) => overlay_config(cfg.clone(), preset),
                    None => cfg,
                };
                match output {
                    OutputFormat::Human => pretty(&effective),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_effective",
                        "target": target,
                        "slot": slot,
                        "choices": choices,
                        "preset_id": active_id,
                        "applied": active.is_some(),
                        "config": effective,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Off { target } => {
                let (choices, _cfg) = target_choices(platform, &target)?;
                let slot = slot_key(&choices);
                let mut index = load_index(&dir);
                let previous = index
                    .get(&slot)
                    .and_then(|entry| entry.get("active"))
                    .cloned()
                    .unwrap_or(Value::Null);
                if let Some(entries) = index.as_object_mut() {
                    entries.remove(&slot);
                }
                atomic_json(&dir.join("active.json"), &index)?;
                match output {
                    OutputFormat::Human => Ok(format!(
                        "Tuning off for slot {slot}{}",
                        if previous.is_null() {
                            String::new()
                        } else {
                            format!(" (was {})", previous.as_str().unwrap_or(""))
                        }
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_off",
                        "target": target,
                        "slot": slot,
                        "previous": previous,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            PresetsCommand::Recheck { preset, target } => {
                let (path, mut data) = find_preset(&dir, &preset)?;
                validate_preset(&data, None)?;
                let (choices, _cfg) = target_choices(platform, &target)?;
                let target_slot = slot_key(&choices);
                let preset_choices = data.get("choices").cloned().unwrap_or(json!({}));
                let preset_slot_value = preset_slot(&data, &preset_choices);
                let static_valid = preset_slot_value == target_slot || preset_choices == choices;
                if !static_valid {
                    return Err(CmdError::data(format!(
                        "preset {} was made for different choices (slot {preset_slot_value}); target slot is {target_slot}",
                        data.get("id").and_then(Value::as_str).unwrap_or("")
                    )));
                }
                let result = json!({
                    "outcome": "structural_only",
                    "measured": false,
                    "valid": static_valid,
                    "reason": "performance measurement is not ported; only the preset schema and choice slot were checked",
                });
                let mut recheck = data
                    .get("recheck")
                    .cloned()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({}));
                recheck["last_result"] = result.clone();
                recheck["last_attempt_epoch"] = json!(SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0) as f64);
                data["recheck"] = recheck;
                atomic_json(&path, &data)?;
                match output {
                    OutputFormat::Human => Ok(format!(
                        "Preset {}: structural check passed; performance not measured (engine measurement is not ported)",
                        data.get("id").and_then(Value::as_str).unwrap_or("")
                    )),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "preset_recheck",
                        "preset": data,
                        "recheck": result,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: PresetsArgs) -> ExitCode {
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

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_on(platform: &Platform, args: PresetsArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn preset(id: &str, name: &str, model: &str) -> Value {
        json!({
            "schema": preset_schema(), "id": id, "name": name, "created_epoch": 100.0,
            "choices": {"model": model, "context": 32768},
            "slot": slot_key(&json!({"model": model, "context": 32768})),
            "identity": {},
            "settings": {"args": {"--kv": "q4_0"}, "env": {"DEMO_VAR": "1"}, "per_request": {"top_p": 0.9}},
            "recheck": {"last_ok": null},
        })
    }

    fn temp(label: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-a6-presets-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn write_config(root: &Path) -> PathBuf {
        fs::create_dir_all(root).unwrap();
        let path = root.join("run.json");
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "exe": "/opt/engine", "tokenizer": "/opt/tok", "model_name": "qwen3.8-flash-next-iq3_s",
                "backend": "cuda",
                "args": ["--max-context", "32768", "--kv", "int8"]
            }))
            .unwrap(),
        )
        .unwrap();
        path
    }

    #[test]
    fn list_filters_by_model_and_marks_active() {
        let root = temp("list");
        let id = "a".repeat(32);
        fs::write(
            root.join(format!("{id}.json")),
            serde_json::to_string(&preset(&id, "Fast", "Qwen3")).unwrap(),
        )
        .unwrap();
        let other = "b".repeat(32);
        fs::write(
            root.join(format!("{other}.json")),
            serde_json::to_string(&preset(&other, "Other", "Llama")).unwrap(),
        )
        .unwrap();
        fs::write(
            root.join("active.json"),
            format!(r#"{{"slot1":{{"active":"{id}"}}}}"#),
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::List {
                    model: Some("qwen".into()),
                },
                dir: Some(root.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["presets"].as_array().unwrap().len(), 1);
        assert_eq!(value["presets"][0]["id"], id);
        assert_eq!(value["presets"][0]["active"], true);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn show_finds_by_name_and_rejects_ambiguous_prefix() {
        let root = temp("show");
        let id1 = format!("{}1", "a".repeat(31));
        let id2 = format!("{}2", "a".repeat(31));
        fs::write(
            root.join(format!("{id1}.json")),
            serde_json::to_string(&preset(&id1, "Fast", "M")).unwrap(),
        )
        .unwrap();
        fs::write(
            root.join(format!("{id2}.json")),
            serde_json::to_string(&preset(&id2, "Fast two", "M")).unwrap(),
        )
        .unwrap();
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Show {
                    preset: "fast".into(),
                },
                dir: Some(root.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["preset"]["name"], "Fast");
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Show {
                    preset: "a".repeat(31),
                },
                dir: Some(root.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("matches 2"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn validate_rejects_wrong_schema() {
        let root = temp("validate");
        let file = root.join("bad.json");
        fs::write(&file, r#"{"schema":"nope"}"#).unwrap();
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Validate { file },
                dir: Some(root.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn apply_effective_off_undo_round_trip() {
        let root = temp("apply");
        let dir = root.join("presets");
        fs::create_dir_all(&dir).unwrap();
        let config = write_config(&root);
        let resolved = resolve_profile_or_config(&platform(), &config.to_string_lossy()).unwrap();
        let cfg = resolved.run.to_value();
        let choices = choices_from_config(&cfg, "chat");
        assert_eq!(choices["quant"], "IQ3_S");
        assert_eq!(choices["context"], 32768);
        let slot = slot_key(&choices);
        let id = "c".repeat(32);
        let mut data = preset(&id, "Fast", "qwen3.8-flash-next-iq3_s");
        data["choices"] = choices.clone();
        data["slot"] = json!(slot);
        fs::write(
            dir.join(format!("{id}.json")),
            serde_json::to_string(&data).unwrap(),
        )
        .unwrap();

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Apply { preset: id.clone() },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["slot"], slot);
        assert_eq!(value["previous"], Value::Null);
        assert_eq!(value["preset"]["slot"], slot);

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Status {
                    target: config.to_string_lossy().into_owned(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["active_id"], id);
        assert_eq!(value["valid"], true);

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Effective {
                    target: config.to_string_lossy().into_owned(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["applied"], true);
        let args = value["config"]["args"].as_array().unwrap();
        assert!(args.iter().any(|arg| arg == "--kv"));
        assert!(args.iter().any(|arg| arg == "q4_0"));
        assert!(!args.iter().any(|arg| arg == "int8"));
        assert_eq!(value["config"]["env"]["DEMO_VAR"], "1");
        assert_eq!(value["config"]["sampling"]["top_p"], 0.9);

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Off {
                    target: config.to_string_lossy().into_owned(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Status {
                    target: config.to_string_lossy().into_owned(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["active_id"], Value::Null);

        // Put the preset back, apply it and then apply a second to test undo.
        let second = "d".repeat(32);
        let mut data2 = preset(&second, "Second", "qwen3.8-flash-next-iq3_s");
        data2["choices"] = choices.clone();
        data2["slot"] = json!(slot);
        fs::write(
            dir.join(format!("{second}.json")),
            serde_json::to_string(&data2).unwrap(),
        )
        .unwrap();
        for preset in [&id, &second] {
            let (code, out, _) = run_on(
                &platform(),
                PresetsArgs {
                    command: PresetsCommand::Apply {
                        preset: preset.clone(),
                    },
                    dir: Some(dir.clone()),
                    output: OutputFormat::Json,
                },
            );
            assert_eq!(code, 0, "{out}");
        }
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Undo {
                    preset: None,
                    config: Some(config.to_string_lossy().into_owned()),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["active"], id);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rename_delete_export_import_recheck_are_file_backed() {
        let root = temp("files");
        let dir = root.join("presets");
        fs::create_dir_all(&dir).unwrap();
        let config = write_config(&root);
        let resolved = resolve_profile_or_config(&platform(), &config.to_string_lossy()).unwrap();
        let cfg = resolved.run.to_value();
        let choices = choices_from_config(&cfg, "chat");
        let slot = slot_key(&choices);
        let id = "e".repeat(32);
        let mut data = preset(&id, "Fast", "qwen3.8-flash-next-iq3_s");
        data["choices"] = choices.clone();
        data["slot"] = json!(slot);
        fs::write(
            dir.join(format!("{id}.json")),
            serde_json::to_string(&data).unwrap(),
        )
        .unwrap();

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Rename {
                    preset: id.clone(),
                    name: "Renamed".into(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["preset"]["name"], "Renamed");

        let export = root.join("export.json");
        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Export {
                    preset: id.clone(),
                    file: Some(export.clone()),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let exported: Value = serde_json::from_str(&fs::read_to_string(&export).unwrap()).unwrap();
        assert_eq!(exported["name"], "Renamed");
        // Export refuses to overwrite.
        let (code, _, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Export {
                    preset: id.clone(),
                    file: Some(export.clone()),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 2);

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Import { file: export },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let imported_id = value["preset"]["id"].as_str().unwrap().to_string();
        assert_eq!(imported_id.len(), 32);
        assert_ne!(imported_id, id);
        assert!(value["preset"]["name"]
            .as_str()
            .unwrap()
            .contains("imported"));

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Recheck {
                    preset: imported_id.clone(),
                    target: config.to_string_lossy().into_owned(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["recheck"]["measured"], false);
        assert_eq!(
            value["preset"]["recheck"]["last_result"]["outcome"],
            "structural_only"
        );
        let saved: Value = serde_json::from_str(
            &fs::read_to_string(dir.join(format!("{imported_id}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(saved["recheck"]["last_result"]["valid"], true);

        let (code, out, _) = run_on(
            &platform(),
            PresetsArgs {
                command: PresetsCommand::Delete {
                    preset: imported_id.clone(),
                },
                dir: Some(dir.clone()),
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        assert!(!dir.join(format!("{imported_id}.json")).exists());
        let _ = fs::remove_dir_all(root);
    }
}
