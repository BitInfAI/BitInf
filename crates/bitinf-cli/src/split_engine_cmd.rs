//! `bitinf split-engine`: inspect, plan and apply the all-cards split-engine
//! decision for a run config.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/split_cmd.py` and
//! `legacy_control/split_engine.py` (`expected`, `_apply`, `split_config`).
//! This port keeps the explicit static rule gates (mode, drafting choice,
//! user args/replicas, int8 KV, context bound, card count 2..4, tested
//! architecture/card count, engine package binary, draft layer folder and
//! `draft_vocab_en.bin`), taking card count/architecture facts from the
//! config plus explicit `--cards`/`--arch` (hardware probe, VRAM/RAM estimates
//! and GGUF tensor-type scanning are not ported). `plan` returns the decision;
//! `apply` writes the split-engine run config to `--out` only when the rule
//! says yes, keeping the original keys under `split_fallback`. `apply`
//! rewrites the config the way legacy `split_config` does for the MTP draft
//! path (spec/lookup/batch/conversation-cache args, FNX_ARENA/FNX_EXPERT_RAM_GIB
//! env, split_fallback, drafting=mtp, split_engine_note).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::Platform;
use bitinf_control::download::atomic_write_text;
use clap::{Args, Subcommand};
use serde_json::{json, Map, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};

const MAX_CARDS: usize = 4;
const TESTED_CONTEXT: u64 = 131072;
const DEFAULT_LANES: u64 = 4;
const CONVERSATION_CACHE_MIB: u64 = 4096;

#[derive(Debug, Args)]
#[command(about = "Show, validate, plan or apply the all-cards split-engine decision")]
#[command(
    after_help = "Offline static rule: hardware VRAM/RAM fit and GGUF tensor scanning are not ported; pass --cards/--arch for the card facts. apply writes the split config only when the decision is yes and never changes --config."
)]
pub struct SplitEngineArgs {
    #[command(subcommand)]
    command: SplitEngineCommand,
    /// Run config the app is about to start
    #[arg(long, value_name = "FILE", global = true)]
    config: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
    /// Number of cards (default: from the config's gpu list)
    #[arg(long, value_name = "N", global = true)]
    cards: Option<usize>,
    /// Card architecture fact, e.g. sm_86, sm_120 (NVIDIA) or gfx1201 (AMD)
    #[arg(long, value_name = "ARCH", global = true)]
    arch: Option<String>,
    /// System fact (default: this host's OS: linux/macos/windows)
    #[arg(long, value_name = "NAME", global = true)]
    system: Option<String>,
    /// Treat an untested architecture/card count as allowed (legacy's allow_untested)
    #[arg(long, global = true)]
    allow_untested: bool,
    /// Model data folder used to look for draft_vocab_en.bin
    #[arg(long, value_name = "DIR", global = true)]
    data_dir: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum SplitEngineCommand {
    /// Show split-engine, drafting, replicas, GPU and topology fields
    Show,
    /// Validate the split-engine fields in the run config JSON
    Validate,
    /// Evaluate the split-engine decision without writing anything
    Plan,
    /// Write the split-engine's run config to --out when the decision is yes
    Apply {
        /// Run config (overrides the global --config)
        #[arg(long, value_name = "FILE")]
        config: Option<PathBuf>,
        /// Where the split engine's run config goes when the answer is yes
        #[arg(long, value_name = "FILE")]
        out: Option<PathBuf>,
    },
}

fn split_value<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|item| !item.is_null())
}

fn validate_config(value: &Value) -> CmdResult<()> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::input("run config must contain a JSON object"));
    };
    if let Some(split) = split_value(value, "split_engine") {
        match split {
            Value::String(text) if matches!(text.as_str(), "auto" | "on" | "off") => {}
            Value::Bool(_) => {}
            _ => {
                return Err(CmdError::input(
                    "split_engine must be auto, on, off or a boolean",
                ))
            }
        }
    }
    if let Some(drafting) = split_value(value, "drafting") {
        if !drafting.is_string() {
            return Err(CmdError::input("drafting must be a string"));
        }
    }
    if let Some(replicas) = split_value(value, "replicas") {
        match replicas.as_i64() {
            Some(count) if (1..=64).contains(&count) => {}
            _ => return Err(CmdError::input("replicas must be an integer in 1..64")),
        }
    }
    if let Some(gpus) = split_value(value, "gpu") {
        match gpus {
            Value::Number(number) => {
                if number.as_i64().filter(|index| *index >= 0).is_none() {
                    return Err(CmdError::input(
                        "gpu must be a non-negative integer or a list of them",
                    ));
                }
            }
            Value::Array(items) => {
                for item in items {
                    if item.as_i64().filter(|index| *index >= 0).is_none() {
                        return Err(CmdError::input(
                            "gpu must be a non-negative integer or a list of them",
                        ));
                    }
                }
            }
            _ => {
                return Err(CmdError::input(
                    "gpu must be a non-negative integer or a list of them",
                ))
            }
        }
    }
    if let Some(args) = object.get("args") {
        match args {
            Value::Array(items) if items.iter().all(Value::is_string) => {}
            _ => return Err(CmdError::input("args must be an array of strings")),
        }
    }
    Ok(())
}

fn gpu_list(value: &Value) -> Vec<i64> {
    match value.get("gpu") {
        Some(Value::Number(number)) => number.as_i64().into_iter().collect(),
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_i64).collect(),
        _ => Vec::new(),
    }
}

fn flag_value<'a>(args: &'a Value, flag: &str) -> Option<&'a str> {
    let args = args.as_array()?;
    for (index, item) in args.iter().enumerate() {
        if item.as_str() == Some(flag) {
            if let Some(next) = args.get(index + 1).and_then(Value::as_str) {
                if !next.starts_with("--") {
                    return Some(next);
                }
            }
        }
    }
    None
}

struct SplitFacts {
    mode: String,
    use_split: bool,
    reasons: Vec<String>,
    quiet: bool,
    line: String,
    warn: bool,
    cards: usize,
    arch: Option<String>,
    split_exe: Option<PathBuf>,
    native: String,
    mtp: String,
    vocab: String,
    context: u64,
    lanes: u64,
    vision: bool,
}

fn dir_has_files(path: &Path) -> bool {
    path.is_dir()
        && fs::read_dir(path)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(false)
}

fn find_split_exe(base: &Path, cards: usize, is_amd: bool, arch: &str) -> Option<PathBuf> {
    let suffix = if cfg!(windows) || base.to_string_lossy().to_lowercase().ends_with(".exe") {
        ".exe"
    } else {
        ""
    };
    let parent = base.parent()?;
    let names: Vec<String> = if is_amd {
        vec![
            format!(
                "{}-split-{cards}-{arch}{suffix}",
                crate::a5_common::legacy_name()
            ),
            format!(
                "{}-split-{cards}-amd{suffix}",
                crate::a5_common::legacy_name()
            ),
        ]
    } else {
        let normalized = arch.replace('_', "");
        vec![
            format!(
                "{}-split-{cards}-{normalized}{suffix}",
                crate::a5_common::legacy_name()
            ),
            format!("{}-split-{cards}{suffix}", crate::a5_common::legacy_name()),
        ]
    };
    for name in names {
        let candidate = parent.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn decide(cfg: &Value, config_dir: &Path, args: &SplitEngineArgs) -> CmdResult<SplitFacts> {
    let mode = match cfg.get("split_engine") {
        Some(Value::String(text)) => text.to_lowercase(),
        Some(Value::Bool(true)) => "on".to_string(),
        Some(Value::Bool(false)) => "off".to_string(),
        _ => "auto".to_string(),
    };
    let config_args = cfg.get("args").cloned().unwrap_or_else(|| json!([]));
    let native = flag_value(&config_args, "--native")
        .unwrap_or("")
        .to_string();
    let mtp = flag_value(&config_args, "--mtp").unwrap_or("").to_string();
    let context = flag_value(&config_args, "--max-context")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(8192);
    let lanes = cfg
        .get("parallel")
        .and_then(Value::as_u64)
        .or_else(|| flag_value(&config_args, "--batch").and_then(|value| value.parse::<u64>().ok()))
        .unwrap_or(DEFAULT_LANES)
        .clamp(1, 64);
    let vision = cfg.get("vision").and_then(Value::as_bool) == Some(true)
        || config_args
            .as_array()
            .is_some_and(|items| items.iter().any(|item| item.as_str() == Some("--vision")));
    let backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_lowercase();
    let is_amd = backend == "hip";
    let cards = args.cards.unwrap_or_else(|| {
        let gpus = gpu_list(cfg);
        if gpus.is_empty() {
            0
        } else {
            gpus.len()
        }
    });
    let arch = args.arch.clone();
    let mut reasons = Vec::new();
    let mut use_split = true;
    let mut split_exe: Option<PathBuf> = None;
    let mut vocab = String::new();

    if mode == "off" {
        return Ok(SplitFacts {
            mode,
            use_split: false,
            reasons: vec!["the all-cards split engine is off".to_string()],
            quiet: true,
            line: String::new(),
            warn: false,
            cards,
            arch,
            split_exe: None,
            native,
            mtp,
            vocab,
            context,
            lanes,
            vision,
        });
    }
    let drafting = cfg
        .get("drafting")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .to_lowercase();
    if native.is_empty() {
        use_split = false;
        reasons.push("this model is not a single GGUF file set (no --native)".to_string());
    }
    if drafting == "off" {
        use_split = false;
        reasons.push(
            "drafting is off, and the all-cards split engine needs the draft layer".to_string(),
        );
    }
    if drafting == "dflash2" {
        use_split = false;
        reasons.push(
            "DFlash2 split-engine config is not ported here; choose auto/mtp drafting".to_string(),
        );
    }
    if cfg.get("user_args").is_some() || cfg.get("replicas").is_some() {
        use_split = false;
        reasons.push("this run config has engine arguments of its own or replicas, which the all-cards split engine does not take".to_string());
    }
    if let Some(kv) = flag_value(&config_args, "--kv") {
        if kv != "int8" {
            use_split = false;
            reasons.push(format!(
                "the conversation memory format is {kv}, the all-cards split engine keeps int8"
            ));
        }
    }
    if context > TESTED_CONTEXT {
        use_split = false;
        reasons.push(format!(
            "context {context} is above the tested {TESTED_CONTEXT}"
        ));
    }
    let system = args
        .system
        .clone()
        .unwrap_or_else(|| {
            if cfg!(target_os = "linux") {
                "linux".to_string()
            } else if cfg!(target_os = "windows") {
                "windows".to_string()
            } else if cfg!(target_os = "macos") {
                "macos".to_string()
            } else {
                std::env::consts::OS.to_string()
            }
        })
        .to_lowercase();
    if system != "linux" && !(system == "windows" && is_amd) {
        use_split = false;
        reasons.push(
            "the all-cards split engine runs on Linux (and Windows AMD HIP) only".to_string(),
        );
    }
    if cards < 2 {
        use_split = false;
        reasons.push("it needs two or more cards".to_string());
    } else if cards > MAX_CARDS {
        use_split = false;
        reasons.push(format!(
            "it handles at most {MAX_CARDS} cards, this PC offers {cards}"
        ));
    }
    let arch_name = arch.clone().unwrap_or_default();
    let tested = match (is_amd, arch_name.as_str()) {
        (false, "sm_86") | (false, "sm_120") => cards == 2,
        (true, "gfx1201") => (2..=4).contains(&cards),
        _ => false,
    };
    if arch_name.is_empty() {
        use_split = false;
        reasons.push(
            "card architecture is unknown offline; pass --arch sm_86|sm_120|gfx1201".to_string(),
        );
    } else if !tested && !args.allow_untested {
        use_split = false;
        reasons.push(format!(
            "it has not been run on {cards} card(s) of architecture {arch_name}"
        ));
    }
    if mode == "auto" && use_split {
        let auto_ok = if is_amd {
            arch_name == "gfx1201" && cards == 4
        } else {
            matches!(arch_name.as_str(), "sm_86" | "sm_120") && cards == 2
        };
        if !auto_ok {
            use_split = false;
            reasons.push(
                "the automatic rule does not start the split engine on this card setup".to_string(),
            );
        }
    }
    if use_split {
        let base_exe = cfg
            .get("exe")
            .and_then(Value::as_str)
            .map(|exe| {
                let path = Path::new(exe);
                if path.is_absolute() {
                    path.to_path_buf()
                } else if let Some(cwd) = cfg.get("cwd").and_then(Value::as_str) {
                    Path::new(cwd).join(path)
                } else {
                    config_dir.join(path)
                }
            })
            .unwrap_or_else(|| config_dir.join("engine"));
        split_exe = find_split_exe(&base_exe, cards, is_amd, &arch_name);
        if split_exe.is_none() {
            use_split = false;
            reasons.push(format!(
                "this engine package has no {}-split-{cards}{}",
                crate::a5_common::legacy_name(),
                if is_amd {
                    format!("-{arch_name}")
                } else {
                    format!("-sm{}", arch_name.trim_start_matches("sm_"))
                }
            ));
        }
    }
    if use_split {
        if mtp.is_empty() {
            use_split = false;
            reasons.push("the model has no draft layer files (--mtp)".to_string());
        } else {
            let mtp_path = Path::new(&mtp);
            let mtp_path = if mtp_path.is_absolute() {
                mtp_path.to_path_buf()
            } else {
                config_dir.join(mtp_path)
            };
            if !dir_has_files(&mtp_path) {
                use_split = false;
                reasons.push(
                    "The all-cards split engine needs the model's draft layer (the MTP), which is not downloaded; using the normal layer split."
                        .to_string(),
                );
            }
        }
    }
    if use_split {
        let exe_dir = split_exe
            .as_ref()
            .and_then(|exe| exe.parent())
            .map(Path::to_path_buf);
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = exe_dir {
            candidates.push(dir);
        }
        if let Some(dir) = &args.data_dir {
            candidates.push(dir.clone());
        }
        candidates.push(
            cfg.get("cwd")
                .and_then(Value::as_str)
                .map(|cwd| Path::new(cwd).join("data"))
                .unwrap_or_else(|| config_dir.join("data")),
        );
        candidates.push(config_dir.to_path_buf());
        for dir in candidates {
            let candidate = dir.join("draft_vocab_en.bin");
            if candidate.is_file() {
                vocab = candidate.to_string_lossy().into_owned();
                break;
            }
        }
        if vocab.is_empty() {
            use_split = false;
            reasons.push("draft_vocab_en.bin is missing".to_string());
        }
    }
    let quiet = mode == "auto" && !use_split;
    let line = if use_split {
        format!("Using the all-cards split engine on {cards} card(s)")
    } else if mode == "on" {
        reasons
            .first()
            .cloned()
            .unwrap_or_else(|| "the all-cards split engine cannot run here".to_string())
    } else {
        String::new()
    };
    let warn = mode == "on" && !use_split;
    Ok(SplitFacts {
        mode,
        use_split,
        reasons,
        quiet,
        line,
        warn,
        cards,
        arch,
        split_exe,
        native,
        mtp,
        vocab,
        context,
        lanes,
        vision,
    })
}

fn split_config(base: &Value, facts: &SplitFacts) -> Value {
    let base = base.as_object().cloned().unwrap_or_default();
    let mut cfg = Map::new();
    for (key, value) in &base {
        if matches!(
            key.as_str(),
            "exe" | "args" | "env" | "layer_split" | "replicas" | "user_args" | "drafting"
        ) {
            continue;
        }
        cfg.insert(key.clone(), value.clone());
    }
    let split_exe = facts
        .split_exe
        .as_ref()
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_default();
    cfg.insert("exe".to_string(), json!(split_exe));
    let mut new_args = vec![
        "--native".to_string(),
        facts.native.clone(),
        "--mtp".to_string(),
        facts.mtp.clone(),
        "--draft-vocab".to_string(),
        facts.vocab.clone(),
        "--max-context".to_string(),
        facts.context.to_string(),
        "--spec".to_string(),
        "6".to_string(),
        "--lookup".to_string(),
        "15".to_string(),
        "--conversation-cache-mib".to_string(),
        CONVERSATION_CACHE_MIB.to_string(),
        "--batch".to_string(),
        facts.lanes.to_string(),
    ];
    if facts.vision {
        new_args.push("--vision".to_string());
    }
    cfg.insert("args".to_string(), json!(new_args));
    let mut env = base
        .get("env")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    env.insert("FNX_ARENA".to_string(), json!("0"));
    env.insert("FNX_EXPERT_RAM_GIB".to_string(), json!("off"));
    cfg.insert("env".to_string(), Value::Object(env));
    let mut fallback = Map::new();
    for key in [
        "exe",
        "args",
        "env",
        "layer_split",
        "replicas",
        "user_args",
        "drafting",
        "cwd",
    ] {
        if let Some(value) = base.get(key) {
            fallback.insert(key.to_string(), value.clone());
        }
    }
    cfg.insert("split_fallback".to_string(), Value::Object(fallback));
    cfg.insert("drafting".to_string(), json!("mtp"));
    cfg.insert("split_engine_note".to_string(), json!(facts.line));
    Value::Object(cfg)
}

fn decision_json(facts: &SplitFacts, config: &Path) -> Value {
    json!({
        "schema_version": 1,
        "ok": true,
        "use_split": facts.use_split,
        "split": facts.use_split,
        "engine": if facts.use_split { "all-cards-split" } else { "native-layer-split" },
        "mode": facts.mode,
        "line": facts.line,
        "warn": facts.warn,
        "quiet": facts.quiet,
        "reasons": facts.reasons,
        "cards": facts.cards,
        "arch": facts.arch,
        "split_exe": facts.split_exe.as_ref().map(|p| p.to_string_lossy()),
        "config": config.to_string_lossy(),
        "note": "offline static rule; hardware VRAM/RAM fit and GGUF tensor scanning are not evaluated",
    })
}

fn execute(
    platform: &Platform,
    args: SplitEngineArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let _ = platform;
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        let apply_out = match &args.command {
            SplitEngineCommand::Apply { out, .. } => out.clone(),
            _ => None,
        };
        let config_path = match &args.command {
            SplitEngineCommand::Apply { config, .. } => config.clone().or(args.config.clone()),
            _ => args.config.clone(),
        }
        .ok_or_else(|| CmdError::input("--config FILE is required for split-engine"))?;
        let (value, _) = read_json_file(&config_path, "run config")?;
        validate_config(&value)?;
        match &args.command {
            SplitEngineCommand::Show => {
                let object = value.as_object().expect("validated object");
                let args_value = object.get("args").cloned().unwrap_or_else(|| json!([]));
                let gpus = gpu_list(&value);
                let topology = json!({
                    "gpu": gpus,
                    "replicas": value.get("replicas").cloned().unwrap_or(json!(1)),
                    "split_engine": value.get("split_engine").cloned().unwrap_or(Value::Null),
                    "drafting": value.get("drafting").cloned().unwrap_or(Value::Null),
                    "max_context": flag_value(&args_value, "--max-context"),
                    "kv": flag_value(&args_value, "--kv"),
                    "native": flag_value(&args_value, "--native"),
                    "mtp": flag_value(&args_value, "--mtp"),
                });
                let mut lines = vec![format!("config      {}", config_path.display())];
                lines.push(format!(
                    "model       {}",
                    value
                        .get("model_name")
                        .and_then(Value::as_str)
                        .unwrap_or("(none)")
                ));
                lines.push(format!(
                    "split       {}",
                    value
                        .get("split_engine")
                        .map(|item| item.to_string())
                        .unwrap_or_else(|| "auto (config does not name one)".to_string())
                ));
                lines.push(format!(
                    "drafting    {}",
                    value
                        .get("drafting")
                        .map(|item| item.to_string())
                        .unwrap_or_else(|| "(config does not name one)".to_string())
                ));
                lines.push(format!(
                    "replicas    {}",
                    value.get("replicas").and_then(Value::as_i64).unwrap_or(1)
                ));
                lines.push(format!(
                    "gpus        {}",
                    if gpus.is_empty() {
                        "(engine default)".to_string()
                    } else {
                        gpus.iter()
                            .map(i64::to_string)
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                ));
                for (label, flag) in [
                    ("max-context", "--max-context"),
                    ("kv", "--kv"),
                    ("native", "--native"),
                    ("mtp", "--mtp"),
                ] {
                    if let Some(found) = flag_value(&args_value, flag) {
                        lines.push(format!("{label:<11} {found}"));
                    }
                }
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "split_engine",
                    "config": config_path.to_string_lossy(),
                    "model_name": value.get("model_name").cloned().unwrap_or(Value::Null),
                    "backend": value.get("backend").cloned().unwrap_or(Value::Null),
                    "topology": topology,
                    "valid": true,
                });
                match output {
                    OutputFormat::Human => Ok(lines.join("\n")),
                    OutputFormat::Json => serde_json::to_string(&payload).map_err(|error| {
                        CmdError::new(2, format!("could not encode JSON: {error}"))
                    }),
                }
            }
            SplitEngineCommand::Validate => match output {
                OutputFormat::Human => Ok(format!(
                    "{}: valid split-engine config",
                    config_path.display()
                )),
                OutputFormat::Json => serde_json::to_string(&json!({
                    "schema_version": 1, "ok": true, "kind": "split_engine_validation",
                    "config": config_path.to_string_lossy(), "valid": true,
                }))
                .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
            },
            SplitEngineCommand::Plan | SplitEngineCommand::Apply { .. } => {
                let config_dir = config_path.parent().unwrap_or_else(|| Path::new("."));
                let facts = decide(&value, config_dir, &args)?;
                let is_apply = matches!(args.command, SplitEngineCommand::Apply { .. });
                if let (true, Some(out)) = (is_apply && facts.use_split, apply_out.as_ref()) {
                    let new_cfg = split_config(&value, &facts);
                    if let Some(parent) = out.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent).map_err(|error| {
                                CmdError::data(format!(
                                    "could not create {}: {error}",
                                    parent.display()
                                ))
                            })?;
                        }
                    }
                    let mut text = serde_json::to_string_pretty(&new_cfg).map_err(|error| {
                        CmdError::new(2, format!("could not encode split config: {error}"))
                    })?;
                    text.push('\n');
                    atomic_write_text(out, &text).map_err(|error| {
                        CmdError::data(format!("could not write {}: {error}", out.display()))
                    })?;
                    return match output {
                        OutputFormat::Human => {
                            Ok(format!("{}\nwrote {}", facts.line, out.display()))
                        }
                        OutputFormat::Json => serde_json::to_string(&json!({
                            "schema_version": 1,
                            "ok": true,
                            "kind": "split_engine_apply",
                            "decision": decision_json(&facts, &config_path),
                            "written": out.to_string_lossy(),
                        }))
                        .map_err(|error| {
                            CmdError::new(2, format!("could not encode JSON: {error}"))
                        }),
                    };
                }
                let human = if facts.line.is_empty() {
                    "Using the normal layer split.".to_string()
                } else {
                    facts.line.clone()
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": if is_apply { "split_engine_apply" } else { "split_engine_plan" },
                        "decision": decision_json(&facts, &config_path),
                        "written": Value::Null,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: SplitEngineArgs) -> ExitCode {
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

    fn run_on(args: SplitEngineArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(&Platform::current(), args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn write_config(label: &str, value: Value) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-split-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let path = root.join("run.json");
        fs::write(&path, serde_json::to_string(&value).unwrap()).unwrap();
        path
    }

    fn base_args(command: SplitEngineCommand, config: Option<PathBuf>) -> SplitEngineArgs {
        SplitEngineArgs {
            command,
            config,
            output: OutputFormat::Json,
            cards: None,
            arch: None,
            system: None,
            allow_untested: false,
            data_dir: None,
        }
    }

    #[test]
    fn show_reads_split_topology_fields() {
        let path = write_config(
            "show",
            json!({"model_name":"Demo","backend":"cuda","split_engine":"on","drafting":"dflash2","replicas":2,"gpu":[0,1],"args":["--max-context","65536","--kv","q4_0"]}),
        );
        let (code, out, _) = run_on(base_args(SplitEngineCommand::Show, Some(path.clone())));
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["topology"]["gpu"], json!([0, 1]));
        assert_eq!(value["topology"]["replicas"], 2);
        assert_eq!(value["topology"]["max_context"], "65536");
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn validate_rejects_bad_gpu_shape() {
        let path = write_config("bad", json!({"gpu":"all","args":[]}));
        let (code, out, _) = run_on(base_args(SplitEngineCommand::Validate, Some(path.clone())));
        assert_eq!(code, 2);
        assert_eq!(serde_json::from_str::<Value>(&out).unwrap()["ok"], false);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn plan_and_apply_split_decision_with_explicit_facts() {
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-split-apply-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("mtp")).unwrap();
        fs::write(root.join("mtp").join("layer.bin"), b"draft").unwrap();
        fs::write(root.join("model.gguf"), b"model").unwrap();
        fs::write(root.join("draft_vocab_en.bin"), b"vocab").unwrap();
        let split_name = if cfg!(windows) {
            format!("{}-split-2-sm86.exe", crate::a5_common::legacy_name())
        } else {
            format!("{}-split-2-sm86", crate::a5_common::legacy_name())
        };
        fs::write(root.join(&split_name), b"split").unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": root.join("engine").to_string_lossy(),
                "tokenizer": root.join("tok").to_string_lossy(),
                "model_name": "demo", "backend": "cuda", "split_engine": "auto", "drafting": "auto",
                "gpu": [0, 1],
                "args": ["--native", root.join("model.gguf").to_string_lossy(), "--mtp", root.join("mtp").to_string_lossy(), "--max-context", "32768"]
            })).unwrap(),
        ).unwrap();
        let mut plan_args = base_args(SplitEngineCommand::Plan, Some(config.clone()));
        plan_args.arch = Some("sm_86".into());
        plan_args.system = Some("linux".into());
        let (code, out, _) = run_on(plan_args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["decision"]["use_split"], true, "{out}");
        assert_eq!(
            value["decision"]["split_exe"],
            root.join(&split_name).to_string_lossy().as_ref()
        );
        assert_eq!(value["decision"]["quiet"], false);

        let out_path = root.join("split-run.json");
        let mut apply_args = base_args(
            SplitEngineCommand::Apply {
                config: Some(config.clone()),
                out: Some(out_path.clone()),
            },
            None,
        );
        apply_args.arch = Some("sm_86".into());
        apply_args.system = Some("linux".into());
        let (code, out, _) = run_on(apply_args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["written"], out_path.to_string_lossy().as_ref());
        let written: Value = serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(written["drafting"], "mtp");
        assert_eq!(written["env"]["FNX_ARENA"], "0");
        assert_eq!(written["env"]["FNX_EXPERT_RAM_GIB"], "off");
        assert_eq!(written["split_fallback"]["drafting"], "auto");
        let args = written["args"].as_array().unwrap();
        assert!(args.iter().any(|arg| arg == "--spec"));
        assert!(args.iter().any(|arg| arg == "--mtp"));
        assert_eq!(
            written["exe"],
            root.join(&split_name).to_string_lossy().as_ref()
        );

        // auto without tested card facts refuses quietly; on reports the reason.
        let mut refused = base_args(SplitEngineCommand::Plan, Some(config.clone()));
        refused.arch = Some("sm_70".into());
        refused.system = Some("linux".into());
        let (code, out, _) = run_on(refused);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["decision"]["use_split"], false);
        assert_eq!(value["decision"]["quiet"], true);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn apply_without_decision_does_not_write() {
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-split-nowrite-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let config = root.join("run.json");
        fs::write(
            &config,
            serde_json::to_string(
                &json!({"exe":"/x/engine","tokenizer":"/x/tok","args":[],"split_engine":"off"}),
            )
            .unwrap(),
        )
        .unwrap();
        let out_path = root.join("out.json");
        let mut args = base_args(
            SplitEngineCommand::Apply {
                config: Some(config),
                out: Some(out_path.clone()),
            },
            None,
        );
        args.arch = Some("sm_86".into());
        let (code, out, _) = run_on(args);
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["decision"]["use_split"], false);
        assert!(!out_path.exists());
        let _ = fs::remove_dir_all(root);
    }
}
