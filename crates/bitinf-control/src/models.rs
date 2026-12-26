//! Pure model-list rows, human formatting and JSON representation.
//!
//! Ported from Upstream's `upstream models list` view:
//! - `terminal/control/models.py`: `_summary` / `list_installed` status
//!   semantics (`present`, `missing_or_invalid`, `invalid`, `retired`) and the
//!   local-inventory JSON shape.
//! - `terminal/cli/cli.py`: the `models list` human output (heading,
//!   rows, count, status explanation and the no-models fallback), plus the
//!   `[Custom]` row suffix.
//!
//! This module is deliberately offline and deterministic: it reads no files,
//! runs no engine and only formats rows supplied by the caller.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// The heading printed above model rows by `upstream models list`.
pub const MODEL_LIST_HEADER: &str = "ID  STATUS  MODEL";

/// The explanation printed after the count. `present` only says the files are
/// on disk; engine loadability is not verified by the listing.
pub const STATUS_NOTE: &str = "STATUS 'present' means the model's files are on disk; it does not verify that the engine can load them.";

/// JSON scope used by Upstream's local model inventory.
pub const SCOPE_LOCAL_RUN_CONFIGS: &str = "local_run_configs";

/// Upstream's maximum number of run configs inspected in one directory.
pub const DISCOVERY_LIMIT: usize = 128;

/// Badge text for a person's own build in the human list.
pub const CUSTOM_BADGE: &str = "Custom";

/// Inventory schema version emitted by the CLI's JSON output.
pub const SCHEMA_VERSION: u32 = 1;

/// Component status values produced by `models._summary`, `list_installed`
/// and `_inspect_one`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ComponentStatus {
    /// Required model files are on disk. This does not verify that the engine
    /// can load them.
    Present,
    /// A component is missing or invalid (`report["ok"]` is false).
    MissingOrInvalid,
    /// The run config or install directory could not be read/parsed.
    Invalid,
    /// The config is a retired model; listed so its files remain visible.
    Retired,
}

impl ComponentStatus {
    /// The status chosen from a component inspection report.
    pub const fn from_components_ok(ok: bool) -> Self {
        if ok {
            Self::Present
        } else {
            Self::MissingOrInvalid
        }
    }

    /// The exact snake-case string Upstream puts in `component_status`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::MissingOrInvalid => "missing_or_invalid",
            Self::Invalid => "invalid",
            Self::Retired => "retired",
        }
    }
}

impl fmt::Display for ComponentStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ComponentStatus {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "present" => Ok(Self::Present),
            "missing_or_invalid" => Ok(Self::MissingOrInvalid),
            "invalid" => Ok(Self::Invalid),
            "retired" => Ok(Self::Retired),
            other => Err(format!("unknown component status: {other}")),
        }
    }
}

/// One row of the local model inventory.
///
/// `name` is the display name for a readable model row; `error` is used for
/// rows that could not be inspected. When both are present the human output
/// shows `name`, matching the CLI's name-first fallback to `error`.
/// The extra custom fields only affect the `[Custom]` suffix and are not
/// needed for official installs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelRow {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub component_status: ComponentStatus,
    #[serde(default, skip_serializing_if = "is_false")]
    pub custom: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl ModelRow {
    /// A row with only the required status; name/error can be added through
    /// the builder-style methods.
    pub fn new(id: impl Into<String>, component_status: ComponentStatus) -> Self {
        Self {
            id: id.into(),
            name: None,
            error: None,
            component_status,
            custom: false,
            custom_bytes: None,
            base_family: None,
            base_model: None,
        }
    }

    /// A readable row; its status is `present` when `components_ok`, else
    /// `missing_or_invalid`.
    pub fn from_components(
        id: impl Into<String>,
        name: impl Into<String>,
        components_ok: bool,
    ) -> Self {
        Self::new(id, ComponentStatus::from_components_ok(components_ok)).with_name(name)
    }

    /// A row whose files were inspected successfully (`present`).
    pub fn present(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self::from_components(id, name, true)
    }

    /// A row with a missing or invalid required component.
    pub fn missing_or_invalid(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self::from_components(id, name, false)
    }

    /// A row for an unreadable/invalid run config or install directory.
    pub fn invalid(id: impl Into<String>, error: impl Into<String>) -> Self {
        Self::new(id, ComponentStatus::Invalid).with_error(error)
    }

    /// A retired model row, listed without inspecting/loading it.
    pub fn retired(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self::new(id, ComponentStatus::Retired).with_name(name)
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Mark the row as a custom build and attach the metadata used by the
    /// human `[Custom]` suffix (`custom_bytes` in bytes, base family/model).
    pub fn as_custom(
        mut self,
        custom_bytes: Option<u64>,
        base_family: Option<&str>,
        base_model: Option<&str>,
    ) -> Self {
        self.custom = true;
        self.custom_bytes = custom_bytes;
        self.base_family = base_family.map(str::to_owned);
        self.base_model = base_model.map(str::to_owned);
        self
    }

    /// The label shown after `ID  STATUS`: name when present, otherwise the
    /// error, otherwise an empty string.
    pub fn display_label(&self) -> &str {
        self.name.as_deref().or(self.error.as_deref()).unwrap_or("")
    }

    /// The suffix appended to the label for custom builds, exactly as
    /// `cli.cli._custom_tail` builds it.
    pub fn custom_tail(&self) -> String {
        if !self.custom {
            return String::new();
        }
        let size = size_words(self.custom_bytes);
        let mut base = String::new();
        for part in [self.base_family.as_deref(), self.base_model.as_deref()]
            .into_iter()
            .flatten()
            .filter(|part| !part.is_empty())
        {
            if !base.is_empty() {
                base.push(' ');
            }
            base.push_str(part);
        }
        let mut tail = format!("  [{CUSTOM_BADGE}]");
        if !size.is_empty() {
            tail.push(' ');
            tail.push_str(&size);
        }
        if !base.is_empty() {
            tail.push_str(", a build of ");
            tail.push_str(&base);
        }
        tail
    }

    /// One human row: `ID  STATUS  MODEL`, plus any custom suffix.
    pub fn human_line(&self) -> String {
        format!(
            "{}  {}  {}{}",
            self.id,
            self.component_status,
            self.display_label(),
            self.custom_tail()
        )
    }
}

/// Port of `cli.launch.custom.size_words`: bytes rendered as GB with
/// one decimal below 10 GB, no decimals from 10 GB onward, and nothing for
/// zero or a missing size.
pub fn size_words(num_bytes: Option<u64>) -> String {
    let Some(bytes) = num_bytes else {
        return String::new();
    };
    let gb = bytes as f64 / 1e9;
    if gb >= 10.0 {
        format!("{gb:.0} GB")
    } else if gb > 0.0 {
        format!("{gb:.1} GB")
    } else {
        String::new()
    }
}

/// JSON payload for `upstream models list --output json`, including the CLI's
/// `schema_version` and `ok` wrapper around the local inventory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInventory {
    pub schema_version: u32,
    pub ok: bool,
    pub scope: String,
    pub install_dir: String,
    pub install_dir_source: String,
    pub install_dirs: Vec<String>,
    pub models: Vec<ModelRow>,
    pub model_count: usize,
    pub discovery_limit: usize,
}

impl ModelInventory {
    /// Build a local-run-configs inventory. `model_count` is derived from the
    /// rows because Upstream computes it as `len(models)`.
    pub fn local(
        install_dir: impl Into<String>,
        install_dir_source: impl Into<String>,
        install_dirs: Vec<String>,
        models: Vec<ModelRow>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            ok: true,
            scope: SCOPE_LOCAL_RUN_CONFIGS.to_owned(),
            install_dir: install_dir.into(),
            install_dir_source: install_dir_source.into(),
            install_dirs,
            model_count: models.len(),
            models,
            discovery_limit: DISCOVERY_LIMIT,
        }
    }

    /// Human lines exactly as the `models list` branch assembles them.
    pub fn human_lines(&self) -> Vec<String> {
        if self.models.is_empty() {
            let looked_in = if self.install_dirs.is_empty() {
                self.install_dir.clone()
            } else {
                self.install_dirs.join(", ")
            };
            return vec![no_models_line(&looked_in)];
        }

        let count = self.models.len();
        let mut lines = Vec::with_capacity(count + 4);
        lines.push(MODEL_LIST_HEADER.to_owned());
        lines.extend(self.models.iter().map(ModelRow::human_line));
        lines.push(String::new());
        lines.push(format!(
            "{count} model{} found.",
            if count == 1 { "" } else { "s" }
        ));
        lines.push(STATUS_NOTE.to_owned());
        lines
    }

    /// Human output as one string (no trailing newline; the CLI's `print`
    /// adds it).
    pub fn human_text(&self) -> String {
        self.human_lines().join("\n")
    }

    /// Compact JSON like the CLI's machine output.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }

    /// Pretty JSON for human inspection/tests.
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

fn no_models_line(where_: &str) -> String {
    format!(
        concat!("No installed models found. Looked in: {where_}. If your models are somewhere else, add --install-dir FOLDER (the folder with the str", "ata-*.json files), or run `str", "ata launch` to set one up.")
    , where_ = where_)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_comes_from_component_inspection_only() {
        assert_eq!(
            ComponentStatus::from_components_ok(true),
            ComponentStatus::Present
        );
        assert_eq!(
            ComponentStatus::from_components_ok(false),
            ComponentStatus::MissingOrInvalid
        );
        assert_eq!(ComponentStatus::Present.as_str(), "present");
        assert_eq!(
            ComponentStatus::MissingOrInvalid.as_str(),
            "missing_or_invalid"
        );
        assert_eq!(ComponentStatus::Invalid.as_str(), "invalid");
        assert_eq!(ComponentStatus::Retired.as_str(), "retired");
        assert_eq!(
            "present".parse::<ComponentStatus>(),
            Ok(ComponentStatus::Present)
        );
        assert!("other".parse::<ComponentStatus>().is_err());
    }

    #[test]
    fn human_output_has_heading_rows_count_and_status_explanation() {
        let inventory = ModelInventory::local(
            "/models",
            "explicit",
            vec!["/models".to_owned()],
            vec![
                ModelRow::present("demo", "Demo model"),
                ModelRow::missing_or_invalid("broken-parts", "Broken parts"),
                ModelRow::invalid("broken", "run config is unreadable or invalid JSON"),
            ],
        );
        let lines = inventory.human_lines();
        assert_eq!(
            lines,
            vec![
                "ID  STATUS  MODEL",
                "demo  present  Demo model",
                "broken-parts  missing_or_invalid  Broken parts",
                "broken  invalid  run config is unreadable or invalid JSON",
                "",
                "3 models found.",
                "STATUS 'present' means the model's files are on disk; it does not verify that the engine can load them.",
            ]
        );
        assert_eq!(lines[0], MODEL_LIST_HEADER);
        assert_eq!(lines.last().unwrap(), STATUS_NOTE);
        assert!(inventory
            .human_text()
            .contains("does not verify that the engine can load them"));
    }

    #[test]
    fn singular_count_and_name_precedence_match_cli() {
        let row = ModelRow::new("only", ComponentStatus::Present)
            .with_name("Chosen name")
            .with_error("older error");
        assert_eq!(row.display_label(), "Chosen name");
        assert_eq!(row.human_line(), "only  present  Chosen name");

        let inventory =
            ModelInventory::local("/models", "here", vec!["/models".to_owned()], vec![row]);
        let lines = inventory.human_lines();
        assert_eq!(lines[3], "1 model found.");
        assert_eq!(lines[4], STATUS_NOTE);
    }

    #[test]
    fn custom_tail_matches_bitinf_rules() {
        let custom = ModelRow::present("mine", "Merged Inkling").as_custom(
            Some(12_000_000_000),
            Some("inkling-2-mini"),
            Some("SQ-20"),
        );
        assert_eq!(
            custom.human_line(),
            "mine  present  Merged Inkling  [Custom] 12 GB, a build of inkling-2-mini SQ-20"
        );
        assert_eq!(
            custom.custom_tail(),
            "  [Custom] 12 GB, a build of inkling-2-mini SQ-20"
        );

        let small =
            ModelRow::present("small", "Small").as_custom(Some(1_500_000_000), Some("qwen"), None);
        assert_eq!(small.custom_tail(), "  [Custom] 1.5 GB, a build of qwen");

        let no_size = ModelRow::present("bare", "Bare").as_custom(None, None, None);
        assert_eq!(no_size.custom_tail(), "  [Custom]");

        let official = ModelRow::present("official", "Official");
        assert!(!official.custom);
        assert_eq!(official.custom_tail(), "");
    }

    #[test]
    fn custom_size_words_rounds_like_python() {
        assert_eq!(size_words(None), "");
        assert_eq!(size_words(Some(0)), "");
        assert_eq!(size_words(Some(1_500_000_000)), "1.5 GB");
        assert_eq!(size_words(Some(9_900_000_000)), "9.9 GB");
        assert_eq!(size_words(Some(10_000_000_000)), "10 GB");
        assert_eq!(size_words(Some(12_500_000_000)), "12 GB");
        assert_eq!(size_words(Some(12_600_000_000)), "13 GB");
    }

    #[test]
    fn empty_inventory_names_every_place_it_looked() {
        let inventory = ModelInventory::local(
            "/main",
            "remembered",
            vec!["/main".to_owned(), "/older".to_owned()],
            Vec::new(),
        );
        let lines = inventory.human_lines();
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0],
            concat!("No installed models found. Looked in: /main, /older. If your models are somewhere else, add --install-dir FOLDER (the folder with the str", "ata-*.json files), or run `str", "ata launch` to set one up.")
        );

        let fallback = ModelInventory::local("/only", "explicit", Vec::new(), Vec::new());
        assert!(fallback.human_text().contains("Looked in: /only."));
    }

    #[test]
    fn json_representation_matches_cli_shape_and_field_semantics() {
        let custom = ModelRow::present("mine", "Merged Inkling").as_custom(
            Some(12_000_000_000),
            Some("inkling-2-mini"),
            Some("SQ-20"),
        );
        let invalid = ModelRow::invalid("broken", "run config is unreadable or invalid JSON");
        let retired = ModelRow::retired("old", "Old model");
        let inventory = ModelInventory::local(
            "/models",
            "explicit",
            vec!["/models".to_owned()],
            vec![custom, invalid, retired],
        );
        let value: serde_json::Value = serde_json::from_str(&inventory.to_json().unwrap()).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["ok"], true);
        assert_eq!(value["scope"], "local_run_configs");
        assert_eq!(value["install_dir"], "/models");
        assert_eq!(value["install_dir_source"], "explicit");
        assert_eq!(value["install_dirs"], serde_json::json!(["/models"]));
        assert_eq!(value["model_count"], 3);
        assert_eq!(value["discovery_limit"], 128);

        let rows = value["models"].as_array().unwrap();
        assert_eq!(rows[0]["id"], "mine");
        assert_eq!(rows[0]["component_status"], "present");
        assert_eq!(rows[0]["name"], "Merged Inkling");
        assert_eq!(rows[0]["custom"], true);
        assert_eq!(rows[0]["custom_bytes"], 12_000_000_000u64);
        assert_eq!(rows[0]["base_family"], "inkling-2-mini");
        assert_eq!(rows[0]["base_model"], "SQ-20");
        assert!(rows[0].get("error").is_none());

        assert_eq!(rows[1]["component_status"], "invalid");
        assert_eq!(rows[1]["error"], "run config is unreadable or invalid JSON");
        assert!(rows[1].get("name").is_none());
        assert!(rows[1].get("custom").is_none());

        assert_eq!(rows[2]["component_status"], "retired");
        assert_eq!(rows[2]["name"], "Old model");
    }

    #[test]
    fn official_row_json_omits_custom_marker() {
        let row = ModelRow::present("demo", "Demo model");
        let value = serde_json::to_value(&row).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "id": "demo",
                "name": "Demo model",
                "component_status": "present"
            })
        );

        let round_trip: ModelRow = serde_json::from_value(value).unwrap();
        assert_eq!(round_trip, row);
    }

    #[test]
    fn inventory_json_round_trips() {
        let inventory = ModelInventory::local(
            "/models",
            "app",
            vec!["/models".to_owned()],
            vec![ModelRow::missing_or_invalid("partial", "Partial")],
        );
        let decoded: ModelInventory =
            serde_json::from_str(&inventory.to_json_pretty().unwrap()).unwrap();
        assert_eq!(decoded, inventory);
        assert_eq!(decoded.model_count, decoded.models.len());
    }
}
