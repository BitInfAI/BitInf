//! Shared types for the BitInf Rust port.
use serde::{Deserialize, Serialize};

#[derive(Debug, thiserror::Error)]
pub enum BitInfError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("config error: {0}")]
    Config(String),
    #[error("model error: {0}")]
    Model(String),
    #[error("engine error: {0}")]
    Engine(String),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, BitInfError>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub component_status: String,
    #[serde(default)]
    pub source_config: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct ModelList {
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub install_dir: Option<String>,
    #[serde(default)]
    pub install_dirs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VersionInfo {
    pub name: String,
    pub version: String,
}
