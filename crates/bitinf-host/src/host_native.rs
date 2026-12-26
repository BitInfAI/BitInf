//! Offline persistence for the native-host preferences (`native-host.json`).
//!
//! Ported from baseline `4f07a6b18` `app/host/server/native-control.mjs`
//! (`configure`, `modelPort`/`saveModelPort`, `ramReserve`/`saveRamReserve`,
//! `promptCacheSpread`, `autoLoad`, `setDownloadDirectory`, `pickedModelsFolder`)
//! and `ports.mjs` (`validModelPort`). No engine process or network call is
//! started here; the native engine itself stays outside this offline host.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::host_store::{atomic_write_json, StoreError};

/// File name of the native-host settings.
pub const NATIVE_HOST_FILE: &str = "native-host.json";

fn validation(message: impl Into<String>) -> StoreError {
    StoreError::Validation(message.into())
}

/// Persisted preferences (`native-host.json`). Unknown keys are preserved.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct NativePreferences {
    pub repo: Option<String>,
    pub install_dir: Option<String>,
    pub ram_reserve_gib: Option<u64>,
    pub model_port: Option<u16>,
    pub prompt_cache_spread: Option<bool>,
    pub auto_load_last_model: Option<bool>,
    pub download_directory: Option<String>,
    pub last_loaded: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RamReserveState {
    pub gib: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelPortState {
    pub port: Option<u16>,
    pub default_port: u16,
    pub active_ports: Vec<u16>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PromptCacheSpreadState {
    pub enabled: bool,
    pub customized: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AutoLoadState {
    pub enabled: bool,
    pub last_loaded: Option<String>,
}

/// In-memory handle for `native-host.json`.
#[derive(Debug, Clone)]
pub struct NativeHostStore {
    path: PathBuf,
    preferences: NativePreferences,
}

impl NativeHostStore {
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, StoreError> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory).map_err(|error| StoreError::Io {
            path: directory.to_path_buf(),
            source: error,
        })?;
        let path = directory.join(NATIVE_HOST_FILE);
        let preferences = match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<NativePreferences>(&text).unwrap_or_default(),
            Err(_) => NativePreferences::default(),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if path.exists() {
                let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
            }
        }
        Ok(Self { path, preferences })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn preferences(&self) -> &NativePreferences {
        &self.preferences
    }

    fn persist(&mut self, next: NativePreferences) -> Result<(), StoreError> {
        let value = serde_json::to_value(&next)?;
        atomic_write_json(&self.path, &value)?;
        self.preferences = next;
        Ok(())
    }

    /// Port of `configure({repository})` storage side: the folder must be an
    /// existing directory; the canonical path is saved.
    pub fn configure_repository(&mut self, repository: &str) -> Result<String, StoreError> {
        let trimmed = repository.trim();
        if trimmed.is_empty() {
            return Err(validation(format!(
                "Choose the folder that holds your {} model configurations.",
                crate::compat::NAME
            )));
        }
        let next = fs::canonicalize(trimmed).map_err(|_| {
            validation(format!(
                "Choose the folder that holds your {} model configurations.",
                crate::compat::NAME
            ))
        })?;
        if !next.is_dir() {
            return Err(validation(format!(
                "Choose the folder that holds your {} model configurations.",
                crate::compat::NAME
            )));
        }
        let mut preferences = self.preferences.clone();
        preferences.repo = Some(next.to_string_lossy().into_owned());
        self.persist(preferences)?;
        Ok(next.to_string_lossy().into_owned())
    }

    pub fn ram_reserve(&self) -> RamReserveState {
        RamReserveState {
            gib: self.preferences.ram_reserve_gib.filter(|value| *value > 0),
        }
    }

    /// `saveRamReserve`: a whole number of GiB above zero, or `null`.
    pub fn save_ram_reserve(&mut self, value: &Value) -> Result<RamReserveState, StoreError> {
        let invalid = || validation("Enter a whole number of GiB above zero, or choose Automatic.");
        let gib = match value {
            Value::Null => None,
            Value::Number(number) => {
                let value = number.as_u64().ok_or_else(invalid)?;
                if value == 0 {
                    return Err(invalid());
                }
                Some(value)
            }
            _ => return Err(invalid()),
        };
        let mut preferences = self.preferences.clone();
        preferences.ram_reserve_gib = gib;
        self.persist(preferences)?;
        Ok(self.ram_reserve())
    }

    pub fn model_port(&self) -> ModelPortState {
        ModelPortState {
            port: self.preferences.model_port.filter(|port| *port >= 1024),
            default_port: 18_500,
            active_ports: Vec::new(),
        }
    }

    /// `saveModelPort`: 1024..=65535, or `null` for automatic.
    pub fn save_model_port(&mut self, value: &Value) -> Result<ModelPortState, StoreError> {
        let invalid =
            || validation("Choose a port between 1024 and 65535, or leave it empty for automatic.");
        let port = match value {
            Value::Null => None,
            Value::Number(number) => {
                let value = number.as_u64().ok_or_else(invalid)?;
                if !(1024..=65535).contains(&value) {
                    return Err(invalid());
                }
                Some(value as u16)
            }
            _ => return Err(invalid()),
        };
        let mut preferences = self.preferences.clone();
        preferences.model_port = port;
        self.persist(preferences)?;
        Ok(self.model_port())
    }

    pub fn prompt_cache_spread(&self) -> PromptCacheSpreadState {
        PromptCacheSpreadState {
            enabled: self.preferences.prompt_cache_spread.unwrap_or(false),
            customized: self.preferences.prompt_cache_spread.is_some(),
        }
    }

    /// `savePromptCacheSpread`: `true`, `false` or `null` (default).
    pub fn save_prompt_cache_spread(
        &mut self,
        value: &Value,
    ) -> Result<PromptCacheSpreadState, StoreError> {
        let next = match value {
            Value::Null => None,
            Value::Bool(flag) => Some(*flag),
            _ => return Err(validation("Choose on, off, or default.")),
        };
        let mut preferences = self.preferences.clone();
        preferences.prompt_cache_spread = next;
        self.persist(preferences)?;
        Ok(self.prompt_cache_spread())
    }

    pub fn auto_load(&self) -> AutoLoadState {
        AutoLoadState {
            enabled: self.preferences.auto_load_last_model.unwrap_or(false),
            last_loaded: self.preferences.last_loaded.clone(),
        }
    }

    /// `saveAutoLoad`: strictly a boolean.
    pub fn save_auto_load(&mut self, value: &Value) -> Result<AutoLoadState, StoreError> {
        let enabled = value
            .as_bool()
            .ok_or_else(|| validation("Choose on or off."))?;
        let mut preferences = self.preferences.clone();
        preferences.auto_load_last_model = Some(enabled);
        self.persist(preferences)?;
        Ok(self.auto_load())
    }

    /// `setDownloadDirectory`: an existing, writable-looking directory; the
    /// canonical path is saved. A whole-drive pick is mapped to a legacy-named folder
    /// by the caller (`picked_models_folder`).
    pub fn set_download_directory(&mut self, input: &str) -> Result<String, StoreError> {
        if input.trim().is_empty()
            || input.contains('\0')
            || input.contains('\n')
            || input.contains('\r')
        {
            return Err(validation("Choose a model folder."));
        }
        let path = fs::canonicalize(input.trim()).map_err(|_| {
            validation(
                "That folder does not exist. Check the path, or that the drive is connected.",
            )
        })?;
        if !path.is_dir() {
            return Err(validation("Choose a folder, not a file."));
        }
        let mut preferences = self.preferences.clone();
        preferences.download_directory = Some(path.to_string_lossy().into_owned());
        self.persist(preferences)?;
        Ok(path.to_string_lossy().into_owned())
    }
}

/// `pickedModelsFolder`: resolve a picked path; a drive/filesystem root maps to
/// the legacy-named folder with a note, and `shown` is the Models folder inside it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PickedModelsFolder {
    pub picked: String,
    pub folder: String,
    pub whole_drive: bool,
    pub shown: String,
}

pub fn picked_models_folder(input: &str) -> Result<PickedModelsFolder, StoreError> {
    if input.trim().is_empty()
        || input.contains('\r')
        || input.contains('\n')
        || input.contains('\0')
    {
        return Err(validation("Choose a models folder."));
    }
    let picked = PathBuf::from(input.trim());
    let picked = if picked.is_absolute() {
        picked
    } else {
        std::env::current_dir()
            .map_err(|_| validation("Choose a models folder."))?
            .join(picked)
    };
    let picked = fs::canonicalize(&picked).unwrap_or(picked);
    let whole_drive = picked.parent().is_none();
    let folder = if whole_drive {
        picked.join(crate::compat::NAME)
    } else {
        picked.clone()
    };
    let shown = if whole_drive {
        folder.join("Models")
    } else {
        folder.clone()
    };
    Ok(PickedModelsFolder {
        picked: picked.to_string_lossy().into_owned(),
        folder: folder.to_string_lossy().into_owned(),
        whole_drive,
        shown: shown.to_string_lossy().into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picked_folder_maps_only_a_root_to_bitinf_models() {
        let ordinary = picked_models_folder("/tmp").unwrap();
        assert!(!ordinary.whole_drive);
        assert_eq!(ordinary.folder, ordinary.picked);
        assert_eq!(ordinary.shown, ordinary.folder);
        assert!(picked_models_folder("").is_err());
    }
}
