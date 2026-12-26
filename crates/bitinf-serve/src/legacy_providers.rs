//! Injectable providers for reference's legacy API routes.
//!
//! The HTTP layer ([`crate::server`]) owns request validation and response
//! envelopes; these traits and the small file-backed implementations keep the
//! hardware/image/session side effects injectable for tests and CLI hosts.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Typed provider failure rendered by the legacy error envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyProviderError {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl LegacyProviderError {
    pub fn new(status: u16, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found", message)
    }

    pub fn not_implemented(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(501, code, message)
    }

    pub fn unavailable(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(503, code, message)
    }

    pub fn internal(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(500, code, message)
    }
}

impl fmt::Display for LegacyProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for LegacyProviderError {}

// ---------------------------------------------------------------------------
// VRAM control
// ---------------------------------------------------------------------------

/// One CUDA card's mapped/free VRAM in MiB, matching reference's VRAM line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct VramDeviceStatus {
    pub mapped_mib: u64,
    pub free_mib: u64,
}

/// Typed engine/hardware VRAM figures returned by `GET`/`POST /v1/vram`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VramStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reserve_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_free_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_slots: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_cache_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_device: BTreeMap<String, VramDeviceStatus>,
}

/// Query/control provider for reference's `VRAM [reserve_mib [device]]` command.
///
/// `reserve(None, None)` restores the start-time reserve; `query` reads the
/// current figures for one card (`Some`) or every card (`None`).
impl VramStatus {
    /// Derive read-only VRAM figures from a monitor snapshot when no explicit
    /// VRAM provider is attached. Returns `None` when the snapshot has no GPU
    /// memory/expert-cache readings.
    pub fn from_monitor(monitor: &crate::monitor::MonitorSnapshot) -> Option<Self> {
        let gpu = &monitor.hardware.gpu;
        let has_readings = gpu.vram_total_gib.is_some()
            || gpu.vram_used_gib.is_some()
            || !gpu.cards.is_empty()
            || monitor.engine.expert_slots.is_some()
            || monitor.engine.expert_cache_mib.is_some();
        if !has_readings {
            return None;
        }
        let total_mib = gpu
            .vram_total_gib
            .filter(|value| value.is_finite())
            .map(|value| (value * 1024.0).round() as u64);
        let used_mib = gpu
            .vram_used_gib
            .filter(|value| value.is_finite())
            .map(|value| (value * 1024.0).round() as u64);
        let vram_free_mib = match (total_mib, used_mib) {
            (Some(total), Some(used)) => Some(total.saturating_sub(used)),
            (Some(total), None) => Some(total),
            _ => None,
        };
        let mut per_device = BTreeMap::new();
        for (position, card) in gpu.cards.iter().enumerate() {
            let index = card.index.unwrap_or(position as u64).to_string();
            let total = card
                .mem_total_gib
                .filter(|value| value.is_finite())
                .map(|value| (value * 1024.0).round() as u64);
            let used = card
                .mem_used_gib
                .filter(|value| value.is_finite())
                .map(|value| (value * 1024.0).round() as u64);
            per_device.insert(
                index,
                VramDeviceStatus {
                    mapped_mib: used.unwrap_or(0),
                    free_mib: match (total, used) {
                        (Some(total), Some(used)) => total.saturating_sub(used),
                        (Some(total), None) => total,
                        _ => 0,
                    },
                },
            );
        }
        Some(Self {
            reserve_mib: None,
            vram_free_mib,
            expert_slots: monitor
                .engine
                .expert_slots
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| value.round() as u64),
            expert_cache_mib: monitor
                .engine
                .expert_cache_mib
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| value.round() as u64),
            per_device,
        })
    }
}

pub trait VramProvider: Send + Sync {
    fn query(&self, device: Option<u64>) -> Result<VramStatus, LegacyProviderError>;
    fn reserve(
        &self,
        reserve_mib: Option<u64>,
        device: Option<u64>,
    ) -> Result<VramStatus, LegacyProviderError>;
}

// ---------------------------------------------------------------------------
// Slot save/restore
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotSaveTimings {
    pub save_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotRestoreTimings {
    pub restore_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotSaveResult {
    pub id_slot: u32,
    pub filename: String,
    pub n_saved: u64,
    pub n_written: u64,
    pub timings: SlotSaveTimings,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotRestoreResult {
    pub id_slot: u32,
    pub filename: String,
    pub n_restored: u64,
    pub n_read: u64,
    pub timings: SlotRestoreTimings,
    /// Parsed saved payload (not part of the HTTP response).
    #[serde(skip)]
    pub snapshot: Value,
}

/// Persistent slot-session provider. The HTTP layer hands `save` a JSON
/// snapshot describing the current model/slot state; `restore` returns the
/// saved snapshot back through [`SlotRestoreResult::snapshot`].
pub trait SlotProvider: Send + Sync {
    fn save(
        &self,
        slot: u32,
        filename: &str,
        snapshot: &Value,
    ) -> Result<SlotSaveResult, LegacyProviderError>;

    fn restore(&self, slot: u32, filename: &str) -> Result<SlotRestoreResult, LegacyProviderError>;
}

/// JSON-file slot store rooted at a directory. File names are restricted to
/// plain names (no separators, no dot segments, no symlinks followed).
#[derive(Debug, Clone)]
pub struct JsonFileSlotProvider {
    directory: PathBuf,
}

impl JsonFileSlotProvider {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Configured-by-environment default store: `BITINF_SLOT_DIR` or
    /// `reference_SLOT_SAVE_PATH`.
    pub fn from_env() -> Option<Self> {
        std::env::var_os("BITINF_SLOT_DIR")
            .or_else(|| std::env::var_os(crate::compat::ENV_SLOT_SAVE_PATH))
            .map(Self::new)
    }

    fn path_for(&self, filename: &str) -> Result<PathBuf, LegacyProviderError> {
        if !valid_slot_filename(filename) {
            return Err(LegacyProviderError::bad_request(
                "filename must be a plain file name",
            ));
        }
        Ok(self.directory.join(filename))
    }
}

/// True for a plain slot file name with no path separators or dot segments.
pub fn valid_slot_filename(filename: &str) -> bool {
    !filename.is_empty()
        && filename != "."
        && filename != ".."
        && !filename.contains('/')
        && !filename.contains('\\')
        && !filename.contains('\0')
        && Path::new(filename)
            .file_name()
            .is_some_and(|name| name == filename)
}

impl SlotProvider for JsonFileSlotProvider {
    fn save(
        &self,
        slot: u32,
        filename: &str,
        snapshot: &Value,
    ) -> Result<SlotSaveResult, LegacyProviderError> {
        let path = self.path_for(filename)?;
        fs::create_dir_all(&self.directory).map_err(|error| {
            LegacyProviderError::internal(
                "slot_directory_error",
                format!("cannot create slot directory: {error}"),
            )
        })?;
        let mut document = snapshot.clone();
        if !document.is_object() {
            document = serde_json::json!({"snapshot": document});
        }
        if let Some(object) = document.as_object_mut() {
            object.insert("id_slot".to_owned(), serde_json::json!(slot));
            object.insert("filename".to_owned(), serde_json::json!(filename));
        }
        let bytes = serde_json::to_vec_pretty(&document).map_err(|error| {
            LegacyProviderError::internal(
                "slot_serialize_error",
                format!("cannot serialize slot snapshot: {error}"),
            )
        })?;
        let started = Instant::now();
        fs::write(&path, &bytes).map_err(|error| {
            LegacyProviderError::internal(
                "slot_write_error",
                format!("cannot write slot file: {error}"),
            )
        })?;
        let n_saved = snapshot.get("tokens").and_then(Value::as_u64).unwrap_or(0);
        Ok(SlotSaveResult {
            id_slot: slot,
            filename: filename.to_owned(),
            n_saved,
            n_written: bytes.len() as u64,
            timings: SlotSaveTimings {
                save_ms: started.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }

    fn restore(&self, slot: u32, filename: &str) -> Result<SlotRestoreResult, LegacyProviderError> {
        let path = self.path_for(filename)?;
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                LegacyProviderError::not_found(format!("no saved session named {filename}"))
            } else {
                LegacyProviderError::internal(
                    "slot_read_error",
                    format!("cannot read slot file: {error}"),
                )
            }
        })?;
        if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
            return Err(LegacyProviderError::not_found(format!(
                "no saved session named {filename}"
            )));
        }
        let started = Instant::now();
        let bytes = fs::read(&path).map_err(|error| {
            LegacyProviderError::internal(
                "slot_read_error",
                format!("cannot read slot file: {error}"),
            )
        })?;
        let snapshot: Value = serde_json::from_slice(&bytes).map_err(|error| {
            LegacyProviderError::bad_request(format!("saved session is not valid JSON: {error}"))
        })?;
        let n_restored = snapshot.get("tokens").and_then(Value::as_u64).unwrap_or(0);
        Ok(SlotRestoreResult {
            id_slot: slot,
            filename: filename.to_owned(),
            n_restored,
            n_read: bytes.len() as u64,
            timings: SlotRestoreTimings {
                restore_ms: started.elapsed().as_secs_f64() * 1000.0,
            },
            snapshot,
        })
    }
}

// ---------------------------------------------------------------------------
// Images files
// ---------------------------------------------------------------------------

/// Bytes + content type returned by an image file provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageFile {
    pub bytes: Vec<u8>,
    pub content_type: String,
}

/// Read a stored image by its reference file name (`[0-9a-f]{32}.png`).
pub trait ImageFileProvider: Send + Sync {
    fn read_image_file(&self, name: &str) -> Result<ImageFile, LegacyProviderError>;
}

/// True for reference's unguessable image file name (`32 lowercase hex + .png`).
pub fn valid_image_file_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".png") else {
        return false;
    };
    stem.len() == 32
        && stem
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Directory-backed image file store (`--images-dir` equivalent).
#[derive(Debug, Clone)]
pub struct DirectoryImageFiles {
    directory: PathBuf,
}

impl DirectoryImageFiles {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Configured-by-environment default store: `BITINF_IMAGES_DIR` or
    /// `reference_IMAGES_DIR`.
    pub fn from_env() -> Option<Self> {
        std::env::var_os("BITINF_IMAGES_DIR")
            .or_else(|| std::env::var_os(crate::compat::ENV_IMAGES_DIR))
            .map(Self::new)
    }
}

impl ImageFileProvider for DirectoryImageFiles {
    fn read_image_file(&self, name: &str) -> Result<ImageFile, LegacyProviderError> {
        if !valid_image_file_name(name) {
            return Err(LegacyProviderError::not_found(
                "not found (the server keeps the newest images only)",
            ));
        }
        let path = self.directory.join(name);
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                LegacyProviderError::not_found(
                    "not found (the server keeps the newest images only)",
                )
            } else {
                LegacyProviderError::internal(
                    "image_file_read_failed",
                    format!("cannot read image file: {error}"),
                )
            }
        })?;
        if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
            return Err(LegacyProviderError::not_found(
                "not found (the server keeps the newest images only)",
            ));
        }
        let bytes = fs::read(&path).map_err(|error| {
            LegacyProviderError::internal(
                "image_file_read_failed",
                format!("cannot read image file: {error}"),
            )
        })?;
        Ok(ImageFile {
            bytes,
            content_type: "image/png".to_owned(),
        })
    }
}
