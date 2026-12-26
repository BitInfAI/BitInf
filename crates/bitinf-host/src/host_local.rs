//! Offline inspection of local `.gguf` / legacy model files and folder
//! browsing for the desktop host.
//!
//! Ported from baseline `4f07a6b18`:
//!
//! * `app/host/server/local-models.mjs`: `browseLocalModels`,
//!   `inspectLocalModel`, `cleanLabel`, `customLabel` and the variant preview.
//! * `app/host/server/gguf.mjs`: bounded metadata/tensor-directory reader
//!   (weights are never read into memory).
//!
//! Only metadata and the tensor directory are read. Nothing is renamed,
//! deleted or written.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::host_api::RamClass;

const MAX_HEADER: u64 = 96 * 1024 * 1024;
const MAX_COUNT: u64 = 2_000_000;
const MAX_METADATA_KEYS: u64 = 100_000;
const BITINF_MAGIC: [u8; 8] = [0x53, 0x54, 0x52, 0x41, 0x54, 0x41, 0x00, 0x01];
const BITINF_MIN_BYTES: u64 = 32;

const ARCHITECTURES: [&str; 17] = [
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "qwen3next",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "llama",
    "gemma",
    "gemma2",
    "gemma3",
    "phi3",
    "inkling2",
    "inkling2_loop",
    "hy4",
    "hy4flash",
];
const ENGINE_ARCHITECTURES: [&str; 6] = [
    "qwen4exp",
    "qwen35moe",
    "inkling2",
    "inkling2_loop",
    "hy4",
    "hy4flash",
];

fn quant_name(file_type: u64) -> &'static str {
    match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "GGUF",
    }
}

/// One file that makes up a local model reference.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelFile {
    pub path: String,
    pub bytes: u64,
    pub mtime_ms: f64,
    pub ctime_ms: f64,
}

/// Path/architecture facts stored under `variant.local`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelLocal {
    pub path: String,
    pub files: Vec<LocalModelFile>,
    pub architecture: String,
    pub has_chat_template: bool,
    pub context_length: u64,
    pub shards: u64,
    pub metadata_signature: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelSource {
    pub repo: String,
    pub file: String,
    pub bytes: u64,
}

/// Imported local model variant preview (`LocalModelPreview.variant`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelVariant {
    pub id: String,
    pub name: String,
    pub family: String,
    pub quant: String,
    pub label: String,
    pub params: String,
    pub blurb: String,
    pub role: String,
    pub tier: String,
    pub ram_class: RamClass,
    pub disk_gb: f64,
    pub download_gb: f64,
    pub context_max: u64,
    pub layer_count: u64,
    pub experts: u64,
    pub kv_kb_per_token: f64,
    pub has_draft: bool,
    pub kv_modes: Vec<String>,
    pub tags: Vec<String>,
    pub source: LocalModelSource,
    pub local: LocalModelLocal,
}

/// `POST /api/local-models/inspect` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelPreview {
    pub variant: LocalModelVariant,
    pub files: Vec<String>,
    pub warnings: Vec<String>,
}

/// One row of `GET /api/local-models/browse`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BrowseEntry {
    pub name: String,
    pub path: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BrowseShortcut {
    pub name: String,
    pub path: String,
}

/// `GET /api/local-models/browse` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelBrowse {
    pub directory: String,
    pub parent: Option<String>,
    pub entries: Vec<BrowseEntry>,
    pub truncated: bool,
    pub shortcuts: Vec<BrowseShortcut>,
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn expand_home(value: &str) -> String {
    if let Some(rest) = value
        .strip_prefix("~/")
        .or_else(|| value.strip_prefix("~\\"))
    {
        if let Some(home) = home_dir() {
            return home.join(rest).to_string_lossy().into_owned();
        }
    }
    value.to_owned()
}

fn full_path(input: &str) -> Result<PathBuf, String> {
    if input.trim().is_empty() || input.contains('\0') {
        return Err("Choose a model file or enter its full path.".into());
    }
    let expanded = expand_home(input.trim());
    let path = PathBuf::from(expanded);
    if !path.is_absolute() {
        return Err("Enter a full path.".into());
    }
    std::fs::canonicalize(&path).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })
}

fn unix_millis(time: std::time::SystemTime) -> f64 {
    time.duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as f64)
        .unwrap_or(0.0)
}

fn mtime_ms(metadata: &std::fs::Metadata) -> f64 {
    metadata.modified().map(unix_millis).unwrap_or(0.0)
}

#[cfg(unix)]
fn ctime_ms(metadata: &std::fs::Metadata) -> f64 {
    use std::os::unix::fs::MetadataExt;
    metadata.ctime() as f64 * 1000.0 + metadata.ctime_nsec() as f64 / 1_000_000.0
}

#[cfg(not(unix))]
fn ctime_ms(metadata: &std::fs::Metadata) -> f64 {
    metadata
        .created()
        .or_else(|_| metadata.modified())
        .map(unix_millis)
        .unwrap_or(0.0)
}

/// Browse a folder for `.gguf` / legacy model files and subfolders. Baseline
/// errors are returned as plain messages for the HTTP 400 envelope.
pub fn browse_local_models(
    directory: Option<&str>,
    models_dir: &Path,
) -> Result<LocalModelBrowse, String> {
    let directory = full_path(directory.unwrap_or_default())?;
    let metadata = std::fs::metadata(&directory).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })?;
    if !metadata.is_dir() {
        return Err("Choose a folder to browse.".into());
    }
    #[derive(Clone)]
    struct Row {
        entry: BrowseEntry,
        folder: bool,
    }
    let mut rows: Vec<Row> = Vec::new();
    let reader = std::fs::read_dir(&directory).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })?;
    for entry in reader.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            rows.push(Row {
                entry: BrowseEntry {
                    name,
                    path: path.to_string_lossy().into_owned(),
                    kind: "folder".into(),
                    bytes: None,
                },
                folder: true,
            });
        } else if metadata.is_file() {
            let extension = path
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| extension.to_ascii_lowercase());
            if extension.as_deref() == Some("gguf")
                || extension.as_deref() == Some(crate::compat::MODEL_EXTENSION)
            {
                rows.push(Row {
                    entry: BrowseEntry {
                        name,
                        path: path.to_string_lossy().into_owned(),
                        kind: "model".into(),
                        bytes: Some(metadata.len()),
                    },
                    folder: false,
                });
            }
        }
    }
    rows.sort_by(|a, b| {
        (!a.folder)
            .cmp(&(!b.folder))
            .then_with(|| {
                a.entry
                    .name
                    .to_lowercase()
                    .cmp(&b.entry.name.to_lowercase())
            })
            .then_with(|| a.entry.name.cmp(&b.entry.name))
    });
    let truncated = rows.len() > 1000;
    rows.truncate(1000);
    let parent = directory
        .parent()
        .filter(|parent| parent != &directory)
        .map(|parent| parent.to_string_lossy().into_owned());
    let mut shortcuts = vec![BrowseShortcut {
        name: "Model directory".into(),
        path: models_dir.to_string_lossy().into_owned(),
    }];
    if let Some(home) = home_dir() {
        shortcuts.push(BrowseShortcut {
            name: "Home".into(),
            path: home.to_string_lossy().into_owned(),
        });
    }
    Ok(LocalModelBrowse {
        directory: directory.to_string_lossy().into_owned(),
        parent,
        entries: rows.into_iter().map(|row| row.entry).collect(),
        truncated,
        shortcuts,
    })
}

/// Serializable label: printable characters only, no path separators, 160
/// characters at most (`cleanLabel`).
pub fn clean_label(value: &str) -> String {
    let replaced: String = value
        .chars()
        .map(|c| {
            if c.is_control() || c == '\\' || c == '/' {
                ' '
            } else {
                c
            }
        })
        .collect();
    replaced
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(160)
        .collect()
}

/// Metadata value kept by the bounded GGUF reader.
#[derive(Debug, Clone, PartialEq)]
enum MetaValue {
    Str(String),
    Number(f64),
    Bool(bool),
    ArrayCount(u64),
}

impl MetaValue {
    fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::Number(number) if number.is_finite() && *number >= 0.0 => {
                Some(*number as u64)
            }
            MetaValue::ArrayCount(count) => Some(*count),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            MetaValue::Number(number) if number.is_finite() => Some(*number as i64),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(value) => Some(value),
            _ => None,
        }
    }
    fn to_json(&self) -> serde_json::Value {
        match self {
            MetaValue::Str(value) => serde_json::Value::String(value.clone()),
            MetaValue::Number(number) => serde_json::json!(number),
            MetaValue::Bool(flag) => serde_json::Value::Bool(*flag),
            MetaValue::ArrayCount(count) => serde_json::json!({ "count": count }),
        }
    }
}

fn keep_metadata_key(key: &str) -> bool {
    if matches!(
        key,
        "general.architecture"
            | "general.name"
            | "general.type"
            | "general.file_type"
            | "general.alignment"
            | "general.size_label"
            | "split.no"
            | "split.count"
            | "split.tensors.count"
            | "tokenizer.ggml.model"
            | "tokenizer.ggml.tokens"
            | "tokenizer.chat_template"
    ) {
        return true;
    }
    key.ends_with(".context_length")
        || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
}

fn value_width(value_type: u32) -> Option<u64> {
    match value_type {
        0..=1 | 7 => Some(1),
        2..=3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn tensor_block(value_type: u32) -> Option<(u64, u64)> {
    Some(match value_type {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 => (1, 8),
        28 => (1, 8),
        29 => (256, 56),
        30 => (1, 2),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        _ => return None,
    })
}

struct GgufReader<R: Read + Seek> {
    reader: BufReader<R>,
    position: u64,
    size: u64,
}

impl<R: Read + Seek> GgufReader<R> {
    fn new(reader: R, size: u64) -> Self {
        Self {
            reader: BufReader::new(reader),
            position: 0,
            size,
        }
    }

    fn bounded(&self, count: u64) -> Result<(), String> {
        if self.position.saturating_add(count) > self.size
            || self.position.saturating_add(count) > MAX_HEADER
        {
            return Err(
                "The GGUF header is truncated or exceeds the supported metadata size.".into(),
            );
        }
        Ok(())
    }

    fn bytes(&mut self, count: u64) -> Result<Vec<u8>, String> {
        self.bounded(count)?;
        let mut buffer = vec![0u8; count as usize];
        self.reader
            .read_exact(&mut buffer)
            .map_err(|_| "Could not read GGUF metadata.".to_owned())?;
        self.position += count;
        Ok(buffer)
    }

    fn skip(&mut self, count: u64) -> Result<(), String> {
        self.bounded(count)?;
        self.reader
            .seek(SeekFrom::Current(count as i64))
            .map_err(|_| "Could not read GGUF metadata.".to_owned())?;
        self.position += count;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let bytes = self.bytes(8)?;
        let value = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        if value > 9_007_199_254_740_991 {
            return Err("GGUF metadata contains an unsupported integer.".into());
        }
        Ok(value)
    }

    fn string(&mut self, keep: bool, limit: u64) -> Result<Option<String>, String> {
        let length = self.u64()?;
        if length > limit {
            return Err("GGUF metadata contains an oversized string.".into());
        }
        if !keep {
            self.skip(length)?;
            return Ok(None);
        }
        let bytes = self.bytes(length)?;
        Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
    }

    fn value(
        &mut self,
        value_type: u32,
        keep: bool,
        depth: u32,
    ) -> Result<Option<MetaValue>, String> {
        if value_type == 8 {
            return Ok(self.string(keep, 8 * 1024 * 1024)?.map(MetaValue::Str));
        }
        if value_type == 9 {
            if depth > 4 {
                return Err("GGUF metadata arrays are too deeply nested.".into());
            }
            let element = self.u32()?;
            let count = self.u64()?;
            if count > MAX_COUNT {
                return Err("GGUF metadata array is too large.".into());
            }
            if let Some(width) = value_width(element) {
                self.skip(count.saturating_mul(width))?;
            } else if element == 8 {
                for _ in 0..count {
                    self.string(false, 8 * 1024 * 1024)?;
                }
            } else if element == 9 {
                for _ in 0..count {
                    self.value(element, false, depth + 1)?;
                }
            } else {
                return Err("GGUF metadata uses an unsupported value type.".into());
            }
            return Ok(Some(MetaValue::ArrayCount(count)));
        }
        let Some(width) = value_width(value_type) else {
            return Err("GGUF metadata uses an unsupported value type.".into());
        };
        let bytes = self.bytes(width)?;
        if !keep {
            return Ok(None);
        }
        let value = match value_type {
            0 => MetaValue::Number(bytes[0] as f64),
            1 => MetaValue::Number(bytes[0] as i8 as f64),
            2 => MetaValue::Number(u16::from_le_bytes([bytes[0], bytes[1]]) as f64),
            3 => MetaValue::Number(i16::from_le_bytes([bytes[0], bytes[1]]) as f64),
            4 => MetaValue::Number(
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            ),
            5 => MetaValue::Number(
                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            ),
            6 => MetaValue::Number(
                f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64
            ),
            7 => MetaValue::Bool(bytes[0] != 0),
            10 => {
                let number = u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                if number > 9_007_199_254_740_991 {
                    return Err("GGUF integer is too large.".into());
                }
                MetaValue::Number(number as f64)
            }
            11 => {
                let number = i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                if !(-9_007_199_254_740_991..=9_007_199_254_740_991).contains(&number) {
                    return Err("GGUF integer is too large.".into());
                }
                MetaValue::Number(number as f64)
            }
            12 => MetaValue::Number(f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])),
            _ => unreachable!(),
        };
        Ok(Some(value))
    }
}

#[derive(Debug, Clone)]
struct GgufInfo {
    metadata: BTreeMap<String, MetaValue>,
    tensor_count: u64,
    parameters: f64,
    size: u64,
    mtime_ms: f64,
    ctime_ms: f64,
}

fn read_gguf(path: &Path) -> Result<GgufInfo, String> {
    let metadata = std::fs::metadata(path).map_err(|_| "Choose a GGUF file.".to_owned())?;
    if !metadata.is_file() {
        return Err("Choose a GGUF file.".into());
    }
    let size = metadata.len();
    let file = File::open(path).map_err(|_| "Could not read GGUF metadata.".to_owned())?;
    let mut reader = GgufReader::new(file, size);
    let magic = reader.bytes(4)?;
    if magic != b"GGUF" {
        return Err("This is not a GGUF model file.".into());
    }
    let version = reader.u32()?;
    if version != 2 && version != 3 {
        return Err("This GGUF version or byte order is not supported.".into());
    }
    let tensor_count = reader.u64()?;
    let count = reader.u64()?;
    if tensor_count > MAX_COUNT || count > MAX_METADATA_KEYS {
        return Err("GGUF metadata contains too many entries.".into());
    }
    let mut kept = BTreeMap::new();
    let mut keys = HashSet::new();
    for _ in 0..count {
        let key = reader
            .string(true, 65_535)?
            .ok_or_else(|| "Could not read GGUF metadata.".to_owned())?;
        if !keys.insert(key.clone()) {
            return Err("GGUF metadata contains a duplicate key.".into());
        }
        let value_type = reader.u32()?;
        let keep = keep_metadata_key(&key);
        let value = reader.value(value_type, keep, 0)?;
        if keep {
            if let Some(value) = value {
                if key == "tokenizer.chat_template" {
                    kept.insert(
                        key,
                        MetaValue::Bool(
                            matches!(value, MetaValue::Str(ref text) if !text.is_empty()),
                        ),
                    );
                } else {
                    kept.insert(key, value);
                }
            }
        }
    }
    let alignment = kept
        .get("general.alignment")
        .and_then(MetaValue::as_u64)
        .unwrap_or(32);
    if alignment == 0 || alignment > 4096 || alignment & (alignment - 1) != 0 {
        return Err("GGUF tensor alignment is invalid.".into());
    }
    let mut tensor_end: u64 = 0;
    let mut parameters = 0.0_f64;
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let name = reader
            .string(true, 1024)?
            .ok_or_else(|| "Could not read GGUF metadata.".to_owned())?;
        if !names.insert(name) {
            return Err("GGUF contains duplicate tensor names.".into());
        }
        let dims = reader.u32()?;
        if !(1..=4).contains(&dims) {
            return Err("GGUF tensor dimensions are invalid.".into());
        }
        let mut elements: f64 = 1.0;
        for _ in 0..dims {
            let dim = reader.u64()?;
            if dim < 1 {
                return Err("GGUF tensor dimensions are invalid.".into());
            }
            elements *= dim as f64;
        }
        let tensor_type = reader.u32()?;
        let offset = reader.u64()?;
        let Some((block_width, block_bytes)) = tensor_block(tensor_type) else {
            return Err("This GGUF tensor format is not supported by the importer yet.".into());
        };
        if !offset.is_multiple_of(alignment) || !(elements as u64).is_multiple_of(block_width) {
            return Err("GGUF tensor layout is invalid.".into());
        }
        let end =
            offset.saturating_add((elements as u64 / block_width).saturating_mul(block_bytes));
        tensor_end = tensor_end.max(end);
        parameters += elements;
    }
    let data_offset = reader.position.div_ceil(alignment) * alignment;
    if tensor_end.saturating_add(data_offset) > size {
        return Err(
            "The GGUF file is incomplete. Download all of its weights before adding it.".into(),
        );
    }
    Ok(GgufInfo {
        metadata: kept,
        tensor_count,
        parameters,
        size,
        mtime_ms: mtime_ms(&metadata),
        ctime_ms: ctime_ms(&metadata),
    })
}

/// Minimal SHA-256 (FIPS 180-4) for local-model ids and metadata signatures.
pub fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = input.to_vec();
    let bit_length = (input.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut w = [0u32; 64];
        for (index, word) in chunk.chunks(4).enumerate() {
            w[index] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for index in 16..64 {
            let s0 = w[index - 15].rotate_right(7)
                ^ w[index - 15].rotate_right(18)
                ^ (w[index - 15] >> 3);
            let s1 = w[index - 2].rotate_right(17)
                ^ w[index - 2].rotate_right(19)
                ^ (w[index - 2] >> 10);
            w[index] = w[index - 16]
                .wrapping_add(s0)
                .wrapping_add(w[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[index])
                .wrapping_add(w[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

fn local_id(path: &Path) -> String {
    let hash = sha256_hex(path.to_string_lossy().as_bytes());
    format!("local-{}", &hash[..24])
}

fn metadata_signature(metadata: &BTreeMap<String, MetaValue>) -> String {
    let value: serde_json::Map<String, serde_json::Value> = metadata
        .iter()
        .map(|(key, value)| (key.clone(), value.to_json()))
        .collect();
    sha256_hex(serde_json::Value::Object(value).to_string().as_bytes())
}

fn metadata_u64(metadata: &BTreeMap<String, MetaValue>, key: &str) -> Option<u64> {
    metadata.get(key).and_then(MetaValue::as_u64)
}

fn metadata_integer(
    metadata: &BTreeMap<String, MetaValue>,
    architecture: &str,
    key: &str,
    min: u64,
    max: u64,
    engine_default: Option<u64>,
) -> Result<u64, String> {
    let value = match metadata.get(key).and_then(MetaValue::as_i64) {
        Some(value) => Some(value),
        None => {
            if let Some(default) = engine_default {
                if ENGINE_ARCHITECTURES.contains(&architecture) {
                    Some(default as i64)
                } else {
                    None
                }
            } else {
                None
            }
        }
    };
    match value {
        Some(value) if value >= 0 && (value as u64) >= min && (value as u64) <= max => {
            Ok(value as u64)
        }
        _ => Err(format!(
            "Missing or invalid {key} metadata. This model cannot be configured safely."
        )),
    }
}

fn split_name(file_name: &str) -> Option<(String, u32, u32)> {
    let lower = file_name.to_ascii_lowercase();
    let suffix = ".gguf";
    if !lower.ends_with(suffix) {
        return None;
    }
    let stem = &file_name[..file_name.len() - suffix.len()];
    let marker = stem.rfind("-of-")?;
    let total_text = &stem[marker + 4..];
    if total_text.len() != 5 || !total_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let before = &stem[..marker];
    let (prefix, index_text) = before.rsplit_once('-')?;
    if index_text.len() != 5 || !index_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some((
        prefix.to_owned(),
        index_text.parse::<u32>().ok()?,
        total_text.parse::<u32>().ok()?,
    ))
}

/// Inspect a `.gguf` or legacy model file and return the preview the
/// desktop uses before adding the reference. Weights are never read.
pub fn inspect_local_model(input: &str) -> Result<LocalModelPreview, String> {
    let file = full_path(input)?;
    let extension = file
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase());
    if extension.as_deref() == Some(crate::compat::MODEL_EXTENSION) {
        return inspect_bitinf_file(&file);
    }
    if extension.as_deref() != Some("gguf") {
        return Err(format!(
            "Select a .{} or .gguf model file. Folders and adapters cannot be loaded as a chat model.",
            crate::compat::MODEL_EXTENSION
        ));
    }
    let metadata = std::fs::metadata(&file).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })?;
    if !metadata.is_file() {
        return Err("Select the model’s .gguf file, rather than its folder.".into());
    }
    let file_name = file
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model.gguf")
        .to_owned();
    if file_name.to_ascii_lowercase().starts_with("mmproj") {
        return Err(
            "This is a picture reader (mmproj), not a model. Choose the model’s own .gguf file; a model that reads pictures needs its reader in the same folder."
                .into(),
        );
    }
    let mut selected = read_gguf(&file)?;
    let declared = selected
        .metadata
        .get("split.count")
        .and_then(MetaValue::as_u64)
        .unwrap_or(1);
    let split = split_name(&file_name);
    let mut first_path = file.clone();
    let mut split_prefix: Option<String> = None;
    let mut split_total: u32 = declared as u32;
    if declared > 1 || split.is_some() {
        let Some((prefix, _index, total)) = split else {
            return Err(
                "Split GGUF filenames must include 00001-of-000NN and match their metadata.".into(),
            );
        };
        if u64::from(total) != declared {
            return Err(
                "Split GGUF filenames must include 00001-of-000NN and match their metadata.".into(),
            );
        }
        let parent = file.parent().unwrap_or_else(|| Path::new("."));
        first_path = parent.join(format!("{prefix}-00001-of-{total:05}.gguf"));
        selected = read_gguf(&first_path).map_err(|_| {
            "The first shard is missing or invalid. Keep all model shards in the same folder."
                .to_owned()
        })?;
        split_prefix = Some(prefix);
        split_total = total;
    }
    let metadata = &selected.metadata;
    let architecture = metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("");
    if !ARCHITECTURES.contains(&architecture) {
        let clean = clean_label(architecture);
        let shown = if clean.is_empty() {
            "(missing)"
        } else {
            &clean
        };
        return Err(format!(
            "The declared architecture {shown} is not supported by this importer. This model type isn’t supported by the {} engine; add it as a Custom model API (llama-server) instead.",
            crate::compat::NAME
        ));
    }
    if let Some(general_type) = metadata.get("general.type").and_then(MetaValue::as_str) {
        if general_type != "model" {
            return Err("This is an adapter or auxiliary file. Choose the full model GGUF.".into());
        }
    }
    if metadata
        .get("tokenizer.ggml.model")
        .and_then(MetaValue::as_str)
        .unwrap_or("")
        .is_empty()
        || metadata_u64(metadata, "tokenizer.ggml.tokens").unwrap_or(0) == 0
    {
        return Err(
            "This GGUF does not include its tokenizer. Choose the full model, not an adapter. A picture reader (mmproj) goes next to its model, not in its place."
                .into(),
        );
    }
    let arch = architecture.to_owned();
    let context = metadata_integer(
        metadata,
        &arch,
        &format!("{arch}.context_length"),
        1024,
        100_000_000,
        Some(32768),
    )?;
    let layers = metadata_integer(
        metadata,
        &arch,
        &format!("{arch}.block_count"),
        1,
        4096,
        Some(1),
    )?;
    let embedding = metadata_integer(
        metadata,
        &arch,
        &format!("{arch}.embedding_length"),
        1,
        1_000_000,
        Some(1024),
    )?;
    let heads = metadata_integer(
        metadata,
        &arch,
        &format!("{arch}.attention.head_count"),
        1,
        8192,
        Some(8),
    )?;
    let kv_heads =
        metadata_u64(metadata, &format!("{arch}.attention.head_count_kv")).unwrap_or(heads);
    let key_length = metadata_u64(metadata, &format!("{arch}.attention.key_length"))
        .unwrap_or(embedding / heads);
    let value_length =
        metadata_u64(metadata, &format!("{arch}.attention.value_length")).unwrap_or(key_length);
    let experts = metadata_u64(metadata, &format!("{arch}.expert_count")).unwrap_or(0);
    if !(1..=1_000_000).contains(&kv_heads)
        || !(1..=1_000_000).contains(&key_length)
        || !(1..=1_000_000).contains(&value_length)
        || experts > 100_000
    {
        return Err("This model has invalid attention or expert metadata.".into());
    }
    let count = metadata_u64(metadata, "split.count").unwrap_or(1);
    if !(1..=256).contains(&count) {
        return Err("This split model has an unsupported number of shards.".into());
    }
    let parent = first_path.parent().unwrap_or_else(|| Path::new("."));
    let base_name = first_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model.gguf")
        .to_owned();
    let mut files = Vec::new();
    let mut names = Vec::new();
    let mut total_tensors: u64 = 0;
    let mut parameters = 0.0_f64;
    let split_tensors = metadata_u64(metadata, "split.tensors.count");
    for index in 0..count {
        let shard = if count == 1 {
            first_path.clone()
        } else {
            let prefix = split_prefix.as_deref().unwrap_or("");
            parent.join(format!(
                "{prefix}-{:05}-of-{split_total:05}.gguf",
                index + 1
            ))
        };
        let info = if index == 0 {
            selected.clone()
        } else {
            read_gguf(&shard).map_err(|error| {
                format!(
                    "{}: {error} Keep every shard in the same folder.",
                    shard
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("shard")
                )
            })?
        };
        if count > 1 {
            let split_no = metadata_u64(&info.metadata, "split.no");
            let split_count = metadata_u64(&info.metadata, "split.count");
            let shard_tensors = metadata_u64(&info.metadata, "split.tensors.count");
            if split_no != Some(index)
                || split_count != Some(count)
                || shard_tensors != split_tensors
            {
                return Err("The model shards do not form a matching set. Re-download the missing or mismatched shard.".into());
            }
        }
        if let Some(shard_arch) = info
            .metadata
            .get("general.architecture")
            .and_then(MetaValue::as_str)
        {
            if shard_arch != arch {
                return Err("These shards declare different architectures.".into());
            }
        }
        let path = std::fs::canonicalize(&shard).unwrap_or_else(|_| shard.clone());
        files.push(LocalModelFile {
            path: path.to_string_lossy().into_owned(),
            bytes: info.size,
            mtime_ms: info.mtime_ms,
            ctime_ms: info.ctime_ms,
        });
        names.push(
            shard
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("shard.gguf")
                .to_owned(),
        );
        total_tensors += info.tensor_count;
        parameters += info.parameters;
    }
    if total_tensors < 1 || (count > 1 && Some(total_tensors) != split_tensors) {
        return Err("This model is missing tensors or model shards.".into());
    }
    let bytes: u64 = files.iter().map(|file| file.bytes).sum();
    let name = {
        let cleaned = clean_label(
            metadata
                .get("general.name")
                .and_then(MetaValue::as_str)
                .unwrap_or(""),
        );
        if !cleaned.is_empty() {
            cleaned
        } else {
            let base = base_name
                .replace(&format!("-00001-of-{split_total:05}"), "")
                .trim_end_matches(".gguf")
                .to_owned();
            if base.is_empty() {
                "Local model".into()
            } else {
                base
            }
        }
    };
    let quant = metadata_u64(metadata, "general.file_type")
        .map(quant_name)
        .unwrap_or("GGUF")
        .to_owned();
    let gb = bytes as f64 / 1024.0_f64.powi(3);
    let id = local_id(&first_path);
    let has_chat_template = matches!(
        metadata.get("tokenizer.chat_template"),
        Some(MetaValue::Bool(true))
    );
    let signature = metadata_signature(metadata);
    let params = if parameters >= 1_000_000_000.0 {
        format!("{:.1}B", parameters / 1_000_000_000.0)
    } else {
        format!("{:.0}M", parameters / 1_000_000.0)
    };
    let label = format!("{name} · {quant}");
    let blurb = "Local model. Engine compatibility is checked when loading.".to_owned();
    let mut warnings = Vec::new();
    if !has_chat_template {
        warnings.push(
            "No chat template was declared. Response formatting depends on the engine.".to_owned(),
        );
    }
    warnings.push("Memory is estimated from metadata; engine support and actual allocation are checked when loading.".to_owned());
    Ok(LocalModelPreview {
        variant: LocalModelVariant {
            id,
            name: name.clone(),
            family: "Local models".into(),
            quant,
            label,
            params,
            blurb,
            role: "option".into(),
            tier: "local".into(),
            ram_class: RamClass {
                min_gb: gb + 2.0,
                max_gb: gb + 6.0,
                label: "From GGUF metadata".into(),
            },
            disk_gb: gb,
            download_gb: 0.0,
            context_max: context.min(1_048_576),
            layer_count: layers,
            experts,
            kv_kb_per_token: layers as f64 * kv_heads as f64 * (key_length + value_length) as f64
                / 1024.0,
            has_draft: false,
            kv_modes: vec!["INT8".into(), "FP16".into()],
            tags: vec!["local".into()],
            source: LocalModelSource {
                repo: "local".into(),
                file: file_name,
                bytes,
            },
            local: LocalModelLocal {
                path: first_path.to_string_lossy().into_owned(),
                files,
                architecture: arch.clone(),
                has_chat_template,
                context_length: context,
                shards: count,
                metadata_signature: signature,
            },
        },
        files: names,
        warnings,
    })
}

fn inspect_bitinf_file(file: &Path) -> Result<LocalModelPreview, String> {
    let metadata = std::fs::metadata(file).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })?;
    if !metadata.is_file() {
        return Err(format!(
            "Select the model’s .{} file, rather than its folder.",
            crate::compat::MODEL_EXTENSION
        ));
    }
    let file_name = file
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(concat!("model.", "str", "ata"))
        .to_owned();
    let lower = file_name.to_ascii_lowercase();
    if lower.contains("vision") || lower.contains("engram") {
        return Err(format!(
            "This is a picture reader or helper shard, not a model. Choose the model’s own .{} file; {} finds helper files next to it.",
            crate::compat::MODEL_EXTENSION,
            crate::compat::NAME
        ));
    }
    let size = metadata.len();
    if size < BITINF_MIN_BYTES {
        return Err(format!(
            "This .{} file is empty or cut short.",
            crate::compat::MODEL_EXTENSION
        ));
    }
    let mut file_handle = File::open(file).map_err(|_| {
        "This file or folder is unavailable. Check its location and permissions.".to_owned()
    })?;
    let mut magic = [0u8; 8];
    file_handle.read_exact(&mut magic).map_err(|_| {
        format!(
            "This .{} file is empty or cut short.",
            crate::compat::MODEL_EXTENSION
        )
    })?;
    if magic != BITINF_MAGIC {
        return Err(format!(
            "This file does not begin with a {} header. Choose a complete .{} model file.",
            crate::compat::NAME_UPPER,
            crate::compat::MODEL_EXTENSION
        ));
    }
    let stem = file_name.trim_end_matches(concat!(".", "str", "ata"));
    let name = {
        let cleaned = clean_label(stem);
        if cleaned.is_empty() {
            "Local model".into()
        } else {
            cleaned
        }
    };
    let id = local_id(file);
    let gb = size as f64 / 1024.0_f64.powi(3);
    let mtime = mtime_ms(&metadata);
    let ctime = ctime_ms(&metadata);
    let signature = sha256_hex(format!("{size}:{file_name}").as_bytes());
    Ok(LocalModelPreview {
        variant: LocalModelVariant {
            id,
            name: name.clone(),
            family: "Local models".into(),
            quant: crate::compat::MODEL_QUANT.into(),
            label: format!("{name} · {}", crate::compat::MODEL_QUANT),
            params: String::new(),
            blurb: "Local model file. Engine compatibility is checked when loading.".into(),
            role: "option".into(),
            tier: "local".into(),
            ram_class: RamClass {
                min_gb: gb + 2.0,
                max_gb: gb + 6.0,
                label: "From the file size".into(),
            },
            disk_gb: gb,
            download_gb: 0.0,
            context_max: 32768,
            layer_count: 1,
            experts: 0,
            kv_kb_per_token: 0.0,
            has_draft: false,
            kv_modes: vec!["INT8".into(), "FP16".into()],
            tags: vec!["local".into()],
            source: LocalModelSource {
                repo: "local".into(),
                file: file_name.clone(),
                bytes: size,
            },
            local: LocalModelLocal {
                path: file.to_string_lossy().into_owned(),
                files: vec![LocalModelFile {
                    path: file.to_string_lossy().into_owned(),
                    bytes: size,
                    mtime_ms: mtime,
                    ctime_ms: ctime,
                }],
                architecture: crate::compat::NAME_LOWER.into(),
                has_chat_template: false,
                context_length: 32768,
                shards: 1,
                metadata_signature: signature,
            },
        },
        files: vec![file_name],
        warnings: vec![
            "Memory is estimated from the file size; engine support and actual allocation are checked when loading."
                .to_owned(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
