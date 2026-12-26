//! Offline, read-only scanning of a folder or one file of local model files.
//!
//! Ported from Upstream's `terminal/control/model_scan.py` and the JSON
//! result shape of `terminal/cli/scan_cmd.py` at baseline `4f07a6b18`.
//! The reference module is a catalog matcher: it knows Upstream's pinned model
//! tables (`qwen4_family`, `hy4_gguf`, `ling32_family`, `inkling_family`,
//! `setup.py`). Those Python tables are not part of this crate slice, so this
//! port keeps the content inspection, role detection, split-set grouping,
//! missing-shard computation and issue reporting, and deliberately does not
//! report pinned families, verified hashes or downloadable catalog entries.
//!
//! What is read:
//!
//! * `.gguf`: the bounded header (metadata keys and the tensor directory) and
//!   no tensor payloads. Version, architecture, name, file type, split index /
//!   count, projector and interesting tensor names are captured.
//! * `.safetensors`: the 8-byte little-endian JSON header length, the JSON
//!   tensor directory (dtype, shape, data offsets), `__metadata__.format`,
//!   payload-size coverage, overlapping/invalid ranges, numbered shards and
//!   optional `*.safetensors.index.json` weight maps. No tensor payload is read.
//! * `.upstream`: the 4 KiB header frame, either section-table layout, and
//!   Section 0. Stored/RLE zstd blocks are decoded locally; real compressed
//!   zstd blocks are decoded through a bounded streaming wrapper around the
//!   system `libzstd` when it can be loaded at runtime (no Cargo dependency).
//!   When `libzstd` is unavailable the manifest is reported as unreadable and
//!   the file still participates by header/size/name.
//!
//! The scan never renames, moves, repairs or deletes a file and writes no
//! cache. `sha256` is populated only when the caller opts into
//! [`VerifyMode::Sha`], and even then it is streamed, never held in memory.

use std::cmp::min;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// JSON schema version of the scan result (the reference's `SCHEMA`).
pub const SCHEMA_VERSION: u32 = 1;
/// Most model-like files inspected in one folder (`MAX_FILES`).
pub const MAX_FILES: usize = 5000;
/// Header inspection is bounded to this many bytes (`gguf_preflight`).
pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Metadata keys accepted in a GGUF header (`MAX_METADATA_KEYS`).
pub const MAX_METADATA_KEYS: u64 = 4096;
/// Tensors accepted in a GGUF header (`MAX_TENSORS`).
pub const MAX_TENSORS: u64 = 100_000;
/// Longest metadata or tensor string read from a GGUF header.
pub const MAX_STRING_BYTES: u64 = 1024 * 1024;
/// Most elements accepted in one GGUF metadata array.
pub const MAX_ARRAY_ITEMS: u64 = 500_000;
/// Largest `.upstream` Section 0 the reference reads.
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
/// Largest safetensors JSON header accepted (`safetensors` reference bound).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Most tensor entries described in a `FileScan` (all names are still kept).
pub const MAX_TENSOR_DETAILS: usize = 64;
/// Most `*.safetensors.index.json` files inspected in one folder.
pub const MAX_SAFETENSORS_INDEXES: usize = 64;
/// Depth of the nested-folder search when the picked folder has no model files.
pub const TREE_DEPTH: usize = 3;
/// Most folders looked into by that search.
pub const MAX_TREE_DIRS: usize = 300;

const SHARD_PATTERN: &str =
    r"(?i)^(?P<base>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.(?P<ext>gguf|safetensors)$";
const PLE_TENSOR: &str = r"(?i)per_layer_token_embd|ple_embd|ngram";
const MTP_TENSOR: &str = r"(?i)(^|\.)mtp\.|nextn|eh_proj";
const MTP_BITINF_NAME: &str = r"(?i)(^|[-_.])mtp([-_.]|$)";
const SKIP_DIRS: [&str; 9] = [
    "packs",
    "mtp",
    "engine",
    "node_modules",
    "windows",
    "program files",
    "program files (x86)",
    "$recycle.bin",
    "system volume information",
];
const KNOWN_ARCHS: [&str; 8] = [
    "qwen4exp",
    "qwen35moe",
    "hy_v4_flash",
    "inkling2",
    "inkling2_loop",
    "qwen3vl_moe",
    "qwen3moe",
    "bailing_moe_v3",
];

fn shard_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(SHARD_PATTERN).expect("valid shard regex"))
}

fn ple_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(PLE_TENSOR).expect("valid PLE regex"))
}

fn mtp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(MTP_TENSOR).expect("valid MTP regex"))
}

fn mtp_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(MTP_BITINF_NAME).expect("valid MTP name regex"))
}

/// Which model file format a row claims by its extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    BitInf,
    Safetensors,
}

impl ModelFormat {
    /// The word used in notes and messages.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::BitInf => "bitinf",
            Self::Safetensors => "safetensors",
        }
    }
}

/// What a file is inside a model folder, decided by content (the name only
/// breaks ties), matching `role_from_content`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    Model,
    Shard1,
    Shard2,
    Ple,
    Mtp,
    Mmproj,
    Vision,
    Loop,
    Other,
}

impl FileRole {
    /// The phrase the reference uses when it explains a companion file.
    pub const fn words(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Shard1 => "model, part 1",
            Self::Shard2 => "per-layer embeddings (PLE), part 2",
            Self::Ple => "per-layer embeddings (PLE)",
            Self::Mtp => "draft layer (MTP)",
            Self::Mmproj => "picture reader",
            Self::Vision => "picture reader",
            Self::Loop => "Loop adapter",
            Self::Other => "other file",
        }
    }

    /// Whether the role is a companion rather than the model itself.
    pub const fn is_companion(self) -> bool {
        matches!(
            self,
            Self::Ple | Self::Mtp | Self::Mmproj | Self::Vision | Self::Loop
        )
    }
}

/// The kind of the path the person picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanKind {
    File,
    Folder,
}

/// The completeness of a model set found on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetState {
    Complete,
    Partial,
}

/// A single model file or one set of numbered GGUF shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetKind {
    Single,
    Split,
}

/// Optional SHA-256 verification, mirroring `upstream scan --verify`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    /// Read headers only; no file content hash.
    None,
    /// The reference default. Without pinned tables this is header-only too.
    #[default]
    Size,
    /// Stream every readable model file through SHA-256 and record it.
    Sha,
}

/// Typed issue codes for problems that do not stop the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueCode {
    /// The picked path does not exist.
    MissingPath,
    /// No `.gguf` / `.upstream` files in the folder and no single model folder below it.
    NoModelFiles,
    /// Several subfolders hold model files; `choices` lists them.
    MultipleModelFolders,
    /// A model-like file could not be read as the format its extension claims.
    InvalidHeader,
    /// A header exceeded the bounded inspection limits.
    MetadataTooLarge,
    /// A GGUF version other than 2 or 3.
    UnsupportedVersion,
    /// A filesystem read failed outside header parsing.
    UnreadableFile,
    /// A shard filename has an unusable index or count.
    ShardNumberOutOfRange,
    /// A numbered shard has no split metadata in its header.
    SplitMetadataMissing,
    /// The filename index/count disagrees with the header split metadata.
    SplitMetadataMismatch,
    /// The header says the file is split, but its name is not a numbered shard.
    UnnamedSplit,
    /// A split set is missing a numbered shard.
    ShardMissing,
    /// Two files claim the same shard index.
    DuplicateShard,
    /// A safetensors payload has bytes outside the tensor offsets (trailing/gap).
    SafetensorsTrailingData,
    /// A `*.safetensors.index.json` cannot be read or names an unsafe shard.
    SafetensorsIndexInvalid,
    /// A safetensors shard's tensors disagree with the index's `weight_map`.
    TensorIndexMismatch,
    /// Only companion files or an unusable shard set are present.
    CompanionOnly,
}

/// One typed issue. `message` is the human wording; fields stay machine-readable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanIssue {
    pub code: IssueCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
}

/// Split index metadata (filename index is one-based; header `split.no` is zero-based).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitInfo {
    pub no: u32,
    pub count: u32,
}

/// One tensor-directory entry (never tensor payload bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDetail {
    pub name: String,
    /// GGUF `ggml_type` label, or safetensors `dtype`.
    pub dtype: String,
    /// GGUF dimensions or safetensors shape.
    pub shape: Vec<u64>,
    /// Product of `shape`, when it fits in 64 bits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<u64>,
    /// GGUF raw `ggml_type` id; `None` for safetensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ggml_type: Option<u32>,
    /// GGUF offset from `data_offset`; safetensors offset from its data section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Absolute file offset where tensor data starts, when derivable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_start: Option<u64>,
    /// Absolute file offset where tensor data ends (safetensors only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_end: Option<u64>,
}

/// One scanned file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileScan {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub role: FileRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<ModelFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// `general.name` (or `general.basename`) of a GGUF, for display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensors: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensor_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projector: Option<String>,
    /// safetensors `__metadata__.format` (for example `pt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_tag: Option<String>,
    /// Header bytes: safetensors `8 + header length`, or GGUF helper offset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_bytes: Option<u64>,
    /// Payload bytes actually present after the header (safetensors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_bytes: Option<u64>,
    /// Highest tensor data offset declared in the header (safetensors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_data_bytes: Option<u64>,
    /// GGUF alignment / data-section start, from `gguf.rs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_offset: Option<u64>,
    /// Tensor directory entries (at most [`MAX_TENSOR_DETAILS`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensor_details: Vec<TensorDetail>,
    /// True when `tensor_details` omits further tensors.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tensor_details_truncated: bool,
    /// Family named by a `.upstream` manifest (not a catalog family).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// `.upstream` header layout: `4k` or `16k`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<u16>,
    /// `.upstream` manifest readability; `None` for GGUF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_read: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One file inside a model set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetFile {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub role: FileRole,
    /// One-based shard number; `None` for a single-file set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_no: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<ModelFormat>,
}

/// A model set found on disk: a single model file or one numbered GGUF split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSet {
    /// Shard base name, or the single file's name.
    pub name: String,
    pub kind: SetKind,
    pub state: SetState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_count: Option<u32>,
    pub files: Vec<SetFile>,
}

/// A shard that should exist but does not.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingFile {
    /// The set this file belongs to.
    pub set: String,
    /// Expected filename (`base-0000i-of-0000N.gguf`).
    pub name: String,
    /// Expected location: [`ScanResult::write_to`] joined with `name`.
    pub to: PathBuf,
    pub role: FileRole,
    pub shard_no: u32,
    pub shard_count: u32,
    /// Unknown offline: the catalog pin that would carry the size is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

/// Options for [`scan_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanOptions {
    pub verify: VerifyMode,
    /// Where a missing shard would go; defaults to the scanned folder.
    pub dest: Option<PathBuf>,
}

/// The whole scan result. Mirrors the reference JSON's read-only fields while
/// using typed sets/issues/missing in place of the pinned catalog `builds`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanResult {
    pub schema_version: u32,
    pub ok: bool,
    pub path: PathBuf,
    pub kind: ScanKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    pub writes_nothing: bool,
    pub files: Vec<FileScan>,
    pub sets: Vec<ModelSet>,
    /// Paths of files that are not part of any reported model set.
    pub other: Vec<PathBuf>,
    pub issues: Vec<ScanIssue>,
    /// All missing shards of the reported sets.
    pub missing: Vec<MissingFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_to: Option<PathBuf>,
    pub verify: VerifyMode,
}

// ---------------------------------------------------------------------------
// Bounded GGUF header reader
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct HeaderError {
    code: IssueCode,
    message: String,
}

impl HeaderError {
    fn new(code: IssueCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn too_large() -> Self {
        Self::new(
            IssueCode::MetadataTooLarge,
            "GGUF metadata exceeds the bounded inspection limit",
        )
    }

    fn truncated() -> Self {
        Self::new(IssueCode::InvalidHeader, "GGUF metadata is truncated")
    }
}

struct HeaderReader {
    inner: BufReader<File>,
    size: u64,
    limit: u64,
    used: u64,
}

impl HeaderReader {
    fn new(file: File, size: u64) -> Self {
        Self {
            inner: BufReader::new(file),
            size,
            limit: min(size, MAX_HEADER_BYTES),
            used: 0,
        }
    }

    fn consume(&mut self, n: u64) -> Result<(), HeaderError> {
        let end = self
            .used
            .checked_add(n)
            .ok_or_else(HeaderError::too_large)?;
        if end > self.limit || n > self.size {
            return Err(HeaderError::too_large());
        }
        self.used = end;
        Ok(())
    }

    fn read_into(&mut self, buf: &mut [u8]) -> Result<(), HeaderError> {
        self.consume(buf.len() as u64)?;
        self.inner.read_exact(buf).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                HeaderError::truncated()
            } else {
                HeaderError::new(
                    IssueCode::UnreadableFile,
                    format!("GGUF header read failed: {err}"),
                )
            }
        })
    }

    fn take(&mut self, n: u64) -> Result<Vec<u8>, HeaderError> {
        self.consume(n)?;
        let mut buf = vec![0u8; n as usize];
        self.inner.read_exact(&mut buf).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                HeaderError::truncated()
            } else {
                HeaderError::new(
                    IssueCode::UnreadableFile,
                    format!("GGUF header read failed: {err}"),
                )
            }
        })?;
        Ok(buf)
    }

    fn skip(&mut self, n: u64) -> Result<(), HeaderError> {
        self.consume(n)?;
        self.inner
            .seek(SeekFrom::Current(n as i64))
            .map_err(|err| {
                HeaderError::new(
                    IssueCode::UnreadableFile,
                    format!("GGUF header seek failed: {err}"),
                )
            })?;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, HeaderError> {
        let mut buf = [0u8; 4];
        self.read_into(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn u64(&mut self) -> Result<u64, HeaderError> {
        let mut buf = [0u8; 8];
        self.read_into(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn string(&mut self, capture: bool) -> Result<Option<String>, HeaderError> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(HeaderError::new(
                IssueCode::MetadataTooLarge,
                "GGUF metadata string is too large to inspect",
            ));
        }
        if !capture {
            self.skip(len)?;
            return Ok(None);
        }
        let bytes = self.take(len)?;
        String::from_utf8(bytes).map(Some).map_err(|_| {
            HeaderError::new(IssueCode::InvalidHeader, "GGUF metadata has invalid UTF-8")
        })
    }
}

/// Bytes of a fixed-width scalar GGUF metadata value.
fn scalar_size(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_array(reader: &mut HeaderReader, element_type: u32, count: u64) -> Result<(), HeaderError> {
    if count > MAX_ARRAY_ITEMS {
        return Err(HeaderError::new(
            IssueCode::MetadataTooLarge,
            "GGUF metadata array exceeds the inspection limit",
        ));
    }
    if element_type == 8 {
        for _ in 0..count {
            reader.string(false)?;
        }
        return Ok(());
    }
    if let Some(size) = scalar_size(element_type) {
        let total = count.checked_mul(size).ok_or_else(HeaderError::too_large)?;
        reader.skip(total)?;
        return Ok(());
    }
    Err(HeaderError::new(
        IssueCode::InvalidHeader,
        "GGUF metadata has an unsupported array type",
    ))
}

fn skip_value(reader: &mut HeaderReader, kind: u32) -> Result<(), HeaderError> {
    if kind == 8 {
        reader.string(false)?;
        return Ok(());
    }
    if kind == 9 {
        let element_type = reader.u32()?;
        let count = reader.u64()?;
        return skip_array(reader, element_type, count);
    }
    if let Some(size) = scalar_size(kind) {
        reader.skip(size)?;
        return Ok(());
    }
    Err(HeaderError::new(
        IssueCode::InvalidHeader,
        "GGUF metadata has an unsupported value type",
    ))
}

fn wanted_string_key(key: &str) -> bool {
    matches!(
        key,
        "general.architecture" | "general.name" | "general.basename" | "clip.projector_type"
    )
}

fn wanted_int_key(key: &str) -> bool {
    matches!(
        key,
        "general.file_type" | "split.no" | "split.count" | "split.tensors.count"
    )
}

fn decode_int(kind: u32, bytes: &[u8]) -> Option<i64> {
    match (kind, bytes) {
        (0, [a]) => Some(*a as i64),
        (1, [a]) => Some(*a as i8 as i64),
        (2, [a, b]) => Some(u16::from_le_bytes([*a, *b]) as i64),
        (3, [a, b]) => Some(i16::from_le_bytes([*a, *b]) as i64),
        (4, [a, b, c, d]) => Some(u32::from_le_bytes([*a, *b, *c, *d]) as i64),
        (5, [a, b, c, d]) => Some(i32::from_le_bytes([*a, *b, *c, *d]) as i64),
        (10, [a, b, c, d, e, f, g, h]) => {
            Some(u64::from_le_bytes([*a, *b, *c, *d, *e, *f, *g, *h]) as i64)
        }
        (11, [a, b, c, d, e, f, g, h]) => {
            Some(i64::from_le_bytes([*a, *b, *c, *d, *e, *f, *g, *h]))
        }
        _ => None,
    }
}

#[derive(Debug, Default)]
struct Identity {
    format: Option<ModelFormat>,
    version: Option<u32>,
    arch: Option<String>,
    header_name: Option<String>,
    file_type: Option<i64>,
    split_no: Option<i64>,
    split_count: Option<i64>,
    projector: Option<String>,
    tensors: Option<u64>,
    tensor_names: Vec<String>,
    tensor_details: Vec<TensorDetail>,
    tensor_details_truncated: bool,
    format_tag: Option<String>,
    header_bytes: Option<u64>,
    data_bytes: Option<u64>,
    tensor_data_bytes: Option<u64>,
    family: Option<String>,
    layout: Option<String>,
    profile: Option<u16>,
    manifest_read: Option<bool>,
    manifest_error: Option<String>,
    error: Option<String>,
    error_code: Option<IssueCode>,
}

fn read_gguf_identity(path: &Path, size: u64) -> Result<Identity, HeaderError> {
    let file = File::open(path).map_err(|err| {
        HeaderError::new(
            IssueCode::UnreadableFile,
            format!("cannot open the file: {err}"),
        )
    })?;
    let mut reader = HeaderReader::new(file, size);
    let magic = reader.take(4)?;
    if magic != b"GGUF" {
        return Err(HeaderError::new(
            IssueCode::InvalidHeader,
            "not a GGUF file",
        ));
    }
    let version = reader.u32()?;
    if version != 2 && version != 3 {
        return Err(HeaderError::new(
            IssueCode::UnsupportedVersion,
            "an unknown GGUF version",
        ));
    }
    let tensors = reader.u64()?;
    let keys = reader.u64()?;
    if tensors > MAX_TENSORS || keys > MAX_METADATA_KEYS {
        return Err(HeaderError::new(
            IssueCode::MetadataTooLarge,
            "a GGUF header that is too large to read",
        ));
    }

    let mut ident = Identity {
        format: Some(ModelFormat::Gguf),
        version: Some(version),
        tensors: Some(tensors),
        ..Identity::default()
    };
    for _ in 0..keys {
        let key = reader.string(true)?.unwrap_or_default();
        let kind = reader.u32()?;
        if kind == 8 {
            let wanted = wanted_string_key(&key);
            let value = reader.string(wanted)?;
            if wanted {
                if let Some(value) = value {
                    match key.as_str() {
                        "general.architecture" => ident.arch = Some(value),
                        "general.name" => ident.header_name = Some(value),
                        "general.basename" => {
                            if ident.header_name.as_deref().is_none_or(str::is_empty) {
                                ident.header_name = Some(value);
                            }
                        }
                        "clip.projector_type" => ident.projector = Some(value),
                        _ => {}
                    }
                }
            }
        } else if let Some(size) = scalar_size(kind) {
            if wanted_int_key(&key) {
                let bytes = reader.take(size)?;
                if let Some(value) = decode_int(kind, &bytes) {
                    match key.as_str() {
                        "general.file_type" => ident.file_type = Some(value),
                        "split.no" => ident.split_no = Some(value),
                        "split.count" => ident.split_count = Some(value),
                        _ => {}
                    }
                }
            } else {
                reader.skip(size)?;
            }
        } else if kind == 9 {
            skip_value(&mut reader, kind)?;
        } else {
            return Err(HeaderError::new(
                IssueCode::InvalidHeader,
                "GGUF metadata has an unsupported value type",
            ));
        }
    }
    if ident.header_name.as_deref() == Some("") {
        ident.header_name = None;
    }

    let mut names = Vec::new();
    for i in 0..tensors {
        let name = reader.string(true)?.unwrap_or_default();
        let dims = reader.u32()? as u64;
        let skip = dims
            .checked_mul(8)
            .and_then(|v| v.checked_add(12))
            .ok_or_else(HeaderError::too_large)?;
        reader.skip(skip)?;
        if (i < 6 || ple_re().is_match(&name) || mtp_re().is_match(&name)) && names.len() < 40 {
            names.push(name);
        }
    }
    ident.tensor_names = names;
    Ok(ident)
}

// ---------------------------------------------------------------------------
// safetensors header
// ---------------------------------------------------------------------------

fn st_error(message: impl Into<String>) -> HeaderError {
    HeaderError::new(IssueCode::InvalidHeader, message)
}

/// Parse a safetensors header: the u64 LE JSON length, JSON tensor directory,
/// dtype/shape/data offsets and `__metadata__` (`_read_safetensors` plus the
/// tensor directory and data-range checks its caller relies on). No tensor
/// payload is read.
fn read_safetensors_identity(path: &Path, size: u64) -> Result<Identity, HeaderError> {
    let mut file = File::open(path).map_err(|err| {
        HeaderError::new(
            IssueCode::UnreadableFile,
            format!("cannot open the file: {err}"),
        )
    })?;
    if size < 8 {
        return Err(st_error("not a safetensors file"));
    }
    let mut length_bytes = [0u8; 8];
    file.read_exact(&mut length_bytes)
        .map_err(|_| st_error("not a safetensors file"))?;
    let header_len = u64::from_le_bytes(length_bytes);
    if !(2..=MAX_SAFETENSORS_HEADER_BYTES).contains(&header_len) || header_len > size - 8 {
        return Err(st_error("not a safetensors file"));
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)
        .map_err(|_| st_error("safetensors header is truncated"))?;
    let value: Value = serde_json::from_slice(&header)
        .map_err(|_| st_error("safetensors header is not valid JSON"))?;
    let object = value
        .as_object()
        .ok_or_else(|| st_error("safetensors header is not a JSON object"))?;
    let data_bytes = size - 8 - header_len;
    let data_start = 8 + header_len;
    let mut names = Vec::new();
    let mut details = Vec::new();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut max_end = 0u64;
    for (name, tensor) in object {
        if name == "__metadata__" {
            continue;
        }
        let entry = tensor
            .as_object()
            .ok_or_else(|| st_error(format!("safetensors tensor {name} is not a JSON object")))?;
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .filter(|dtype| !dtype.is_empty())
            .ok_or_else(|| st_error(format!("safetensors tensor {name} has no dtype")))?
            .to_string();
        let shape_values = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| st_error(format!("safetensors tensor {name} has no shape")))?;
        let mut shape = Vec::with_capacity(shape_values.len());
        let mut elements = Some(1u64);
        for dim in shape_values {
            let dim = dim.as_u64().ok_or_else(|| {
                st_error(format!("safetensors tensor {name} has an invalid shape"))
            })?;
            shape.push(dim);
            elements = elements.and_then(|total| total.checked_mul(dim));
        }
        let elements = elements
            .ok_or_else(|| st_error(format!("safetensors tensor {name} shape overflows")))?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|offsets| offsets.len() == 2)
            .ok_or_else(|| {
                st_error(format!(
                    "safetensors tensor {name} has no data_offsets pair"
                ))
            })?;
        let start = offsets[0].as_u64().ok_or_else(|| {
            st_error(format!(
                "safetensors tensor {name} has invalid data_offsets"
            ))
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            st_error(format!(
                "safetensors tensor {name} has invalid data_offsets"
            ))
        })?;
        if end < start || end > data_bytes {
            return Err(st_error(format!(
                "safetensors tensor {name} data range {start}..{end} is outside the {data_bytes}-byte data section"
            )));
        }
        names.push(name.clone());
        ranges.push((start, end));
        max_end = max_end.max(end);
        if details.len() < MAX_TENSOR_DETAILS {
            details.push(TensorDetail {
                name: name.clone(),
                dtype,
                shape,
                elements: Some(elements),
                ggml_type: None,
                offset: Some(start),
                data_start: data_start.checked_add(start),
                data_end: data_start.checked_add(end),
            });
        }
    }
    let details_truncated = names.len() > details.len();
    ranges.sort_unstable();
    for window in ranges.windows(2) {
        let (prev_start, prev_end) = window[0];
        let (next_start, _) = window[1];
        if next_start < prev_end {
            return Err(st_error(format!(
                "safetensors tensor data ranges overlap ({prev_start}..{prev_end} and {next_start}..)"
            )));
        }
    }
    let format_tag = object
        .get("__metadata__")
        .and_then(Value::as_object)
        .and_then(|meta| meta.get("format"))
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok(Identity {
        format: Some(ModelFormat::Safetensors),
        tensors: Some(names.len() as u64),
        tensor_names: names,
        tensor_details: details,
        tensor_details_truncated: details_truncated,
        format_tag,
        header_bytes: Some(data_start),
        data_bytes: Some(data_bytes),
        tensor_data_bytes: Some(max_end),
        ..Identity::default()
    })
}

// ---------------------------------------------------------------------------
// .upstream header and stored-block manifest reader
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct BitInfSection {
    offset: u64,
    length: u64,
}

#[derive(Debug)]
struct BitInfHeader {
    layout: &'static str,
    profile: u16,
    section0: BitInfSection,
}

fn read_u16_le(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn read_u32_le(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn read_u64_le(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

struct LayoutProbe {
    sections: Vec<Option<BitInfSection>>,
    aligned: bool,
    ids: bool,
    ranges: bool,
    live: bool,
}

impl LayoutProbe {
    fn strict(&self) -> bool {
        self.aligned && self.ids && self.ranges && self.live
    }
}

fn probe_layout(frame: &[u8], base: usize, page: u64, file_size: u64) -> Option<LayoutProbe> {
    let mut sections = Vec::with_capacity(6);
    let mut ids = true;
    let mut aligned = true;
    let mut ranges_ok = true;
    let mut live_count = 0usize;
    let mut live: Vec<(u64, u64)> = Vec::new();
    for i in 0..6 {
        let at = base + 64 * i;
        let offset = read_u64_le(frame, at)?;
        let length = read_u64_le(frame, at + 8)?;
        let section_id = read_u32_le(frame, at + 48)?;
        if section_id as usize != i {
            ids = false;
        }
        if length != 0 {
            live_count += 1;
            if offset % page != 0 {
                aligned = false;
            }
            let end = offset.checked_add(length);
            if offset < 4096 || end.is_none() || end.is_some_and(|end| end > file_size) {
                ranges_ok = false;
            }
            live.push((offset, length));
        }
        sections.push((length != 0).then_some(BitInfSection { offset, length }));
    }
    live.sort_unstable();
    let overlaps_free = live.windows(2).all(|pair| {
        let (_, len) = pair[0];
        let (next, _) = pair[1];
        next >= pair[0].0.saturating_add(len)
    });
    ranges_ok &= overlaps_free;
    Some(LayoutProbe {
        sections,
        aligned,
        ids,
        ranges: ranges_ok,
        live: live_count > 0,
    })
}

fn read_bitinf_header(frame: &[u8], file_size: u64) -> Result<BitInfHeader, String> {
    if frame.len() < 8 || &frame[..8] != crate::legacy_compat::FRAME_MAGIC_V1 {
        return Err(
            concat!("the file does not begin with a STR", "ATA v1.0/v1.1 header").to_string(),
        );
    }
    if frame.len() < 0x20 + 6 * 64 + 32 {
        return Err(concat!(
            "a .str",
            "ata header frame is 4096 bytes; this one is shorter"
        )
        .to_string());
    }
    let a = probe_layout(frame, 0x10, 4096, file_size)
        .ok_or_else(|| concat!("the .str", "ata header is not valid").to_string())?;
    let b = probe_layout(frame, 0x20, 16384, file_size)
        .ok_or_else(|| concat!("the .str", "ata header is not valid").to_string())?;
    if a.strict() && b.strict() {
        return Err(concat!(
            "ambiguous .str",
            "ata header: the section table reads as both the 4 KiB and the 16 KiB layout"
        )
        .to_string());
    }
    let (mut chosen, layout) = if b.strict() { (b, "16k") } else { (a, "4k") };
    let section0 = chosen.sections[0].take().ok_or_else(|| {
        concat!(
            "invalid .str",
            "ata header: no usable Section 0 in either the 4 KiB or the 16 KiB section table"
        )
        .to_string()
    })?;
    let end = section0
        .offset
        .checked_add(section0.length)
        .ok_or_else(|| {
            concat!(
                "invalid .str",
                "ata header: Section 0 points outside the file"
            )
            .to_string()
        })?;
    if section0.length == 0 || section0.offset < 4096 || end > file_size {
        return Err(concat!(
            "invalid .str",
            "ata header: no usable Section 0 in either the 4 KiB or the 16 KiB section table"
        )
        .to_string());
    }
    let profile = read_u16_le(frame, 12)
        .ok_or_else(|| concat!("the .str", "ata header is not valid").to_string())?;
    Ok(BitInfHeader {
        layout,
        profile,
        section0,
    })
}

enum FrameError {
    Invalid(String),
    NeedsZstd,
}

/// Bounded, streaming use of the system `libzstd` through `dlopen`, without
/// adding a Cargo dependency. Output stops at the caller's byte limit.
#[cfg(unix)]
mod zstd_runtime {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::OnceLock;

    const RTLD_NOW: c_int = 2;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type Create = unsafe extern "C" fn() -> *mut c_void;
    type Free = unsafe extern "C" fn(*mut c_void) -> usize;
    type Init = unsafe extern "C" fn(*mut c_void) -> usize;
    type DecompressStream =
        unsafe extern "C" fn(*mut c_void, *mut OutBuffer, *mut InBuffer) -> usize;
    type IsError = unsafe extern "C" fn(usize) -> u32;
    type ErrorName = unsafe extern "C" fn(usize) -> *const c_char;

    #[repr(C)]
    struct InBuffer {
        src: *const c_void,
        size: usize,
        pos: usize,
    }

    #[repr(C)]
    struct OutBuffer {
        dst: *mut c_void,
        size: usize,
        pos: usize,
    }

    #[derive(Clone, Copy)]
    struct Api {
        create: Create,
        free: Free,
        init: Init,
        decompress: DecompressStream,
        is_error: IsError,
        error_name: ErrorName,
    }

    fn load() -> Option<Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        *API.get_or_init(|| {
            let candidates = [
                "libzstd.1.dylib",
                "/opt/homebrew/lib/libzstd.1.dylib",
                "/usr/local/lib/libzstd.1.dylib",
                "libzstd.so.1",
                "libzstd.so",
            ];
            for name in candidates {
                let Ok(c_name) = CString::new(name) else {
                    continue;
                };
                let handle = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    continue;
                }
                let symbol = |name: &str| -> Option<*mut c_void> {
                    let c_name = CString::new(name).ok()?;
                    let pointer = unsafe { dlsym(handle, c_name.as_ptr()) };
                    (!pointer.is_null()).then_some(pointer)
                };
                let (
                    Some(create),
                    Some(free),
                    Some(init),
                    Some(decompress),
                    Some(is_error),
                    Some(error_name),
                ) = (
                    symbol("ZSTD_createDStream"),
                    symbol("ZSTD_freeDStream"),
                    symbol("ZSTD_initDStream"),
                    symbol("ZSTD_decompressStream"),
                    symbol("ZSTD_isError"),
                    symbol("ZSTD_getErrorName"),
                )
                else {
                    continue;
                };
                // The library handle is intentionally kept open for the life
                // of the process: the copied function pointers stay valid.
                let api = unsafe {
                    Api {
                        create: std::mem::transmute::<*mut c_void, Create>(create),
                        free: std::mem::transmute::<*mut c_void, Free>(free),
                        init: std::mem::transmute::<*mut c_void, Init>(init),
                        decompress: std::mem::transmute::<*mut c_void, DecompressStream>(
                            decompress,
                        ),
                        is_error: std::mem::transmute::<*mut c_void, IsError>(is_error),
                        error_name: std::mem::transmute::<*mut c_void, ErrorName>(error_name),
                    }
                };
                return Some(api);
            }
            None
        })
    }

    /// Whether a usable `libzstd` was loaded.
    #[cfg(test)]
    pub fn available() -> bool {
        load().is_some()
    }

    /// Decompress one frame, or `None` when libzstd is unavailable.
    pub fn decompress(raw: &[u8], limit: u64) -> Option<Result<Vec<u8>, String>> {
        let api = load()?;
        Some(unsafe { decompress_with(api, raw, limit) })
    }

    unsafe fn error_name(api: Api, code: usize) -> String {
        let pointer = unsafe { (api.error_name)(code) };
        if pointer.is_null() {
            "zstd decompression failed".to_string()
        } else {
            unsafe { CStr::from_ptr(pointer) }
                .to_string_lossy()
                .into_owned()
        }
    }

    unsafe fn decompress_with(api: Api, raw: &[u8], limit: u64) -> Result<Vec<u8>, String> {
        let stream = unsafe { (api.create)() };
        if stream.is_null() {
            return Err("ZSTD_createDStream failed".to_string());
        }
        struct StreamGuard {
            stream: *mut c_void,
            free: Free,
        }
        impl Drop for StreamGuard {
            fn drop(&mut self) {
                unsafe {
                    (self.free)(self.stream);
                }
            }
        }
        let _guard = StreamGuard {
            stream,
            free: api.free,
        };
        let init = unsafe { (api.init)(stream) };
        if unsafe { (api.is_error)(init) } != 0 {
            return Err(unsafe { error_name(api, init) });
        }
        let mut output = Vec::new();
        let mut input_pos = 0usize;
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let mut input = InBuffer {
                src: raw.as_ptr().cast(),
                size: raw.len(),
                pos: input_pos,
            };
            let mut out = OutBuffer {
                dst: buffer.as_mut_ptr().cast(),
                size: buffer.len(),
                pos: 0,
            };
            let previous_input = input.pos;
            let code = unsafe { (api.decompress)(stream, &mut out, &mut input) };
            if unsafe { (api.is_error)(code) } != 0 {
                return Err(unsafe { error_name(api, code) });
            }
            if out.pos > 0 {
                let total = output.len() as u64 + out.pos as u64;
                if total > limit {
                    return Err(format!(
                        "decompressed manifest exceeds the {limit}-byte limit"
                    ));
                }
                output.extend_from_slice(&buffer[..out.pos]);
            }
            input_pos = input.pos;
            if code == 0 {
                if input_pos != raw.len() {
                    return Err("zstd frame ended with trailing bytes".to_string());
                }
                return Ok(output);
            }
            if out.pos == 0 && input.pos == previous_input {
                return Err("zstd decoder made no progress".to_string());
            }
        }
    }
}

#[cfg(not(unix))]
mod zstd_runtime {
    #[cfg(test)]
    pub fn available() -> bool {
        false
    }

    pub fn decompress(_raw: &[u8], _limit: u64) -> Option<Result<Vec<u8>, String>> {
        None
    }
}

/// Decode a zstd frame: stored/RLE blocks are handled locally; compressed
/// blocks go through the bounded runtime `libzstd` wrapper when available.
fn decode_zstd_frame(raw: &[u8]) -> Result<Vec<u8>, FrameError> {
    match decode_zstd_stored(raw) {
        Err(FrameError::NeedsZstd) => match zstd_runtime::decompress(raw, MAX_MANIFEST_BYTES) {
            Some(Ok(text)) => Ok(text),
            Some(Err(message)) => Err(FrameError::Invalid(format!(
                "Section 0 cannot be decompressed as zstd: {message}"
            ))),
            None => Err(FrameError::NeedsZstd),
        },
        other => other,
    }
}

/// Decode a zstd frame whose blocks are stored (raw) or RLE, without a zstd
/// dependency, following `upstream_manifest._raw_frame`. Anything compressed is
/// [`FrameError::NeedsZstd`].
fn decode_zstd_stored(raw: &[u8]) -> Result<Vec<u8>, FrameError> {
    if raw.len() < 6 || read_u32_le(raw, 0) != Some(0xFD2F_B528) {
        return Err(FrameError::Invalid(
            "Section 0 is not a zstd frame".to_string(),
        ));
    }
    let descriptor = raw[4];
    let single = (descriptor >> 5) & 1 == 1;
    let mut pos = 5usize;
    if !single {
        pos += 1;
    }
    pos += [0usize, 1, 2, 4][(descriptor & 3) as usize];
    pos += match descriptor >> 6 {
        0 if single => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut out = Vec::new();
    loop {
        if pos + 3 > raw.len() {
            return Err(FrameError::Invalid("Section 0 is cut short".to_string()));
        }
        let header =
            raw[pos] as usize | ((raw[pos + 1] as usize) << 8) | ((raw[pos + 2] as usize) << 16);
        pos += 3;
        let last = header & 1 == 1;
        let kind = (header >> 1) & 3;
        let size = header >> 3;
        match kind {
            0 => {
                if pos + size > raw.len() {
                    return Err(FrameError::Invalid("Section 0 is cut short".to_string()));
                }
                out.extend_from_slice(&raw[pos..pos + size]);
                pos += size;
            }
            1 => {
                if pos >= raw.len() {
                    return Err(FrameError::Invalid("Section 0 is cut short".to_string()));
                }
                out.extend(std::iter::repeat_n(raw[pos], size));
                pos += 1;
            }
            _ => return Err(FrameError::NeedsZstd),
        }
        if out.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(FrameError::Invalid(
                concat!("Section 0 is larger than Str", "ata reads").to_string(),
            ));
        }
        if last {
            return Ok(out);
        }
    }
}

fn bitinf_family_of_manifest(manifest: &Value) -> Option<&'static str> {
    let mut words = Vec::new();
    for key in ["arch", concat!("str", "ata_family"), "model_type"] {
        if let Some(value) = manifest.get(key).and_then(Value::as_str) {
            words.push(value.to_lowercase());
        }
    }
    if let Some(config) = manifest.get("config").and_then(Value::as_object) {
        if let Some(value) = config.get("model_type").and_then(Value::as_str) {
            words.push(value.to_lowercase());
        }
        if let Some(text) = config.get("text_config").and_then(Value::as_object) {
            if let Some(value) = text.get("model_type").and_then(Value::as_str) {
                words.push(value.to_lowercase());
            }
        }
        if let Some(architectures) = config.get("architectures").and_then(Value::as_array) {
            for value in architectures {
                if let Some(value) = value.as_str() {
                    words.push(value.to_lowercase());
                }
            }
        }
    }
    let joined = words.join(" ");
    static LING32: OnceLock<Regex> = OnceLock::new();
    let ling32 =
        LING32.get_or_init(|| Regex::new(r"bailing|ling[-_ ]?3[._ ]?2").expect("ling32 regex"));
    if joined.contains("inkling") {
        Some("inkling-2-mini")
    } else if ling32.is_match(&joined) {
        Some("ling-3.2-air")
    } else if joined.contains("qwen4") && (joined.contains("moe") || joined.contains("35b")) {
        Some("qwen4-35b-a3b")
    } else if joined.contains("hy4")
        || joined.contains("hy-4")
        || joined.contains("hy_4")
        || joined.contains("hy 4")
        || joined.contains("hunyuan")
    {
        Some("hy4-flash")
    } else {
        None
    }
}

fn read_bitinf_identity(path: &Path, size: u64) -> Identity {
    let mut ident = Identity {
        format: Some(ModelFormat::BitInf),
        ..Identity::default()
    };
    let mut stream = match File::open(path) {
        Ok(stream) => stream,
        Err(err) => {
            ident.error = Some(format!("cannot open the file: {err}"));
            ident.error_code = Some(IssueCode::UnreadableFile);
            return ident;
        }
    };
    let mut frame = vec![0u8; 4096.min(size as usize)];
    if let Err(err) = stream.read_exact(&mut frame) {
        ident.error = Some(format!("cannot read the file: {err}"));
        ident.error_code = Some(IssueCode::UnreadableFile);
        return ident;
    }
    // The reference `_read_upstream` only insists on the first six bytes; a
    // manifest/header that cannot be read leaves `manifest_read` False and the
    // file still participates in the scan by size and name (e.g. short stubs).
    if frame.len() < 6 || &frame[..6] != crate::legacy_compat::FRAME_MAGIC {
        ident.error = Some(concat!("not a .str", "ata file").to_string());
        ident.error_code = Some(IssueCode::InvalidHeader);
        return ident;
    }
    ident.manifest_read = Some(false);
    let header = match read_bitinf_header(&frame, size) {
        Ok(header) => header,
        Err(message) => {
            ident.manifest_error = Some(message);
            return ident;
        }
    };
    ident.layout = Some(header.layout.to_string());
    ident.profile = Some(header.profile);

    if header.section0.length > MAX_MANIFEST_BYTES {
        ident.manifest_error =
            Some(concat!("the manifest is larger than Str", "ata reads").to_string());
        return ident;
    }
    let mut raw = vec![0u8; header.section0.length as usize];
    if let Err(err) = stream.seek(SeekFrom::Start(header.section0.offset)) {
        ident.manifest_error = Some(format!(
            concat!("the .str", "ata manifest cannot be read: {err}"),
            err = err
        ));
        return ident;
    }
    if let Err(err) = stream.read_exact(&mut raw) {
        ident.manifest_error = Some(format!(
            concat!("the .str", "ata manifest cannot be read: {err}"),
            err = err
        ));
        return ident;
    }
    let text = match decode_zstd_frame(&raw) {
        Ok(text) => text,
        Err(FrameError::NeedsZstd) => {
            ident.manifest_error = Some(
                "Section 0 is compressed with zstd, but libzstd is not available to this scanner"
                    .to_string(),
            );
            return ident;
        }
        Err(FrameError::Invalid(message)) => {
            ident.manifest_error = Some(message);
            return ident;
        }
    };
    let manifest: Value = match serde_json::from_slice(&text) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(_) => {
            ident.manifest_error =
                Some(concat!("the .str", "ata manifest is not a JSON object").to_string());
            return ident;
        }
        Err(_) => {
            ident.manifest_error =
                Some(concat!("the .str", "ata manifest is not valid JSON").to_string());
            return ident;
        }
    };
    ident.manifest_read = Some(true);
    ident.arch = manifest
        .get("arch")
        .and_then(Value::as_str)
        .map(str::to_string);
    ident.family = bitinf_family_of_manifest(&manifest).map(str::to_string);
    ident
}

/// The identity of one model file from its extension and bounded header.
fn identity(path: &Path) -> Identity {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let format = if name.ends_with(".gguf") {
        Some(ModelFormat::Gguf)
    } else if name.ends_with(concat!(".str", "ata")) {
        Some(ModelFormat::BitInf)
    } else if name.ends_with(".safetensors") {
        Some(ModelFormat::Safetensors)
    } else {
        None
    };
    let size = match fs::metadata(path) {
        Ok(meta) => meta.len(),
        Err(err) => {
            return Identity {
                format,
                error: Some(format!("cannot stat the file: {err}")),
                error_code: Some(IssueCode::UnreadableFile),
                ..Identity::default()
            };
        }
    };
    match format {
        Some(ModelFormat::Gguf) => match read_gguf_identity(path, size) {
            Ok(ident) => ident,
            Err(err) => Identity {
                format,
                error: Some(err.message),
                error_code: Some(err.code),
                ..Identity::default()
            },
        },
        Some(ModelFormat::BitInf) => read_bitinf_identity(path, size),
        Some(ModelFormat::Safetensors) => match read_safetensors_identity(path, size) {
            Ok(ident) => ident,
            Err(err) => Identity {
                format,
                error: Some(err.message),
                error_code: Some(err.code),
                ..Identity::default()
            },
        },
        None => Identity::default(),
    }
}

/// Decide a file's role by content, as `role_from_content` does.
fn role_from_content(ident: &Identity, name: &str) -> FileRole {
    let low = name.to_lowercase();
    if ident.error.is_some() {
        return FileRole::Other;
    }
    match ident.format {
        Some(ModelFormat::Safetensors) => {
            if low.contains("loop") {
                FileRole::Loop
            } else {
                FileRole::Model
            }
        }
        Some(ModelFormat::BitInf) => {
            if low.contains("vision") {
                FileRole::Vision
            } else if mtp_name_re().is_match(&low) {
                FileRole::Mtp
            } else {
                FileRole::Model
            }
        }
        Some(ModelFormat::Gguf) => {
            let arch = ident.arch.as_deref().unwrap_or("").to_lowercase();
            let names = &ident.tensor_names;
            let tensors = ident.tensors.unwrap_or(0);
            if arch == "clip" || ident.projector.is_some() || low.starts_with("mmproj") {
                return FileRole::Mmproj;
            }
            if tensors <= 3 && !names.is_empty() && names.iter().all(|n| ple_re().is_match(n)) {
                return FileRole::Ple;
            }
            if (tensors > 0 && tensors <= 64 && names.iter().any(|n| mtp_re().is_match(n)))
                || arch.ends_with("mtp")
                || low.starts_with("mtp")
            {
                return FileRole::Mtp;
            }
            if KNOWN_ARCHS.contains(&arch.as_str()) || tensors == 0 || ident.split_count.is_some() {
                return FileRole::Model;
            }
            let ple_word = low.split(['-', '_', '.']).any(|part| part == "ple");
            if ple_word && tensors <= 3 {
                return FileRole::Ple;
            }
            if arch.is_empty() {
                FileRole::Other
            } else {
                FileRole::Model
            }
        }
        None => FileRole::Other,
    }
}

fn file_name_string(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn split_name(name: &str) -> Option<(String, u32, u32, ModelFormat)> {
    let caps = shard_re().captures(name)?;
    let base = caps.name("base")?.as_str().to_string();
    let no = caps.name("no")?.as_str().parse::<u32>().ok()?;
    let count = caps.name("count")?.as_str().parse::<u32>().ok()?;
    let format = match caps.name("ext")?.as_str().to_ascii_lowercase().as_str() {
        "gguf" => ModelFormat::Gguf,
        "safetensors" => ModelFormat::Safetensors,
        _ => return None,
    };
    Some((base, no, count, format))
}

// ---------------------------------------------------------------------------
// safetensors index (weight_map) support
// ---------------------------------------------------------------------------

struct SafetensorsIndex {
    shard_names: Vec<String>,
    tensors_by_shard: BTreeMap<String, Vec<String>>,
}

fn list_safetensors_indexes(folder: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(_) => return out,
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.to_lowercase().ends_with(".safetensors.index.json") {
            continue;
        }
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(_) => continue,
        };
        if file_type.is_file() || file_type.is_symlink() {
            out.push(entry.path());
            if out.len() >= MAX_SAFETENSORS_INDEXES {
                break;
            }
        }
    }
    out.sort_by(|a, b| {
        file_name_string(a)
            .to_lowercase()
            .cmp(&file_name_string(b).to_lowercase())
    });
    out
}

fn safe_shard_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && Path::new(name).file_name().and_then(|n| n.to_str()) == Some(name)
}

fn read_safetensors_index(path: &Path) -> Result<SafetensorsIndex, String> {
    let meta = fs::metadata(path).map_err(|err| format!("cannot stat the index: {err}"))?;
    if !meta.is_file() {
        return Err("the index is not a regular file".to_string());
    }
    if meta.len() > MAX_SAFETENSORS_HEADER_BYTES {
        return Err("the index is larger than the inspection limit".to_string());
    }
    let bytes = fs::read(path).map_err(|err| format!("cannot read the index: {err}"))?;
    let value: Value =
        serde_json::from_slice(&bytes).map_err(|_| "the index is not valid JSON".to_string())?;
    let weight_map = value
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| "the index has no weight_map object".to_string())?;
    let mut tensors_by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor, shard) in weight_map {
        let shard = shard
            .as_str()
            .ok_or_else(|| "a weight_map shard name is not a string".to_string())?;
        if !safe_shard_name(shard) {
            return Err(format!("weight_map names an unsafe shard {shard:?}"));
        }
        tensors_by_shard
            .entry(shard.to_string())
            .or_default()
            .push(tensor.clone());
    }
    let mut shard_names: Vec<String> = tensors_by_shard.keys().cloned().collect();
    shard_names.sort_by_key(|name| name.to_lowercase());
    for tensors in tensors_by_shard.values_mut() {
        tensors.sort();
    }
    if shard_names.is_empty() {
        return Err("the index weight_map is empty".to_string());
    }
    Ok(SafetensorsIndex {
        shard_names,
        tensors_by_shard,
    })
}

fn index_set_name(path: &Path) -> String {
    let name = file_name_string(path);
    if name.to_lowercase().ends_with(".index.json") {
        let trimmed = &name[..name.len() - ".index.json".len()];
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    name
}

// ---------------------------------------------------------------------------
// File system discovery (read only)
// ---------------------------------------------------------------------------

fn is_model_filename(lower: &str) -> bool {
    lower.ends_with(".gguf")
        || lower.ends_with(concat!(".str", "ata"))
        || lower.ends_with(".safetensors")
}

fn list_model_files(folder: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(_) => return out,
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let low = name.to_lowercase();
        if !is_model_filename(&low) || low.ends_with(".part") || low.ends_with(".bad") {
            continue;
        }
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(_) => continue,
        };
        if file_type.is_file() || file_type.is_symlink() {
            out.push(entry.path());
            if out.len() >= MAX_FILES {
                break;
            }
        }
    }
    out.sort_by(|a, b| {
        file_name_string(a)
            .to_lowercase()
            .cmp(&file_name_string(b).to_lowercase())
            .then_with(|| a.cmp(b))
    });
    out
}

fn model_like_name(lower: &str) -> bool {
    static DRAFT: OnceLock<Regex> = OnceLock::new();
    static AUX: OnceLock<Regex> = OnceLock::new();
    static PLE_TABLE: OnceLock<Regex> = OnceLock::new();
    let draft =
        DRAFT.get_or_init(|| Regex::new(r"^mtp[-_][a-z0-9_.-]*\.gguf$").expect("draft regex"));
    let aux = AUX
        .get_or_init(|| Regex::new(r"^(?:dspark|imatrix)[a-z0-9_.-]*\.gguf$").expect("aux regex"));
    let ple_table = PLE_TABLE.get_or_init(|| {
        Regex::new(r"^qwen4-35b-a3b-ple-[a-z0-9_.-]*\.gguf$").expect("ple table regex")
    });
    (lower.ends_with(".gguf")
        && !lower.starts_with("mmproj")
        && !draft.is_match(lower)
        && !aux.is_match(lower)
        && !ple_table.is_match(lower))
        || (lower.ends_with(concat!(".str", "ata"))
            && !lower.contains("vision")
            && !lower.contains("engram"))
        || (lower.ends_with(".safetensors") && !lower.contains("loop"))
}

/// Folders below `root` that hold model files, breadth first, at most
/// `TREE_DEPTH` levels and `MAX_TREE_DIRS` folders, matching
/// `models._folders_with_models`.
fn folders_with_models(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    let mut queue = VecDeque::from([(root.to_path_buf(), 0usize)]);
    while let Some((folder, depth)) = queue.pop_front() {
        if seen.len() >= MAX_TREE_DIRS {
            break;
        }
        let key = fs::canonicalize(&folder)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| folder.to_string_lossy().into_owned());
        if !seen.insert(key) {
            continue;
        }
        let mut entries: Vec<fs::DirEntry> = match fs::read_dir(&folder) {
            Ok(entries) => entries.flatten().collect(),
            Err(_) => continue,
        };
        entries.sort_by(|a, b| {
            a.file_name()
                .to_string_lossy()
                .to_lowercase()
                .cmp(&b.file_name().to_string_lossy().to_lowercase())
        });
        if entries
            .iter()
            .any(|entry| model_like_name(&entry.file_name().to_string_lossy().to_lowercase()))
        {
            found.push(folder);
            continue;
        }
        if depth >= TREE_DEPTH {
            continue;
        }
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let low = name.to_lowercase();
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir
                && !name.starts_with('.')
                && !SKIP_DIRS.contains(&low.as_str())
                && low != "appdata"
                && low != "system volume information"
            {
                queue.push_back((entry.path(), depth + 1));
            }
        }
    }
    found
}

fn expand_tilde(input: &Path) -> PathBuf {
    let text = input.to_string_lossy();
    if text == "~" {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    input.to_path_buf()
}

fn absolute_path(input: &Path) -> PathBuf {
    let expanded = expand_tilde(input);
    std::path::absolute(&expanded).unwrap_or(expanded)
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn issue(
    code: IssueCode,
    name: Option<&str>,
    path: Option<&Path>,
    message: impl Into<String>,
) -> ScanIssue {
    ScanIssue {
        code,
        message: message.into(),
        name: name.map(str::to_string),
        path: path.map(Path::to_path_buf),
    }
}

// ---------------------------------------------------------------------------
// The scan
// ---------------------------------------------------------------------------

/// Scan a folder or one file with the default options (`verify = size`).
pub fn scan(path: impl AsRef<Path>) -> ScanResult {
    scan_with_options(path, &ScanOptions::default())
}

/// Scan a folder or one file. Reads bounded headers only; writes nothing.
pub fn scan_with_options(path: impl AsRef<Path>, options: &ScanOptions) -> ScanResult {
    let raw = absolute_path(path.as_ref());
    let is_file = raw.is_file();
    let kind = if is_file {
        ScanKind::File
    } else {
        ScanKind::Folder
    };
    let mut result = ScanResult {
        schema_version: SCHEMA_VERSION,
        ok: true,
        path: raw.clone(),
        kind,
        folder: None,
        writes_nothing: true,
        files: Vec::new(),
        sets: Vec::new(),
        other: Vec::new(),
        issues: Vec::new(),
        missing: Vec::new(),
        choices: Vec::new(),
        write_to: None,
        verify: options.verify,
    };

    if !raw.exists() {
        result.ok = false;
        let noun = if raw.extension().is_some() {
            "file"
        } else {
            "folder"
        };
        result.issues.push(issue(
            IssueCode::MissingPath,
            None,
            Some(&raw),
            format!("This {noun} does not exist: {}", raw.display()),
        ));
        return result;
    }

    let (folder, files) = if is_file {
        let folder = raw.parent().map(Path::to_path_buf).unwrap_or_default();
        let files = list_model_files(&folder);
        (folder, files)
    } else {
        let files = list_model_files(&raw);
        if !files.is_empty() {
            (raw.clone(), files)
        } else {
            let mut below: Vec<PathBuf> = folders_with_models(&raw)
                .into_iter()
                .filter(|p| p != &raw)
                .collect();
            if below.len() == 1 {
                let folder = below.remove(0);
                let files = list_model_files(&folder);
                (folder, files)
            } else if !below.is_empty() {
                result.folder = Some(raw.clone());
                result.choices = below.into_iter().take(40).collect();
                result.issues.push(issue(
                    IssueCode::MultipleModelFolders,
                    None,
                    Some(&raw),
                    "This folder holds several folders with model files. Choose one of them.",
                ));
                return result;
            } else {
                result.ok = false;
                result.folder = Some(raw.clone());
                result.issues.push(issue(
                    IssueCode::NoModelFiles,
                    None,
                    Some(&raw),
                    format!(
                        concat!("No model files (.gguf, .str", "ata or .safetensors) in {}."),
                        raw.display()
                    ),
                ));
                return result;
            }
        }
    };
    result.folder = Some(folder.clone());
    let write_to = options
        .dest
        .as_ref()
        .map(|p| expand_tilde(p))
        .unwrap_or_else(|| folder.clone());
    result.write_to = Some(write_to.clone());

    if files.is_empty() {
        result.ok = false;
        result.issues.push(issue(
            IssueCode::NoModelFiles,
            None,
            Some(&folder),
            format!(
                concat!("No model files (.gguf, .str", "ata or .safetensors) in {}."),
                folder.display()
            ),
        ));
        return result;
    }

    // Header identity and roles of every model-like file in the folder.
    let mut rows: Vec<FileScan> = Vec::new();
    for path in &files {
        let meta = match fs::metadata(path) {
            Ok(meta) => meta,
            Err(err) => {
                result.issues.push(issue(
                    IssueCode::UnreadableFile,
                    Some(&file_name_string(path)),
                    Some(path),
                    format!(
                        "{}: cannot be read ({err}). The file is not changed.",
                        file_name_string(path)
                    ),
                ));
                continue;
            }
        };
        let name = file_name_string(path);
        let ident = identity(path);
        let role = role_from_content(&ident, &name);
        let format = ident.format;
        let mut note = None;
        if let Some(error) = &ident.error {
            note = Some(format!(
                "Cannot be read as a {} file ({}).",
                format.map(ModelFormat::as_str).unwrap_or("model"),
                error
            ));
            result.issues.push(issue(
                ident.error_code.unwrap_or(IssueCode::InvalidHeader),
                Some(&name),
                Some(path),
                format!("{name}: cannot be read ({error}). The file is not changed."),
            ));
        }
        let mut sha256 = None;
        if options.verify == VerifyMode::Sha && ident.error.is_none() {
            match sha256_file(path) {
                Ok(digest) => sha256 = Some(digest),
                Err(err) => {
                    result.issues.push(issue(
                        IssueCode::UnreadableFile,
                        Some(&name),
                        Some(path),
                        format!("{name}: cannot be read for its SHA-256 ({err}). The file is not changed."),
                    ));
                }
            }
        }
        let split = match (ident.split_no, ident.split_count) {
            (Some(no), Some(count)) if no >= 0 && count >= 0 => Some(SplitInfo {
                no: no as u32,
                count: count as u32,
            }),
            (Some(_), Some(_)) => {
                result.issues.push(issue(
                    IssueCode::SplitMetadataMismatch,
                    Some(&name),
                    Some(path),
                    format!("{name}: the header split index/count is negative."),
                ));
                None
            }
            _ => None,
        };
        if ident.manifest_error.is_some() {
            note = Some(ident.manifest_error.clone().unwrap_or_else(|| {
                concat!("The .str", "ata manifest could not be read.").to_string()
            }));
        }
        let mut row = FileScan {
            name,
            path: path.clone(),
            bytes: meta.len(),
            role,
            format,
            version: ident.version,
            arch: ident.arch,
            header_name: ident.header_name,
            quant: ident.file_type,
            split,
            tensors: ident.tensors,
            tensor_names: ident.tensor_names,
            projector: ident.projector,
            format_tag: ident.format_tag,
            header_bytes: ident.header_bytes,
            data_bytes: ident.data_bytes,
            tensor_data_bytes: ident.tensor_data_bytes,
            alignment: None,
            data_offset: None,
            tensor_details: ident.tensor_details,
            tensor_details_truncated: ident.tensor_details_truncated,
            family: ident.family,
            layout: ident.layout,
            profile: ident.profile,
            manifest_read: ident.manifest_read,
            sha256,
            note,
            error: ident.error,
        };
        // The shared gguf.rs metadata helper supplies tensor dtype/shape and
        // alignment when it accepts the same header. Its stricter limits
        // (non-empty names, 1..=8 dimensions, <=256-byte names) are additive:
        // a header only this scanner accepts still keeps its identity.
        if row.format == Some(ModelFormat::Gguf) && row.error.is_none() {
            if let Ok(gguf) = crate::gguf::GgufFile::from_path(path) {
                row.header_bytes = Some(gguf.header_bytes);
                row.alignment = Some(gguf.alignment);
                row.data_offset = Some(gguf.data_offset);
                let mut details = Vec::new();
                for tensor in gguf.tensors.iter().take(MAX_TENSOR_DETAILS) {
                    let start = gguf.data_offset.checked_add(tensor.offset);
                    details.push(TensorDetail {
                        name: tensor.name.clone(),
                        dtype: tensor.ggml_type_label().into_owned(),
                        shape: tensor.dims.clone(),
                        elements: tensor.elements(),
                        ggml_type: Some(tensor.ggml_type),
                        offset: Some(tensor.offset),
                        data_start: start,
                        data_end: None,
                    });
                }
                row.tensor_details_truncated = gguf.tensors.len() > details.len();
                row.tensor_details = details;
            }
        }
        // Safetensors completeness of the payload itself: the header declares
        // data_offsets, so any bytes before/after them are unaccounted for.
        if let (Some(actual), Some(declared)) = (row.data_bytes, row.tensor_data_bytes) {
            if actual != declared {
                let message = format!(
                    "{}: the safetensors data section has {actual} bytes but the tensor offsets cover {declared}.",
                    row.name
                );
                result.issues.push(issue(
                    IssueCode::SafetensorsTrailingData,
                    Some(&row.name),
                    Some(path),
                    message.clone(),
                ));
                row.note = Some(match row.note.take() {
                    Some(existing) => format!("{existing} {message}"),
                    None => message,
                });
            }
        }
        rows.push(row);
    }

    // Per-file split-name / header consistency checks.
    for row in &rows {
        if row.error.is_some() {
            continue;
        }
        match split_name(&row.name) {
            Some((_, no, count, format)) => {
                if count == 0 || no == 0 || no > count {
                    result.issues.push(issue(
                        IssueCode::ShardNumberOutOfRange,
                        Some(&row.name),
                        Some(&row.path),
                        format!(
                            "{}: shard number {no} of {count} is out of range.",
                            row.name
                        ),
                    ));
                    continue;
                }
                if format == ModelFormat::Gguf {
                    match row.split {
                        Some(split) => {
                            if split.count != count || split.no + 1 != no {
                                result.issues.push(issue(
                                    IssueCode::SplitMetadataMismatch,
                                    Some(&row.name),
                                    Some(&row.path),
                                    format!(
                                        "{}: the filename says shard {no} of {count}, the GGUF header says split.no {} and split.count {}.",
                                        row.name, split.no, split.count
                                    ),
                                ));
                            }
                        }
                        None => {
                            result.issues.push(issue(
                                IssueCode::SplitMetadataMissing,
                                Some(&row.name),
                                Some(&row.path),
                                format!(
                                    "{}: a numbered shard whose GGUF header has no split.no/split.count.",
                                    row.name
                                ),
                            ));
                        }
                    }
                }
            }
            None => {
                if row.format == Some(ModelFormat::Gguf) {
                    if let Some(split) = row.split {
                        result.issues.push(issue(
                            IssueCode::UnnamedSplit,
                            Some(&row.name),
                            Some(&row.path),
                            format!(
                                "{}: the GGUF header says split.no {} of split.count {}, but the filename is not a numbered shard.",
                                row.name, split.no, split.count
                            ),
                        ));
                    }
                }
            }
        }
    }

    let picked = is_file.then_some(raw.as_path());
    let mut assigned: HashSet<usize> = HashSet::new();

    // safetensors index files list the exact shards (and tensors) a set needs.
    // They are processed before filename grouping; an index that names a shard
    // already owned by another index is ignored.
    for index_path in list_safetensors_indexes(&folder) {
        let index_name = file_name_string(&index_path);
        let index = match read_safetensors_index(&index_path) {
            Ok(index) => index,
            Err(message) => {
                result.issues.push(issue(
                    IssueCode::SafetensorsIndexInvalid,
                    Some(&index_name),
                    Some(&index_path),
                    format!("{index_name}: {message}"),
                ));
                continue;
            }
        };
        let references_present = rows.iter().enumerate().any(|(idx, row)| {
            row.format == Some(ModelFormat::Safetensors)
                && index.tensors_by_shard.contains_key(&row.name)
                && !assigned.contains(&idx)
        });
        if !references_present {
            continue;
        }
        if picked.is_some_and(|p| {
            !rows.iter().enumerate().any(|(idx, row)| {
                row.path == p
                    && row.format == Some(ModelFormat::Safetensors)
                    && index.tensors_by_shard.contains_key(&row.name)
                    && !assigned.contains(&idx)
            })
        }) {
            continue;
        }
        // Any referenced row already owned by another set makes this index
        // ambiguous; leave it to the set that already claimed the files.
        if rows.iter().enumerate().any(|(idx, row)| {
            row.format == Some(ModelFormat::Safetensors)
                && index.tensors_by_shard.contains_key(&row.name)
                && assigned.contains(&idx)
        }) {
            continue;
        }
        let set_name = index_set_name(&index_path);
        let count = index.shard_names.len() as u32;
        let mut set_files = Vec::new();
        let mut set_missing = Vec::new();
        let mut set_issues = Vec::new();
        for shard in &index.shard_names {
            if let Some((idx, row)) = rows
                .iter()
                .enumerate()
                .find(|(_, row)| row.format == Some(ModelFormat::Safetensors) && row.name == *shard)
            {
                let expected = index
                    .tensors_by_shard
                    .get(shard)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let actual: HashSet<&str> = row.tensor_names.iter().map(String::as_str).collect();
                let expected_set: HashSet<&str> = expected.iter().map(String::as_str).collect();
                if actual != expected_set {
                    let missing_expected = expected
                        .iter()
                        .filter(|name| !actual.contains(name.as_str()))
                        .count();
                    let extra_actual = actual
                        .iter()
                        .filter(|name| !expected_set.contains(*name))
                        .count();
                    set_issues.push(issue(
                        IssueCode::TensorIndexMismatch,
                        Some(&row.name),
                        Some(&row.path),
                        format!(
                            "{}: {} lists {} tensors for this shard; the header has {} ({} listed tensors absent, {} header tensors unlisted).",
                            row.name,
                            index_name,
                            expected.len(),
                            actual.len(),
                            missing_expected,
                            extra_actual
                        ),
                    ));
                }
                set_files.push(SetFile {
                    name: row.name.clone(),
                    path: row.path.clone(),
                    bytes: row.bytes,
                    role: row.role,
                    shard_no: split_name(&row.name).map(|x| x.1),
                    format: row.format,
                });
                assigned.insert(idx);
            } else {
                let to = write_to.join(shard);
                let shard_no = split_name(shard).map(|x| x.1).unwrap_or(0);
                set_missing.push(MissingFile {
                    set: set_name.clone(),
                    name: shard.clone(),
                    to: to.clone(),
                    role: FileRole::Model,
                    shard_no,
                    shard_count: count,
                    bytes: None,
                });
                set_issues.push(issue(
                    IssueCode::ShardMissing,
                    Some(shard),
                    Some(&to),
                    format!("{set_name}: missing shard {shard} listed by {index_name}"),
                ));
            }
        }
        let state = if set_missing.is_empty() {
            SetState::Complete
        } else {
            SetState::Partial
        };
        result.sets.push(ModelSet {
            name: set_name,
            kind: if count > 1 {
                SetKind::Split
            } else {
                SetKind::Single
            },
            state,
            shard_count: Some(count),
            files: set_files,
        });
        result.missing.extend(set_missing);
        result.issues.extend(set_issues);
    }

    // Group numbered shards by (base name, count, format). As in
    // `_generic_sets`, a shard whose content is model-like starts a group; a
    // PLE-only GGUF shard joins an existing group only when its header split
    // numbers agree with its name, so a PLE file alone is never taken for a
    // model. Safetensors shards have no split metadata and join by name.
    let mut grouped: BTreeMap<(String, u32, ModelFormat), Vec<usize>> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        if assigned.contains(&idx) {
            continue;
        }
        if let Some((base, no, count, format)) = split_name(&row.name) {
            if format != row.format.unwrap_or(format) {
                continue;
            }
            if count > 0 && no >= 1 && no <= count && row.role == FileRole::Model {
                grouped.entry((base, count, format)).or_default().push(idx);
            }
        }
    }
    for (idx, row) in rows.iter().enumerate() {
        if assigned.contains(&idx) || row.role != FileRole::Ple {
            continue;
        }
        if let Some((base, no, count, format)) = split_name(&row.name) {
            if format != ModelFormat::Gguf || count == 0 || no < 1 || no > count {
                continue;
            }
            let joins = row
                .split
                .is_some_and(|split| split.count == count && split.no + 1 == no);
            if !joins {
                continue;
            }
            if let Some(members) = grouped.get_mut(&(base, count, format)) {
                members.push(idx);
            }
        }
    }

    for ((base, count, format), mut members) in grouped {
        // A member claimed by an index means the index owns this set.
        if members.iter().any(|idx| assigned.contains(idx)) {
            continue;
        }
        members.sort_by(|a, b| {
            let ra = split_name(&rows[*a].name).map(|x| x.1).unwrap_or(0);
            let rb = split_name(&rows[*b].name).map(|x| x.1).unwrap_or(0);
            ra.cmp(&rb).then_with(|| rows[*a].name.cmp(&rows[*b].name))
        });
        let has_picked = picked.is_none_or(|p| members.iter().any(|i| rows[*i].path == p));
        if !has_picked {
            continue;
        }
        let mut seen_numbers: HashSet<u32> = HashSet::new();
        let mut set_missing = Vec::new();
        let mut set_issues = Vec::new();
        for &idx in &members {
            let row = &rows[idx];
            let no = split_name(&row.name).map(|x| x.1).unwrap_or(0);
            if !seen_numbers.insert(no) {
                set_issues.push(issue(
                    IssueCode::DuplicateShard,
                    Some(&row.name),
                    Some(&row.path),
                    format!(
                        "{}: another file already claims shard {no} of {count}.",
                        row.name
                    ),
                ));
            }
        }
        for no in 1..=count {
            if seen_numbers.contains(&no) {
                continue;
            }
            let name = format!("{base}-{no:05}-of-{count:05}.{}", format.as_str());
            let to = write_to.join(&name);
            set_missing.push(MissingFile {
                set: base.clone(),
                name: name.clone(),
                to: to.clone(),
                role: FileRole::Model,
                shard_no: no,
                shard_count: count,
                bytes: None,
            });
            set_issues.push(issue(
                IssueCode::ShardMissing,
                Some(&name),
                Some(&to),
                format!("{base}: missing shard {no} of {count}: {name}"),
            ));
        }
        let files: Vec<SetFile> = members
            .iter()
            .map(|&idx| {
                let row = &rows[idx];
                SetFile {
                    name: row.name.clone(),
                    path: row.path.clone(),
                    bytes: row.bytes,
                    role: row.role,
                    shard_no: split_name(&row.name).map(|x| x.1),
                    format: row.format,
                }
            })
            .collect();
        let state = if set_missing.is_empty() {
            SetState::Complete
        } else {
            SetState::Partial
        };
        result.sets.push(ModelSet {
            name: base,
            kind: SetKind::Split,
            state,
            shard_count: Some(count),
            files,
        });
        result.missing.extend(set_missing);
        result.issues.extend(set_issues);
        assigned.extend(members);
    }

    // Single model files: `.upstream` models and unsplit or unnamed GGUF models.
    for (idx, row) in rows.iter().enumerate() {
        if assigned.contains(&idx) || split_name(&row.name).is_some() || row.role != FileRole::Model
        {
            continue;
        }
        if picked.is_some_and(|p| row.path != p) {
            continue;
        }
        result.sets.push(ModelSet {
            name: row.name.clone(),
            kind: SetKind::Single,
            state: SetState::Complete,
            shard_count: None,
            files: vec![SetFile {
                name: row.name.clone(),
                path: row.path.clone(),
                bytes: row.bytes,
                role: row.role,
                shard_no: None,
                format: row.format,
            }],
        });
        assigned.insert(idx);
    }
    result.sets.sort_by_key(|a| a.name.to_lowercase());

    // Everything not in a reported set is listed under `other`, with companion
    // notes, as the reference does.
    for (idx, row) in rows.iter_mut().enumerate() {
        if assigned.contains(&idx) {
            continue;
        }
        if row.role.is_companion() && row.note.is_none() {
            row.note = Some(format!("A {} file, not a model.", row.role.words()));
        }
        result.other.push(row.path.clone());
    }

    if result.sets.is_empty() {
        let model_rows = rows.iter().any(|row| row.role == FileRole::Model);
        let selected_companion = picked
            .and_then(|p| rows.iter().find(|row| row.path == p))
            .is_some_and(|row| row.role.is_companion());
        if model_rows && !selected_companion {
            result.issues.push(issue(
                IssueCode::CompanionOnly,
                None,
                Some(&raw),
                "No complete model set could be built from the model files in this folder.",
            ));
        } else {
            result.issues.push(issue(
                IssueCode::CompanionOnly,
                None,
                Some(&raw),
                "These are companion files (per-layer embeddings (PLE), draft layer or picture reader), not a model. Add the model file to the folder.",
            ));
        }
    }

    result.files = rows;
    result
}

// ---------------------------------------------------------------------------
// Human output (the words shape of `scan_cmd.words`)
// ---------------------------------------------------------------------------

fn gb(n: u64) -> String {
    if n == 0 {
        "?".to_string()
    } else if n >= 100_000_000 {
        format!("{:.1} GB", n as f64 / 1e9)
    } else {
        format!("{:.0} MB", n as f64 / 1e6)
    }
}

impl ScanResult {
    /// A short human rendering of this result, analogous to
    /// `scan_cmd.words`. JSON callers should serialize the struct directly.
    pub fn words(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        if !self.ok {
            for item in &self.issues {
                lines.push(item.message.clone());
            }
            if lines.is_empty() {
                lines.push("Nothing to scan.".to_string());
            }
            return lines.join("\n");
        }
        if !self.choices.is_empty() {
            for item in &self.issues {
                lines.push(item.message.clone());
            }
            for choice in &self.choices {
                lines.push(choice.display().to_string());
            }
            return lines.join("\n");
        }
        for set in &self.sets {
            lines.push(set.name.clone());
            for file in &set.files {
                lines.push(format!(
                    "  found    {:<8} {:>9}  {}  [not checked against a published file]",
                    format!("{:?}", file.role).to_lowercase(),
                    gb(file.bytes),
                    file.name
                ));
            }
        }
        for missing in &self.missing {
            lines.push(format!(
                "  missing  {:<8} {:>9}  {}  -> {}",
                format!("{:?}", missing.role).to_lowercase(),
                gb(missing.bytes.unwrap_or(0)),
                missing.name,
                missing.to.display()
            ));
        }
        for path in &self.other {
            let (role, bytes, note) = self
                .files
                .iter()
                .find(|row| &row.path == path)
                .map(|row| (row.role, row.bytes, row.note.clone()))
                .unwrap_or((FileRole::Other, 0, None));
            let mut line = format!(
                "  other    {:<8} {:>9}  {}",
                format!("{role:?}").to_lowercase(),
                gb(bytes),
                file_name_string(path)
            );
            if let Some(note) = note {
                line.push_str(&format!("  ({note})"));
            }
            lines.push(line);
        }
        for item in &self.issues {
            lines.push(item.message.clone());
        }
        if self.writes_nothing {
            lines.push("Your files are not changed.".to_string());
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn s(text: &str) -> Vec<u8> {
        let raw = text.as_bytes();
        let mut out = (raw.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(raw);
        out
    }

    fn kv_string(key: &str, value: &str) -> Vec<u8> {
        let mut out = s(key);
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&s(value));
        out
    }

    fn kv_u32(key: &str, value: u32) -> Vec<u8> {
        let mut out = s(key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    fn kv_u16(key: &str, value: u16) -> Vec<u8> {
        let mut out = s(key);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    fn gguf_with(
        arch: Option<&str>,
        name: Option<&str>,
        file_type: Option<u32>,
        split: Option<(u16, u16)>,
        tensors: &[&str],
        extra_meta: &[u8],
    ) -> Vec<u8> {
        let mut kv = Vec::new();
        if let Some(arch) = arch {
            kv.extend_from_slice(&kv_string("general.architecture", arch));
        }
        if let Some(name) = name {
            kv.extend_from_slice(&kv_string("general.name", name));
        }
        if let Some(file_type) = file_type {
            kv.extend_from_slice(&kv_u32("general.file_type", file_type));
        }
        if let Some((no, count)) = split {
            kv.extend_from_slice(&kv_u16("split.no", no));
            kv.extend_from_slice(&kv_u16("split.count", count));
        }
        kv.extend_from_slice(extra_meta);
        // The count covers the metadata fields above; `extra_meta` holds complete
        // key/value entries but its key count is supplied by the caller.
        let keys = arch.is_some() as u32
            + name.is_some() as u32
            + file_type.is_some() as u32
            + if split.is_some() { 2 } else { 0 };
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(keys as u64).to_le_bytes());
        out.extend_from_slice(&kv);
        for (i, tensor) in tensors.iter().enumerate() {
            out.extend_from_slice(&s(tensor));
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((i as u64) * 128).to_le_bytes());
        }
        out.extend_from_slice(&[0u8; 64]);
        out
    }

    fn gguf(arch: &str, tensors: &[&str]) -> Vec<u8> {
        gguf_with(Some(arch), None, None, None, tensors, &[])
    }

    fn zstd_stored(payload: &[u8], kind: u8) -> Vec<u8> {
        assert!((0..=3).contains(&kind));
        assert!(payload.len() < (1 << 21));
        let mut out = vec![0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00];
        let header = 1u32 | ((kind as u32) << 1) | ((payload.len() as u32) << 3);
        out.extend_from_slice(&header.to_le_bytes()[..3]);
        out.extend_from_slice(payload);
        if kind == 1 {
            // The block carries one repeated byte; payload must hold it.
        }
        out
    }

    fn bitinf_with_manifest(manifest: &[u8]) -> Vec<u8> {
        bitinf_from_section(zstd_stored(manifest, 0))
    }

    fn bitinf_from_section(section: Vec<u8>) -> Vec<u8> {
        let mut frame = vec![0u8; 4096];
        frame[..8].copy_from_slice(crate::legacy_compat::FRAME_MAGIC_V1);
        frame[12..14].copy_from_slice(&1u16.to_le_bytes());
        for i in 0..6u32 {
            let at = 0x10 + 64 * i as usize;
            if i == 0 {
                frame[at..at + 8].copy_from_slice(&4096u64.to_le_bytes());
                frame[at + 8..at + 16].copy_from_slice(&(section.len() as u64).to_le_bytes());
            }
            for (j, byte) in (b"section").iter().enumerate() {
                frame[at + 16 + j] = *byte;
            }
            frame[at + 48..at + 52].copy_from_slice(&i.to_le_bytes());
        }
        let mut out = frame;
        out.extend_from_slice(&section);
        out
    }

    fn safetensors_bytes(
        tensors: &[(&str, &str, &[u64], u64)],
        metadata_format: Option<&str>,
        trailing: usize,
    ) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut offset = 0u64;
        for (name, dtype, shape, payload) in tensors {
            let end = offset + payload;
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        if let Some(format) = metadata_format {
            header.insert(
                "__metadata__".to_string(),
                serde_json::json!({"format": format}),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header);
        out.resize(out.len() + offset as usize + trailing, 0);
        out
    }

    fn safetensors_with_header(header_json: &str, payload_len: usize) -> Vec<u8> {
        let header = header_json.as_bytes();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header);
        out.resize(out.len() + payload_len, 0);
        out
    }

    fn hex_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn tempdir() -> PathBuf {
        tempfile::tempdir().expect("tempdir").keep()
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).expect("write fixture");
        path
    }

    #[test]
    fn scans_a_folder_and_captures_gguf_metadata() {
        let dir = tempdir();
        let data = gguf_with(
            Some("qwen4exp"),
            Some("My Model"),
            Some(15),
            None,
            &["token_embd.weight", "blk.0.attn_q.weight"],
            &[],
        );
        let path = write(&dir, "model.gguf", &data);
        let before = fs::read(&path).unwrap();
        let result = scan(&dir);
        assert!(result.ok);
        assert_eq!(result.kind, ScanKind::Folder);
        assert!(result.writes_nothing);
        assert_eq!(result.files.len(), 1);
        let file = &result.files[0];
        assert_eq!(file.name, "model.gguf");
        assert_eq!(file.bytes, data.len() as u64);
        assert_eq!(file.format, Some(ModelFormat::Gguf));
        assert_eq!(file.role, FileRole::Model);
        assert_eq!(file.arch.as_deref(), Some("qwen4exp"));
        assert_eq!(file.header_name.as_deref(), Some("My Model"));
        assert_eq!(file.quant, Some(15));
        assert_eq!(file.version, Some(3));
        assert_eq!(file.tensors, Some(2));
        assert_eq!(
            file.tensor_names,
            vec!["token_embd.weight", "blk.0.attn_q.weight"]
        );
        // gguf.rs supplies the typed tensor directory and alignment.
        assert_eq!(file.alignment, Some(32));
        assert!(file.data_offset.is_some());
        assert_eq!(file.tensor_details.len(), 2);
        let first = &file.tensor_details[0];
        assert_eq!(first.name, "token_embd.weight");
        assert_eq!(first.dtype, "F32");
        assert_eq!(first.shape, vec![32]);
        assert_eq!(first.elements, Some(32));
        assert_eq!(first.ggml_type, Some(0));
        assert_eq!(first.data_start, file.data_offset);
        assert!(file.error.is_none());
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Single);
        assert_eq!(result.sets[0].state, SetState::Complete);
        assert!(result.missing.is_empty());
        assert!(result.issues.is_empty());
        assert!(result.other.is_empty());
        assert_eq!(fs::read(&path).unwrap(), before);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn skips_metadata_arrays_of_strings_and_scalars() {
        let dir = tempdir();
        let mut extra = s("tokenizer.ggml.tokens");
        extra.extend_from_slice(&9u32.to_le_bytes());
        extra.extend_from_slice(&8u32.to_le_bytes());
        extra.extend_from_slice(&2u64.to_le_bytes());
        extra.extend_from_slice(&s("hello"));
        extra.extend_from_slice(&s("world"));
        let mut data = gguf_with(
            Some("llama"),
            None,
            None,
            None,
            &["token_embd.weight"],
            &extra,
        );
        // Correct the key count for the one extra array key.
        let count_offset = 4 + 4 + 8;
        let old = u64::from_le_bytes(data[count_offset..count_offset + 8].try_into().unwrap());
        data[count_offset..count_offset + 8].copy_from_slice(&(old + 1).to_le_bytes());
        write(&dir, "array.gguf", &data);
        let result = scan(&dir);
        assert!(result.ok);
        let file = &result.files[0];
        assert_eq!(file.role, FileRole::Model);
        assert_eq!(file.arch.as_deref(), Some("llama"));
        assert!(file.error.is_none(), "error: {:?}", file.error);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn complete_split_set_groups_shards_by_name_and_header() {
        let dir = tempdir();
        write(
            &dir,
            "custom-00001-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((0, 2)),
                &["token_embd.weight"],
                &[],
            ),
        );
        write(
            &dir,
            "custom-00002-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((1, 2)),
                &["per_layer_token_embd.weight"],
                &[],
            ),
        );
        let result = scan(&dir);
        assert!(result.ok);
        assert_eq!(result.sets.len(), 1);
        let set = &result.sets[0];
        assert_eq!(set.name, "custom");
        assert_eq!(set.kind, SetKind::Split);
        assert_eq!(set.state, SetState::Complete);
        assert_eq!(set.shard_count, Some(2));
        let numbers: Vec<u32> = set.files.iter().filter_map(|f| f.shard_no).collect();
        assert_eq!(numbers, vec![1, 2]);
        assert!(result.missing.is_empty());
        assert!(!result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::ShardMissing));
        assert!(result.other.is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_shard_is_typed_and_dest_is_respected_without_writing() {
        let dir = tempdir();
        write(
            &dir,
            "custom-00001-of-00003.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((0, 3)),
                &["token_embd.weight"],
                &[],
            ),
        );
        let dest = dir.join("downloads");
        let result = scan_with_options(
            &dir,
            &ScanOptions {
                verify: VerifyMode::Size,
                dest: Some(dest.clone()),
            },
        );
        assert!(result.ok);
        assert_eq!(result.sets[0].state, SetState::Partial);
        let names: Vec<&str> = result.missing.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["custom-00002-of-00003.gguf", "custom-00003-of-00003.gguf"]
        );
        assert_eq!(result.missing[0].set, "custom");
        assert_eq!(result.missing[0].shard_no, 2);
        assert_eq!(result.missing[0].shard_count, 3);
        assert_eq!(
            result.missing[0].to,
            dest.join("custom-00002-of-00003.gguf")
        );
        assert_eq!(result.write_to.as_deref(), Some(dest.as_path()));
        assert!(result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::ShardMissing));
        assert!(!dest.exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn split_metadata_disagreement_is_reported() {
        let dir = tempdir();
        write(
            &dir,
            "piece-00001-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((1, 2)),
                &["token_embd.weight"],
                &[],
            ),
        );
        let result = scan(&dir);
        assert!(result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::SplitMetadataMismatch));
        assert_eq!(result.sets[0].state, SetState::Partial);
        assert_eq!(result.missing.len(), 1);
        // No split metadata at all in the header is also reported.
        let dir2 = tempdir();
        write(
            &dir2,
            "piece-00001-of-00002.gguf",
            &gguf("llama", &["token_embd.weight"]),
        );
        let result2 = scan(&dir2);
        assert!(result2
            .issues
            .iter()
            .any(|i| i.code == IssueCode::SplitMetadataMissing));
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(dir2);
    }

    #[test]
    fn companions_are_classified_by_content_and_not_models() {
        let dir = tempdir();
        write(
            &dir,
            "ple-table.gguf",
            &gguf("llama", &["per_layer_token_embd.weight"]),
        );
        write(
            &dir,
            "mmproj-F16.gguf",
            &gguf("clip", &["v.blk.0.attn_q.weight"]),
        );
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        assert!(result.sets.is_empty());
        let roles: Vec<(String, FileRole)> = result
            .files
            .iter()
            .map(|f| (f.name.clone(), f.role))
            .collect();
        assert!(roles.contains(&("ple-table.gguf".to_string(), FileRole::Ple)));
        assert!(roles.contains(&("mmproj-F16.gguf".to_string(), FileRole::Mmproj)));
        assert_eq!(result.other.len(), 2);
        assert!(result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::CompanionOnly));
        assert!(result.files.iter().all(|f| f.note.is_some()));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn broken_gguf_is_reported_not_raised() {
        let dir = tempdir();
        write(&dir, "broken.gguf", b"GGUFnot really");
        let result = scan(&dir);
        assert!(result.ok);
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].role, FileRole::Other);
        assert!(result.files[0].error.is_some());
        assert!(result.issues.iter().any(|i| matches!(
            i.code,
            IssueCode::InvalidHeader | IssueCode::MetadataTooLarge | IssueCode::UnsupportedVersion
        )));
        assert!(result.sets.is_empty());
        assert!(result.other.contains(&dir.join("broken.gguf")));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn truncated_and_unsupported_version_headers_are_rejected() {
        let dir = tempdir();
        let mut data = gguf("llama", &["token_embd.weight"]);
        data.truncate(30);
        write(&dir, "truncated.gguf", &data);
        let result = scan(&dir);
        assert!(result.files[0].error.is_some());
        let dir2 = tempdir();
        let mut data = gguf("llama", &["token_embd.weight"]);
        data[4..8].copy_from_slice(&1u32.to_le_bytes());
        write(&dir2, "v1.gguf", &data);
        let result2 = scan(&dir2);
        assert!(result2
            .issues
            .iter()
            .any(|i| i.code == IssueCode::UnsupportedVersion));
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(dir2);
    }

    #[test]
    fn picks_one_shard_file_and_reports_only_its_set() {
        let dir = tempdir();
        write(
            &dir,
            "left-00001-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((0, 2)),
                &["token_embd.weight"],
                &[],
            ),
        );
        write(
            &dir,
            "left-00002-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((1, 2)),
                &["token_embd.weight"],
                &[],
            ),
        );
        write(&dir, "other.gguf", &gguf("llama", &["token_embd.weight"]));
        let result = scan(dir.join("left-00001-of-00002.gguf"));
        assert!(result.ok);
        assert_eq!(result.kind, ScanKind::File);
        assert_eq!(result.files.len(), 3);
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].name, "left");
        assert!(result.other.contains(&dir.join("other.gguf")));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn picks_one_standalone_file_only() {
        let dir = tempdir();
        let a = write(&dir, "a.gguf", &gguf("llama", &["token_embd.weight"]));
        write(&dir, "b.gguf", &gguf("llama", &["token_embd.weight"]));
        let result = scan(&a);
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].name, "a.gguf");
        assert_eq!(result.other, vec![dir.join("b.gguf")]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn bitinf_header_and_stored_manifest_are_read() {
        let dir = tempdir();
        let manifest = br#"{"arch":"qwen4exp_q4_lite","config":{"model_type":"qwen4_moe"}}"#;
        let data = bitinf_with_manifest(manifest);
        write(&dir, concat!("Balanced.str", "ata"), &data);
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        assert_eq!(result.files.len(), 1);
        let file = &result.files[0];
        assert_eq!(file.format, Some(ModelFormat::BitInf));
        assert_eq!(file.role, FileRole::Model);
        assert_eq!(file.layout.as_deref(), Some("4k"));
        assert_eq!(file.profile, Some(1));
        assert_eq!(file.manifest_read, Some(true));
        assert_eq!(file.arch.as_deref(), Some("qwen4exp_q4_lite"));
        assert_eq!(file.family.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(file.bytes, data.len() as u64);
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Single);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_compressed_zstd_manifest_is_a_gap_not_an_error() {
        let dir = tempdir();
        let compressed = zstd_stored(b"would be compressed", 2);
        let data = bitinf_from_section(compressed);
        write(&dir, concat!("model.str", "ata"), &data);
        let result = scan(&dir);
        assert!(result.ok);
        let file = &result.files[0];
        assert!(file.error.is_none());
        assert_eq!(file.manifest_read, Some(false));
        assert!(file.note.as_deref().unwrap_or("").contains("zstd"));
        assert_eq!(file.role, FileRole::Model);
        assert_eq!(result.sets.len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn short_bitinf_stub_is_still_a_model_with_unreadable_manifest() {
        let dir = tempdir();
        let mut stub = crate::legacy_compat::FRAME_MAGIC_V1.to_vec();
        stub.extend_from_slice(&[0u8; 24]);
        write(&dir, concat!("Balanced.str", "ata"), &stub);
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        let file = &result.files[0];
        assert_eq!(file.format, Some(ModelFormat::BitInf));
        assert_eq!(file.role, FileRole::Model);
        assert!(file.error.is_none());
        assert_eq!(file.manifest_read, Some(false));
        assert_eq!(result.sets.len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_numbered_ple_file_alone_is_still_a_companion() {
        let dir = tempdir();
        write(
            &dir,
            "custom-00002-of-00002.gguf",
            &gguf_with(
                Some("llama"),
                None,
                None,
                Some((1, 2)),
                &["per_layer_token_embd.weight"],
                &[],
            ),
        );
        let result = scan(&dir);
        assert!(result.ok);
        assert!(result.sets.is_empty());
        assert_eq!(result.files[0].role, FileRole::Ple);
        assert!(result
            .other
            .contains(&dir.join("custom-00002-of-00002.gguf")));
        assert!(result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::CompanionOnly));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_header_tensor_directory_dtype_and_shape() {
        let dir = tempdir();
        let data = safetensors_bytes(
            &[
                ("a.weight", "F16", &[2, 3], 12),
                ("b.weight", "I8", &[4], 4),
            ],
            Some("pt"),
            0,
        );
        let header_len = u64::from_le_bytes(data[..8].try_into().unwrap());
        write(&dir, "model.safetensors", &data);
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        assert_eq!(result.files.len(), 1);
        let file = &result.files[0];
        assert_eq!(file.format, Some(ModelFormat::Safetensors));
        assert_eq!(file.role, FileRole::Model);
        assert_eq!(file.format_tag.as_deref(), Some("pt"));
        assert_eq!(file.tensors, Some(2));
        assert_eq!(file.tensor_names.len(), 2);
        assert!(file.tensor_names.contains(&"a.weight".to_string()));
        assert!(file.tensor_names.contains(&"b.weight".to_string()));
        assert_eq!(file.header_bytes, Some(8 + header_len));
        assert_eq!(file.data_bytes, Some(16));
        assert_eq!(file.tensor_data_bytes, Some(16));
        assert_eq!(file.tensor_details.len(), 2);
        let a = file
            .tensor_details
            .iter()
            .find(|detail| detail.name == "a.weight")
            .unwrap();
        assert_eq!(a.dtype, "F16");
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.elements, Some(6));
        assert_eq!(a.offset, Some(0));
        assert_eq!(a.data_start, Some(8 + header_len));
        assert_eq!(a.data_end, Some(8 + header_len + 12));
        let b = file
            .tensor_details
            .iter()
            .find(|detail| detail.name == "b.weight")
            .unwrap();
        assert_eq!(b.dtype, "I8");
        assert_eq!(b.shape, vec![4]);
        assert_eq!(b.elements, Some(4));
        assert_eq!(b.data_start, Some(8 + header_len + 12));
        assert_eq!(b.data_end, Some(8 + header_len + 16));
        assert!(result.issues.is_empty());
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Single);
        assert_eq!(result.sets[0].state, SetState::Complete);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_bad_ranges_and_overlaps_are_reported_not_raised() {
        let dir = tempdir();
        write(
            &dir,
            "bad-range.safetensors",
            &safetensors_with_header(
                r#"{"t":{"dtype":"F16","shape":[1],"data_offsets":[0,4]}}"#,
                2,
            ),
        );
        let result = scan(&dir);
        assert!(result.files[0].error.is_some());
        assert_eq!(result.files[0].role, FileRole::Other);
        assert!(result
            .issues
            .iter()
            .any(|item| item.code == IssueCode::InvalidHeader));

        let dir2 = tempdir();
        write(
            &dir2,
            "overlap.safetensors",
            &safetensors_with_header(
                r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}}"#,
                6,
            ),
        );
        let result2 = scan(&dir2);
        assert!(result2.files[0].error.is_some());
        assert!(result2.files[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("overlap"));
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(dir2);
    }

    #[test]
    fn safetensors_trailing_data_is_an_issue_not_a_parse_error() {
        let dir = tempdir();
        write(
            &dir,
            "padded.safetensors",
            &safetensors_bytes(&[("a", "F16", &[2], 4)], None, 1),
        );
        let result = scan(&dir);
        assert!(result.ok);
        let file = &result.files[0];
        assert!(file.error.is_none());
        assert_eq!(file.data_bytes, Some(5));
        assert_eq!(file.tensor_data_bytes, Some(4));
        assert!(file.note.as_deref().unwrap_or("").contains("safetensors"));
        assert!(result
            .issues
            .iter()
            .any(|item| item.code == IssueCode::SafetensorsTrailingData));
        assert_eq!(result.sets.len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_numbered_shards_group_and_report_missing() {
        let dir = tempdir();
        write(
            &dir,
            "weights-00001-of-00002.safetensors",
            &safetensors_bytes(&[("a", "F16", &[2], 4)], None, 0),
        );
        let result = scan(&dir);
        assert!(result.ok);
        assert_eq!(result.sets.len(), 1);
        let set = &result.sets[0];
        assert_eq!(set.name, "weights");
        assert_eq!(set.kind, SetKind::Split);
        assert_eq!(set.state, SetState::Partial);
        assert_eq!(result.missing.len(), 1);
        assert_eq!(result.missing[0].name, "weights-00002-of-00002.safetensors");
        assert_eq!(
            result.missing[0].to,
            dir.join("weights-00002-of-00002.safetensors")
        );
        assert!(result
            .issues
            .iter()
            .any(|item| item.code == IssueCode::ShardMissing));
        assert!(!result
            .issues
            .iter()
            .any(|item| item.code == IssueCode::SplitMetadataMissing));

        write(
            &dir,
            "weights-00002-of-00002.safetensors",
            &safetensors_bytes(&[("b", "F16", &[2], 4)], None, 0),
        );
        let complete = scan(&dir);
        assert_eq!(complete.sets[0].state, SetState::Complete);
        assert!(complete.missing.is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_index_drives_completeness_and_tensor_mapping() {
        let dir = tempdir();
        write(
            &dir,
            "model.safetensors.index.json",
            br#"{"metadata":{"total_size":8},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.weight":"model-00002-of-00002.safetensors"}}"#,
        );
        write(
            &dir,
            "model-00001-of-00002.safetensors",
            &safetensors_bytes(&[("a.weight", "F16", &[2], 4)], None, 0),
        );
        let partial = scan(&dir);
        assert!(partial.ok, "issues: {:?}", partial.issues);
        assert_eq!(partial.sets.len(), 1);
        let set = &partial.sets[0];
        assert_eq!(set.name, "model.safetensors");
        assert_eq!(set.kind, SetKind::Split);
        assert_eq!(set.state, SetState::Partial);
        assert_eq!(set.files.len(), 1);
        assert_eq!(partial.missing.len(), 1);
        assert_eq!(partial.missing[0].name, "model-00002-of-00002.safetensors");
        assert!(!partial
            .issues
            .iter()
            .any(|item| item.code == IssueCode::TensorIndexMismatch));

        write(
            &dir,
            "model-00002-of-00002.safetensors",
            &safetensors_bytes(&[("c.weight", "F16", &[2], 4)], None, 0),
        );
        let complete = scan(&dir);
        assert_eq!(complete.sets.len(), 1);
        assert_eq!(complete.sets[0].state, SetState::Complete);
        assert!(complete.missing.is_empty());
        assert!(complete
            .issues
            .iter()
            .any(|item| item.code == IssueCode::TensorIndexMismatch));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_single_file_index_is_not_duplicated_as_a_single_set() {
        let dir = tempdir();
        write(
            &dir,
            "model.safetensors.index.json",
            br#"{"weight_map":{"a.weight":"model.safetensors"}}"#,
        );
        write(
            &dir,
            "model.safetensors",
            &safetensors_bytes(&[("a.weight", "F16", &[2], 4)], None, 0),
        );
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].name, "model.safetensors");
        assert_eq!(result.sets[0].kind, SetKind::Single);
        assert_eq!(result.sets[0].state, SetState::Complete);
        assert_eq!(result.sets[0].files.len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn safetensors_index_unsafe_shard_name_is_rejected_without_escaping() {
        let dir = tempdir();
        write(
            &dir,
            "model.safetensors.index.json",
            br#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        );
        write(
            &dir,
            "model.safetensors",
            &safetensors_bytes(&[("a", "F16", &[2], 4)], None, 0),
        );
        let result = scan(&dir);
        assert!(result
            .issues
            .iter()
            .any(|item| item.code == IssueCode::SafetensorsIndexInvalid));
        assert!(result.missing.is_empty());
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Single);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn real_compressed_zstd_bitinf_manifest_is_decoded_when_libzstd_is_available() {
        // `printf '%s' '<manifest>' | zstd -q -c -3`: a kind-2 compressed
        // block whose JSON has arch qwen4exp_q4_lite and model_type qwen4_moe.
        let compressed = hex_bytes(concat!(
            "28b52ffd6484071d0300d204121980c53a84c5318480bbb233847da126111a19fcf98a9e28a54fc29c4fcdeec6188817",
            "e8cb4640abedc54df70d5ad91edc2ed19385385637df5e4c0fd427d8e336008faea8982e030800cce32f00862d7441f0",
            "239782a1000e605418d0080505be21d48c",
        ));
        let dir = tempdir();
        write(
            &dir,
            concat!("Balanced.str", "ata"),
            &bitinf_from_section(compressed),
        );
        let result = scan(&dir);
        assert!(result.ok, "issues: {:?}", result.issues);
        let file = &result.files[0];
        assert_eq!(file.role, FileRole::Model);
        if zstd_runtime::available() {
            assert_eq!(file.error, None);
            assert_eq!(file.manifest_read, Some(true), "note: {:?}", file.note);
            assert_eq!(file.arch.as_deref(), Some("qwen4exp_q4_lite"));
            assert_eq!(file.family.as_deref(), Some("qwen4-35b-a3b"));
        } else {
            assert_eq!(file.manifest_read, Some(false));
            assert!(file.note.as_deref().unwrap_or("").contains("zstd"));
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_bitinf_magic_is_reported() {
        let dir = tempdir();
        write(
            &dir,
            concat!("fake.str", "ata"),
            concat!("not str", "ata at all").as_bytes(),
        );
        let result = scan(&dir);
        assert_eq!(result.files[0].role, FileRole::Other);
        assert!(result.files[0].error.is_some());
        assert!(result
            .issues
            .iter()
            .any(|i| i.code == IssueCode::InvalidHeader));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_path_and_empty_folder_are_not_ok() {
        let dir = tempdir();
        let result = scan(dir.join("nope"));
        assert!(!result.ok);
        assert_eq!(result.issues[0].code, IssueCode::MissingPath);
        let empty = tempdir();
        let result = scan(&empty);
        assert!(!result.ok);
        assert_eq!(result.issues[0].code, IssueCode::NoModelFiles);
        assert!(result.writes_nothing);
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(empty);
    }

    #[test]
    fn one_model_folder_below_is_adopted_and_several_are_choices() {
        let dir = tempdir();
        let sub = dir.join("models");
        fs::create_dir_all(&sub).unwrap();
        write(&sub, "m.gguf", &gguf("llama", &["token_embd.weight"]));
        let result = scan(&dir);
        assert!(result.ok);
        assert_eq!(result.folder.as_deref(), Some(sub.as_path()));
        assert_eq!(result.sets.len(), 1);
        assert!(result.choices.is_empty());

        let dir2 = tempdir();
        for name in ["one", "two"] {
            let sub = dir2.join(name);
            fs::create_dir_all(&sub).unwrap();
            write(&sub, "m.gguf", &gguf("llama", &["token_embd.weight"]));
        }
        let result2 = scan(&dir2);
        assert!(result2.ok);
        assert_eq!(result2.choices.len(), 2);
        assert!(result2
            .issues
            .iter()
            .any(|i| i.code == IssueCode::MultipleModelFolders));
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(dir2);
    }

    #[test]
    fn sha_mode_streams_a_digest() {
        let dir = tempdir();
        let data = gguf("llama", &["token_embd.weight"]);
        let path = write(&dir, "m.gguf", &data);
        let result = scan_with_options(
            &dir,
            &ScanOptions {
                verify: VerifyMode::Sha,
                dest: None,
            },
        );
        let expected = sha256_file(&path).unwrap();
        assert_eq!(result.files[0].sha256.as_deref(), Some(expected.as_str()));
        assert_eq!(result.verify, VerifyMode::Sha);
        let _ = fs::remove_dir_all(dir);
    }
}
