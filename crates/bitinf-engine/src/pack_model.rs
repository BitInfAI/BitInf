//! Lazy positional reader for packed model directories.
//!
//! A pack directory contains an `index.txt` table plus one or more payload files:
//! `dense.bin`, optional `embd.bin`, optional `experts.bin`, and optional `extra.bin`.
//! `native_experts.txt` describes per-layer / per-expert blobs, while `manifest.json`
//! and `tokenizer/` are optional sidecars. The layouts implemented here follow the
//! legacy pack builders:
//!
//! * index v3 (19 columns) and v4 (20 columns, adding `ne2` after `ne1`):
//!   `name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 [ne2] code_bits
//!   code_bias group_elems codebook has_offset codes_bytes scales_bytes
//!   offset_bytes scales_fp16 act_kind`
//! * file ids: `0` dense.bin, `1` embd.bin, `2` experts.bin, `3` extra.bin.
//! * tensor kinds: `0` verbatim/plane form, `1` F32 source holding BF16 values
//!   (destination is the high 16 bits), `2` F32 copy, `3` F32 source narrowed to F16
//!   on the fly, `4` stored BF16, `5` stored F16. Rows with `src_bytes == 0` and
//!   `dst_bytes == 0` (kind 0) are external/native tensors served outside the pack.
//! * kind 0 quantized rows carry a codes plane, a scales plane, and an optional
//!   offsets plane. `scales_bytes`/`offset_bytes` are destination widths; an fp16
//!   scales plane and an fp16 offsets plane (from the optional manifest's
//!   `offsets_fp16`) are widened to F32 while reading so callers never materialize
//!   the whole tensor or the whole file. A canonical v3/v4 quantized row whose
//!   planes are already in destination widths is copied positionally.
//! * `native_experts.txt` v3/v4/v5 (header contains `native experts vN`): one entry
//!   per layer with `layer gu_type d_type offset blob_bytes gate_off up_off down_off
//!   [shard]`; expert `e` of layer `l` is `blob_bytes` bytes at
//!   `offset + e * blob_bytes` in `experts.bin`. NVFP4 layers use the five-field
//!   `layer gu_type d_type offset blob_bytes` row and carry no source offsets.
//!   v5 additionally requires the sibling `hadamard.txt`; normal blob reads are
//!   refused because folded bytes need the activation-side rotation, while the
//!   explicit `*_raw` readers exist for rotation-aware callers. v6 is a per-expert
//!   `sk` table whose payload offsets belong to an external model container; its
//!   table is parsed and exposed, while blob reads return a typed unsupported-layout
//!   error.
//! * native v3/v4 rows preserve the source GGUF gate/up/down offsets. Packs
//!   published without `experts.bin` can resolve each expert's projection slice
//!   lazily from the shard files under a caller-supplied directory; the table
//!   offsets already include the shard data-section start.
//! * optional `manifest.json`: validated against index alignment, tensor count,
//!   format family, tensor width flags (`scales_fp16`/`offsets_fp16`) and declared
//!   file sizes. If `native_experts.txt` is absent, a manifest `experts` layer table
//!   (`blob_bytes`, `layers[].offset`, `n_experts_per_layer`) supplies the blob
//!   layout. Optional `tokenizer/` is detected without loading its files.
//! * completion: a leftover `native_experts.txt.tmp`, or `experts.bin` without a
//!   native table or manifest expert layout, is reported as an incomplete pack.
//!
//! All payload access is positional (`seek` + `read_exact` under a short-lived
//! mutex); opening a pack only reads `index.txt` and small sidecars, never dense or
//! expert payload bytes. Reads are bounded by tensor/blob spans and return typed
//! [`PackError`] values for malformed tables, missing files, out-of-range requests
//! and unsupported layouts.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value;

use crate::tensors::f16_to_f32;

const INDEX_FILE: &str = "index.txt";
const DENSE_FILE: &str = "dense.bin";
const EMBED_FILE: &str = "embd.bin";
const EXPERTS_FILE: &str = "experts.bin";
const EXTRA_FILE: &str = "extra.bin";
const NATIVE_EXPERTS_FILE: &str = "native_experts.txt";
const MANIFEST_FILE: &str = "manifest.json";
const TOKENIZER_DIR: &str = "tokenizer";
const HADAMARD_FILE: &str = "hadamard.txt";

/// Logical payload file referenced by `index.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackFileId {
    Dense,
    Embedding,
    Experts,
    Extra,
}

impl PackFileId {
    fn from_number(value: u64) -> Option<Self> {
        match value {
            0 => Some(Self::Dense),
            1 => Some(Self::Embedding),
            2 => Some(Self::Experts),
            3 => Some(Self::Extra),
            _ => None,
        }
    }

    pub fn file_name(self) -> &'static str {
        match self {
            Self::Dense => DENSE_FILE,
            Self::Embedding => EMBED_FILE,
            Self::Experts => EXPERTS_FILE,
            Self::Extra => EXTRA_FILE,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Dense => 0,
            Self::Embedding => 1,
            Self::Experts => 2,
            Self::Extra => 3,
        }
    }
}

/// One row of `index.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackTensor {
    pub name: String,
    pub file: PackFileId,
    pub kind: u8,
    pub src_offset: u64,
    pub src_bytes: u64,
    pub dst_offset: u64,
    pub dst_bytes: u64,
    pub ne0: u64,
    pub ne1: u64,
    pub ne2: u64,
    pub code_bits: u32,
    pub code_bias: i64,
    pub group_elems: u64,
    /// `1` for the 4-bit codebook form, `0` otherwise.
    pub codebook: u8,
    pub has_offset: bool,
    pub codes_bytes: u64,
    pub scales_bytes: u64,
    pub offset_bytes: u64,
    pub scales_fp16: bool,
    /// Source offsets plane is FP16 and must be widened to F32 when read.
    /// Comes from the optional manifest `tensors.<name>.offsets_fp16` flag;
    /// the flat index has no column for it (baseline default: false).
    pub offsets_fp16: bool,
    pub act_kind: u64,
}

impl PackTensor {
    /// A row with no packed source or destination bytes is served outside the pack.
    pub fn is_external(&self) -> bool {
        self.src_bytes == 0 && self.dst_bytes == 0
    }

    /// Number of bytes the engine-form destination occupies for this row.
    pub fn engine_bytes(&self) -> u64 {
        self.dst_bytes
    }

    /// Canonical plane span of a quantized row in source and engine form.
    ///
    /// Returns `None` when the row is not quantized or does not carry the
    /// requested plane. Source widths reflect `scales_fp16`/`offsets_fp16`;
    /// destination planes are always the widened F32 widths.
    pub fn plane_span(&self, plane: TensorPlane) -> Option<TensorPlaneSpan> {
        if self.code_bits == 0 {
            return None;
        }
        let source_scales = if self.scales_fp16 {
            self.scales_bytes / 2
        } else {
            self.scales_bytes
        };
        let source_offsets = if self.offsets_fp16 {
            self.offset_bytes / 2
        } else {
            self.offset_bytes
        };
        let (source_offset, source_bytes, destination_offset, destination_bytes) = match plane {
            TensorPlane::Codes => (0, self.codes_bytes, 0, self.codes_bytes),
            TensorPlane::Scales => (
                self.codes_bytes,
                source_scales,
                self.codes_bytes,
                self.scales_bytes,
            ),
            TensorPlane::Offsets => {
                if !self.has_offset {
                    return None;
                }
                (
                    self.codes_bytes.checked_add(source_scales)?,
                    source_offsets,
                    self.codes_bytes.checked_add(self.scales_bytes)?,
                    self.offset_bytes,
                )
            }
        };
        Some(TensorPlaneSpan {
            plane,
            source_offset,
            source_bytes,
            destination_offset,
            destination_bytes,
        })
    }
}

/// Canonical destination/source plane names of a quantized tensor row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorPlane {
    Codes,
    Scales,
    Offsets,
}

impl TensorPlane {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Codes => "codes",
            Self::Scales => "scales",
            Self::Offsets => "offsets",
        }
    }
}

/// One plane's byte span relative to the row's `src_offset` / `dst_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorPlaneSpan {
    pub plane: TensorPlane,
    pub source_offset: u64,
    pub source_bytes: u64,
    pub destination_offset: u64,
    pub destination_bytes: u64,
}

/// File-backed canonical pack kind-0 plane geometry.
///
/// Absolute offsets point into the named pack file. Plane lengths are the
/// source byte lengths; `scales_fp16`/`offsets_fp16` indicate that the source
/// plane stores 2-byte halves and must be widened while reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalPackFileSpan {
    pub path: PathBuf,
    pub codes_offset: u64,
    pub codes_len: u64,
    pub scales_offset: u64,
    pub scales_len: u64,
    pub offsets_offset: u64,
    pub offsets_len: u64,
    pub scales_fp16: bool,
    pub offsets_fp16: bool,
}

/// Expert projection role, in the canonical gate/up/down order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertRole {
    Gate,
    Up,
    Down,
}

impl ExpertRole {
    pub const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    pub const fn index(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Parsed index metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackIndexInfo {
    pub version: u32,
    pub align: u64,
    pub pool_bytes: u64,
    pub tensor_count: usize,
}

/// One layer row of a native-experts v3/v4/v5 table or manifest layer list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertLayer {
    pub layer: usize,
    /// Byte offset of this layer's expert arena in `experts.bin`.
    pub offset: u64,
    pub blob_bytes: u64,
    pub gate_up_type: u32,
    pub down_type: u32,
    /// Optional source-shard selector recorded in the table (single shard name
    /// or a `gate,up,down` per-role list; empty fields fall back to the header).
    pub source_shard: Option<String>,
    /// Absolute offset (already includes the shard's data section start) of
    /// the first expert's gate slice in its source shard. `None` for NVFP4
    /// five-field rows and manifest-derived layers.
    pub gate_off: Option<u64>,
    pub up_off: Option<u64>,
    pub down_off: Option<u64>,
}

impl ExpertLayer {
    /// Source offset for a projection role, when the table records one.
    pub fn role_offset(&self, role: ExpertRole) -> Option<u64> {
        match role {
            ExpertRole::Gate => self.gate_off,
            ExpertRole::Up => self.up_off,
            ExpertRole::Down => self.down_off,
        }
    }
}

/// Absolute per-expert slice in a source shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSourceSlice {
    /// Shard file name recorded in the table/header, when known.
    pub shard: Option<String>,
    /// Absolute byte offset of this expert's role slice (`data_start + tensor
    /// offset + expert * slice_bytes`, already baked into the table).
    pub offset: u64,
    pub bytes: u64,
}

/// One per-expert row of a v6 `sk` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertEntry {
    pub layer: usize,
    pub expert: usize,
    pub gu_code: u8,
    pub dn_code: u8,
    pub dn_offset: u64,
    pub body_bytes: u64,
    pub flags: u64,
}

/// How explicit Hadamard sign vectors are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HadamardSignMode {
    /// Standard Sylvester-Hadamard blocks without an extra sign diagonal.
    Identity,
    /// `signs <width> ...` vectors supply the diagonal sign pattern.
    Explicit,
}

/// Per-layer folded projections from `hadamard.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HadamardLayerFlags {
    pub gate: bool,
    pub up: bool,
    pub down: bool,
}

/// One explicit sign vector keyed by its rotated width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HadamardSignVector {
    pub width: usize,
    pub signs: Vec<i8>,
}

/// Parsed `hadamard.txt` geometry for a v5 packed expert layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HadamardGeometry {
    pub block_size: usize,
    pub sign_mode: HadamardSignMode,
    /// One entry per layout layer.
    pub layers: Vec<HadamardLayerFlags>,
    /// Explicit sign vectors, present for explicit-sign sidecars.
    pub signs: Vec<HadamardSignVector>,
}

impl HadamardGeometry {
    /// Fold flags for one layout layer.
    pub fn layer(&self, layer: usize) -> Option<HadamardLayerFlags> {
        self.layers.get(layer).copied()
    }

    /// Explicit sign vector for a rotated width, when supplied.
    pub fn signs_for_width(&self, width: usize) -> Option<&[i8]> {
        self.signs
            .iter()
            .find(|vector| vector.width == width)
            .map(|vector| vector.signs.as_slice())
    }
}

/// Parsed expert layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertLayout {
    /// `Some(3..=6)` for `native_experts.txt`; `None` for manifest-derived layout.
    pub version: Option<u32>,
    pub n_layers: usize,
    pub n_experts: usize,
    /// Layer blob table for v3/v4/v5 and manifest layouts.
    pub layers: Vec<ExpertLayer>,
    /// Per-expert rows for v6.
    pub entries: Option<Vec<ExpertEntry>>,
    /// Sum of all blob bytes described by the table.
    pub total_bytes: u64,
    /// v5 tables carry a Hadamard-folded expert basis. Reads are refused
    /// unless the caller explicitly takes the raw path with a rotation step.
    pub hadamard_folded: bool,
    /// Parsed rotation geometry for v5 tables.
    pub hadamard: Option<HadamardGeometry>,
    /// Source shard named by the table header ("absolute offsets in <name>")
    /// for rows whose shard column is empty or absent.
    pub default_source_shard: Option<String>,
}

impl ExpertLayout {
    pub fn is_per_expert(&self) -> bool {
        self.entries.is_some()
    }
}

/// Summary of an optional `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackManifestSummary {
    pub format_version: Option<u64>,
    pub align: Option<u64>,
    pub n_layers: Option<usize>,
    pub n_experts_per_layer: Option<usize>,
    pub tensor_entries: Option<usize>,
}

/// Optional `tokenizer/` directory detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackTokenizerInfo {
    pub directory: PathBuf,
    pub file_count: usize,
    pub has_vocab_json: bool,
    pub has_chat_template: bool,
}

/// Typed pack reader errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    Io {
        path: PathBuf,
        message: String,
    },
    MissingFile {
        path: PathBuf,
    },
    InvalidIndexHeader {
        message: String,
    },
    UnsupportedIndexVersion {
        version: u32,
    },
    InvalidRow {
        line: usize,
        message: String,
    },
    InvalidField {
        line: usize,
        column: &'static str,
        value: String,
        message: String,
    },
    DuplicateTensor {
        name: String,
    },
    UnsupportedTensorKind {
        name: String,
        kind: u64,
    },
    InvalidTensorLayout {
        name: String,
        message: String,
    },
    TensorNotFound {
        name: String,
    },
    RangeOutOfBounds {
        what: String,
        offset: u64,
        length: u64,
        available: u64,
    },
    AlignmentRequired {
        what: String,
        offset: u64,
        length: u64,
        alignment: u64,
    },
    TensorNotPacked {
        name: String,
    },
    SizeOverflow {
        context: &'static str,
    },
    InvalidNativeExperts {
        line: usize,
        message: String,
    },
    UnsupportedNativeExpertsVersion {
        version: u32,
    },
    InvalidExpertIndex {
        layer: usize,
        expert: usize,
        n_layers: usize,
        n_experts: usize,
    },
    NoExpertLayout,
    ExpertsUnavailable,
    UnsupportedExpertLayout {
        message: String,
    },
    InvalidManifest {
        message: String,
    },
    ManifestMismatch {
        message: String,
    },
    InvalidTokenizer {
        message: String,
    },
    IncompletePack {
        message: String,
    },
    InvalidExpertSidecar {
        path: PathBuf,
        message: String,
    },
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "pack I/O error at {}: {message}", path.display()),
            Self::MissingFile { path } => write!(f, "pack file is missing: {}", path.display()),
            Self::InvalidIndexHeader { message } => write!(f, "invalid pack index header: {message}"),
            Self::UnsupportedIndexVersion { version } => {
                write!(f, "unsupported pack index version {version}")
            }
            Self::InvalidRow { line, message } => {
                write!(f, "invalid pack index row at line {line}: {message}")
            }
            Self::InvalidField {
                line,
                column,
                value,
                message,
            } => write!(
                f,
                "invalid pack index field {column}={value:?} at line {line}: {message}"
            ),
            Self::DuplicateTensor { name } => write!(f, "duplicate pack tensor {name}"),
            Self::UnsupportedTensorKind { name, kind } => {
                write!(f, "unsupported tensor kind {kind} for {name}")
            }
            Self::InvalidTensorLayout { name, message } => {
                write!(f, "invalid pack tensor layout for {name}: {message}")
            }
            Self::TensorNotFound { name } => write!(f, "pack tensor not found: {name}"),
            Self::RangeOutOfBounds {
                what,
                offset,
                length,
                available,
            } => write!(
                f,
                "range for {what} is out of bounds: offset {offset} length {length} available {available}"
            ),
            Self::AlignmentRequired {
                what,
                offset,
                length,
                alignment,
            } => write!(
                f,
                "unaligned access for {what}: offset {offset} length {length} alignment {alignment}"
            ),
            Self::TensorNotPacked { name } => {
                write!(f, "tensor {name} is served outside the pack payload files")
            }
            Self::SizeOverflow { context } => {
                write!(f, "size arithmetic overflow while computing {context}")
            }
            Self::InvalidNativeExperts { line, message } => {
                write!(f, "invalid native experts table at line {line}: {message}")
            }
            Self::UnsupportedNativeExpertsVersion { version } => {
                write!(f, "unsupported native experts table version {version}")
            }
            Self::InvalidExpertIndex {
                layer,
                expert,
                n_layers,
                n_experts,
            } => write!(
                f,
                "expert index ({layer},{expert}) is outside layout {n_layers}x{n_experts}"
            ),
            Self::NoExpertLayout => write!(f, "pack has no expert layout"),
            Self::ExpertsUnavailable => {
                write!(f, "pack has an expert layout but no experts.bin payload")
            }
            Self::UnsupportedExpertLayout { message } => {
                write!(f, "expert layout cannot be read as pack blobs: {message}")
            }
            Self::InvalidManifest { message } => write!(f, "invalid pack manifest: {message}"),
            Self::ManifestMismatch { message } => write!(f, "pack manifest mismatch: {message}"),
            Self::InvalidTokenizer { message } => write!(f, "invalid pack tokenizer directory: {message}"),
            Self::IncompletePack { message } => write!(f, "pack is not complete: {message}"),
            Self::InvalidExpertSidecar { path, message } => {
                write!(f, "invalid expert sidecar {}: {message}", path.display())
            }
        }
    }
}

impl std::error::Error for PackError {}

struct PackFile {
    path: PathBuf,
    len: u64,
    // A short-lived mutex keeps positional reads safe without requiring &mut self or
    // platform-specific pread/seek_read APIs.
    inner: Mutex<File>,
}

impl fmt::Debug for PackFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackFile")
            .field("path", &self.path)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PackFile {
    fn open(path: &Path) -> Result<Option<Self>, PackError> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(PackError::Io {
                    path: path.to_path_buf(),
                    message: error.to_string(),
                });
            }
        };
        let metadata = file.metadata().map_err(|error| PackError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
        if !metadata.is_file() {
            return Err(PackError::Io {
                path: path.to_path_buf(),
                message: "payload path is not a regular file".to_string(),
            });
        }
        Ok(Some(Self {
            path: path.to_path_buf(),
            len: metadata.len(),
            inner: Mutex::new(file),
        }))
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), PackError> {
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "file read range",
        })?;
        if end > self.len {
            return Err(PackError::RangeOutOfBounds {
                what: self.path.display().to_string(),
                offset,
                length,
                available: self.len,
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        let mut file = self.inner.lock().map_err(|_| PackError::Io {
            path: self.path.clone(),
            message: "positional file mutex is poisoned".to_string(),
        })?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| PackError::Io {
                path: self.path.clone(),
                message: error.to_string(),
            })?;
        file.read_exact(out).map_err(|error| PackError::Io {
            path: self.path.clone(),
            message: error.to_string(),
        })
    }
}

/// Lazily opened pack directory.
#[derive(Debug)]
pub struct PackModel {
    root: PathBuf,
    index: PackIndexInfo,
    tensors: Vec<PackTensor>,
    by_name: HashMap<String, usize>,
    files: [Option<PackFile>; 4],
    experts: Option<ExpertLayout>,
    manifest: Option<PackManifestSummary>,
    tokenizer: Option<PackTokenizerInfo>,
}

impl PackModel {
    /// Open a pack directory, parse and validate its index and optional sidecars.
    ///
    /// Payload files are opened but not read; canaries/sidecars only are loaded.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, PackError> {
        let root = root.as_ref().to_path_buf();
        let (index, mut tensors, by_name) = parse_index(&root.join(INDEX_FILE))?;
        let files = [
            PackFile::open(&root.join(DENSE_FILE))?,
            PackFile::open(&root.join(EMBED_FILE))?,
            PackFile::open(&root.join(EXPERTS_FILE))?,
            PackFile::open(&root.join(EXTRA_FILE))?,
        ];
        let manifest_value = read_manifest(&root)?;
        apply_manifest_tensor_metadata(&mut tensors, manifest_value.as_ref())?;
        for tensor in &tensors {
            validate_tensor_row(tensor)?;
        }
        validate_index_pool(&index, &tensors)?;
        validate_tensor_file_ranges(&root, &tensors, &files)?;
        if let Some(value) = &manifest_value {
            validate_manifest(value, &index, &files)?;
        }
        let manifest = manifest_value
            .as_ref()
            .map(summarize_manifest)
            .transpose()?;
        check_expert_completion(&root, manifest_value.as_ref())?;
        let native = read_native_experts(&root.join(NATIVE_EXPERTS_FILE))?;
        let experts = match native {
            Some(layout) => Some(layout),
            None => match &manifest_value {
                Some(value) => parse_manifest_experts(value)?,
                None => None,
            },
        };
        validate_experts_file(&experts, &files)?;
        let tokenizer = read_tokenizer(&root)?;
        Ok(Self {
            root,
            index,
            tensors,
            by_name,
            files,
            experts,
            manifest,
            tokenizer,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn index_info(&self) -> &PackIndexInfo {
        &self.index
    }

    pub fn tensors(&self) -> &[PackTensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&PackTensor> {
        self.by_name.get(name).map(|&index| &self.tensors[index])
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|tensor| tensor.name.as_str())
    }

    pub fn file_len(&self, file: PackFileId) -> Option<u64> {
        self.files[file.index()].as_ref().map(PackFile::len)
    }

    pub fn expert_layout(&self) -> Option<&ExpertLayout> {
        self.experts.as_ref()
    }

    pub fn manifest(&self) -> Option<&PackManifestSummary> {
        self.manifest.as_ref()
    }

    pub fn tokenizer(&self) -> Option<&PackTokenizerInfo> {
        self.tokenizer.as_ref()
    }

    /// Resolve a canonical kind-0 tensor to absolute source-plane locations.
    ///
    /// Returns `None` for external or non-kind-0 tensors and for verbatim
    /// (code_bits == 0) rows. Construction reads no payload bytes.
    pub fn canonical_tensor_file_span(
        &self,
        name: &str,
    ) -> Result<Option<CanonicalPackFileSpan>, PackError> {
        let tensor = self.tensor(name).ok_or_else(|| PackError::TensorNotFound {
            name: name.to_string(),
        })?;
        if tensor.is_external() || tensor.kind != 0 || tensor.code_bits == 0 {
            return Ok(None);
        }
        let codes = tensor.plane_span(TensorPlane::Codes).ok_or_else(|| {
            PackError::InvalidTensorLayout {
                name: tensor.name.clone(),
                message: "canonical tensor has no codes plane".to_string(),
            }
        })?;
        let scales = tensor.plane_span(TensorPlane::Scales).ok_or_else(|| {
            PackError::InvalidTensorLayout {
                name: tensor.name.clone(),
                message: "canonical tensor has no scales plane".to_string(),
            }
        })?;
        let offsets = if tensor.has_offset {
            Some(tensor.plane_span(TensorPlane::Offsets).ok_or_else(|| {
                PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: "canonical tensor has no offsets plane".to_string(),
                }
            })?)
        } else {
            None
        };
        for (plane, span) in [("codes", &codes), ("scales", &scales)] {
            let end = span.source_offset.checked_add(span.source_bytes).ok_or(
                PackError::SizeOverflow {
                    context: "canonical plane end",
                },
            )?;
            if end > tensor.src_bytes {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: format!(
                        "canonical {plane} plane exceeds src_bytes ({end} > {})",
                        tensor.src_bytes
                    ),
                });
            }
        }
        if let Some(span) = &offsets {
            let end = span.source_offset.checked_add(span.source_bytes).ok_or(
                PackError::SizeOverflow {
                    context: "canonical offsets end",
                },
            )?;
            if end > tensor.src_bytes {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: format!(
                        "canonical offsets plane exceeds src_bytes ({end} > {})",
                        tensor.src_bytes
                    ),
                });
            }
        }
        let file =
            self.files[tensor.file.index()]
                .as_ref()
                .ok_or_else(|| PackError::MissingFile {
                    path: self.root.join(tensor.file.file_name()),
                })?;
        let absolute = |span: &TensorPlaneSpan| -> Result<u64, PackError> {
            tensor
                .src_offset
                .checked_add(span.source_offset)
                .ok_or(PackError::SizeOverflow {
                    context: "canonical plane absolute offset",
                })
        };
        let codes_offset = absolute(&codes)?;
        let scales_offset = absolute(&scales)?;
        let (offsets_offset, offsets_len) = match &offsets {
            Some(span) => (absolute(span)?, span.source_bytes),
            None => (0, 0),
        };
        Ok(Some(CanonicalPackFileSpan {
            path: file.path.clone(),
            codes_offset,
            codes_len: codes.source_bytes,
            scales_offset,
            scales_len: scales.source_bytes,
            offsets_offset,
            offsets_len,
            scales_fp16: tensor.scales_fp16,
            offsets_fp16: tensor.offsets_fp16,
        }))
    }

    /// Read a byte window from a tensor's packed source span (`src_bytes`).
    pub fn read_tensor_raw_range(
        &self,
        name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        let tensor = self.tensor(name).ok_or_else(|| PackError::TensorNotFound {
            name: name.to_string(),
        })?;
        if tensor.is_external() {
            return Err(PackError::TensorNotPacked {
                name: name.to_string(),
            });
        }
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "tensor raw range",
        })?;
        if end > tensor.src_bytes {
            return Err(PackError::RangeOutOfBounds {
                what: format!("tensor {name} raw source"),
                offset,
                length,
                available: tensor.src_bytes,
            });
        }
        let file = self.file_for(tensor.file)?;
        let absolute = tensor
            .src_offset
            .checked_add(offset)
            .ok_or(PackError::SizeOverflow {
                context: "tensor raw absolute offset",
            })?;
        file.read_exact_at(absolute, out)
    }

    /// Read the packed source bytes of a tensor.
    ///
    /// This allocates a copy of `src_bytes`; prefer [`Self::read_tensor_raw_range`] for
    /// large tensors.
    pub fn read_tensor_raw(&self, name: &str) -> Result<Vec<u8>, PackError> {
        let tensor = self.tensor(name).ok_or_else(|| PackError::TensorNotFound {
            name: name.to_string(),
        })?;
        if tensor.is_external() {
            return Err(PackError::TensorNotPacked {
                name: name.to_string(),
            });
        }
        let length = usize::try_from(tensor.src_bytes).map_err(|_| PackError::SizeOverflow {
            context: "tensor raw allocation",
        })?;
        let mut bytes = vec![0u8; length];
        self.read_tensor_raw_range(name, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Read a byte window from the engine-form destination span (`dst_bytes`).
    ///
    /// Kind 1 reads F32 source values and emits their high 16 bits (BF16); kind 3
    /// narrows F32 source values to F16 with round-to-nearest-even; canonical kind 0
    /// quantized rows widen an fp16 scales plane to F32. Other kinds copy bytes
    /// positionally. Reads are element/window based, so no full tensor is loaded.
    pub fn read_tensor_engine_range(
        &self,
        name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        let tensor = self.tensor(name).ok_or_else(|| PackError::TensorNotFound {
            name: name.to_string(),
        })?;
        if tensor.is_external() {
            return Err(PackError::TensorNotPacked {
                name: name.to_string(),
            });
        }
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "tensor engine range",
        })?;
        if end > tensor.dst_bytes {
            return Err(PackError::RangeOutOfBounds {
                what: format!("tensor {name} engine bytes"),
                offset,
                length,
                available: tensor.dst_bytes,
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        let file = self.file_for(tensor.file)?;
        match tensor.kind {
            0 => {
                let widens_scales = tensor.scales_fp16;
                let widens_offsets = tensor.has_offset && tensor.offsets_fp16;
                if tensor.code_bits == 0 || (!widens_scales && !widens_offsets) {
                    let absolute =
                        tensor
                            .src_offset
                            .checked_add(offset)
                            .ok_or(PackError::SizeOverflow {
                                context: "tensor engine absolute offset",
                            })?;
                    file.read_exact_at(absolute, out)
                } else {
                    read_quantized_engine_range(file, tensor, offset, out)
                }
            }
            1 | 3 => read_f32_narrowed_range(file, tensor, offset, out),
            2 | 4 | 5 => {
                let absolute =
                    tensor
                        .src_offset
                        .checked_add(offset)
                        .ok_or(PackError::SizeOverflow {
                            context: "tensor engine absolute offset",
                        })?;
                file.read_exact_at(absolute, out)
            }
            kind => Err(PackError::UnsupportedTensorKind {
                name: name.to_string(),
                kind: u64::from(kind),
            }),
        }
    }

    /// Read the full engine-form destination bytes of a tensor.
    ///
    /// This allocates a copy of `dst_bytes`; prefer [`Self::read_tensor_engine_range`]
    /// for large tensors.
    pub fn read_tensor_engine(&self, name: &str) -> Result<Vec<u8>, PackError> {
        let tensor = self.tensor(name).ok_or_else(|| PackError::TensorNotFound {
            name: name.to_string(),
        })?;
        if tensor.is_external() {
            return Err(PackError::TensorNotPacked {
                name: name.to_string(),
            });
        }
        let length = usize::try_from(tensor.dst_bytes).map_err(|_| PackError::SizeOverflow {
            context: "tensor engine allocation",
        })?;
        let mut bytes = vec![0u8; length];
        self.read_tensor_engine_range(name, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Length in bytes of one expert blob in a v3/v4/v5/manifest layout.
    pub fn expert_blob_len(&self, layer: usize, expert: usize) -> Result<u64, PackError> {
        let layout = self.experts.as_ref().ok_or(PackError::NoExpertLayout)?;
        if layer >= layout.n_layers || expert >= layout.n_experts {
            return Err(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            });
        }
        if layout.entries.is_some() {
            return Err(PackError::UnsupportedExpertLayout {
                message: "per-expert v6 table offsets refer to an external model container"
                    .to_string(),
            });
        }
        match layout.layers.get(layer) {
            Some(entry) => Ok(entry.blob_bytes),
            None => Err(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            }),
        }
    }

    fn ensure_folded_read_allowed(&self, allow_folded: bool) -> Result<(), PackError> {
        let layout = self.experts.as_ref().ok_or(PackError::NoExpertLayout)?;
        if layout.hadamard_folded && !allow_folded {
            return Err(PackError::UnsupportedExpertLayout {
                message: "native experts v5 blobs are Hadamard-folded; apply the activation-side rotation before reading them, or call the explicit raw reader"
                    .to_string(),
            });
        }
        Ok(())
    }

    /// Read a byte window from one expert blob in `experts.bin` without loading the layer.
    ///
    /// v5 Hadamard-folded blobs are refused: the caller has to handle the
    /// activation rotation first. [`Self::read_expert_blob_range_raw`] is the
    /// explicit escape hatch for callers that already apply that rotation.
    pub fn read_expert_blob_range(
        &self,
        layer: usize,
        expert: usize,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        self.read_expert_blob_range_inner(layer, expert, offset, out, false)
    }

    /// Raw v5 read; the caller is responsible for applying the rotation
    /// described by the sibling `hadamard.txt` before using the bytes.
    pub fn read_expert_blob_range_raw(
        &self,
        layer: usize,
        expert: usize,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        self.read_expert_blob_range_inner(layer, expert, offset, out, true)
    }

    fn read_expert_blob_range_inner(
        &self,
        layer: usize,
        expert: usize,
        offset: u64,
        out: &mut [u8],
        allow_folded: bool,
    ) -> Result<(), PackError> {
        let blob_len = self.expert_blob_len(layer, expert)?;
        self.ensure_folded_read_allowed(allow_folded)?;
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "expert blob range",
        })?;
        if end > blob_len {
            return Err(PackError::RangeOutOfBounds {
                what: format!("expert blob ({layer},{expert})"),
                offset,
                length,
                available: blob_len,
            });
        }
        let layout = self.experts.as_ref().ok_or(PackError::NoExpertLayout)?;
        let layer_entry = &layout.layers[layer];
        let expert_index =
            (expert as u64)
                .checked_mul(layer_entry.blob_bytes)
                .ok_or(PackError::SizeOverflow {
                    context: "expert blob index",
                })?;
        let absolute = layer_entry
            .offset
            .checked_add(expert_index)
            .and_then(|base| base.checked_add(offset))
            .ok_or(PackError::SizeOverflow {
                context: "expert blob absolute offset",
            })?;
        let file = self.files[PackFileId::Experts.index()]
            .as_ref()
            .ok_or(PackError::ExpertsUnavailable)?;
        file.read_exact_at(absolute, out)
    }

    /// Read one complete expert blob from `experts.bin`. v5 is refused.
    pub fn read_expert_blob(&self, layer: usize, expert: usize) -> Result<Vec<u8>, PackError> {
        let length = usize::try_from(self.expert_blob_len(layer, expert)?).map_err(|_| {
            PackError::SizeOverflow {
                context: "expert blob allocation",
            }
        })?;
        let mut bytes = vec![0u8; length];
        self.read_expert_blob_range(layer, expert, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Read one complete v5 expert blob without applying its rotation.
    pub fn read_expert_blob_raw(&self, layer: usize, expert: usize) -> Result<Vec<u8>, PackError> {
        let length = usize::try_from(self.expert_blob_len(layer, expert)?).map_err(|_| {
            PackError::SizeOverflow {
                context: "expert blob allocation",
            }
        })?;
        let mut bytes = vec![0u8; length];
        self.read_expert_blob_range_raw(layer, expert, 0, &mut bytes)?;
        Ok(bytes)
    }

    fn resolved_role_shards<'a>(&'a self, layer_entry: &'a ExpertLayer) -> [Option<&'a str>; 3] {
        let default = self
            .experts
            .as_ref()
            .and_then(|layout| layout.default_source_shard.as_deref());
        match layer_entry.source_shard.as_deref() {
            Some(shard) if shard.contains(',') => {
                let mut parts = shard.split(',');
                let mut resolved = [None; 3];
                for slot in &mut resolved {
                    let part = parts.next().unwrap_or("");
                    *slot = if part.is_empty() { default } else { Some(part) };
                }
                resolved
            }
            Some(shard) => [Some(shard), Some(shard), Some(shard)],
            None => [default, default, default],
        }
    }

    /// Resolve one expert's projection slice in its original GGUF shard(s).
    ///
    /// Native IQ3 packs may be published without `experts.bin`; the v3/v4
    /// table then keeps absolute gate/up/down offsets (the shard's data
    /// section start is already included). The returned offset is for this
    /// expert: `role_start + expert * per_expert_role_bytes`.
    pub fn expert_role_source(
        &self,
        layer: usize,
        expert: usize,
        role: ExpertRole,
    ) -> Result<ExpertSourceSlice, PackError> {
        let layout = self.experts.as_ref().ok_or(PackError::NoExpertLayout)?;
        if layer >= layout.n_layers || expert >= layout.n_experts {
            return Err(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            });
        }
        if layout.entries.is_some() {
            return Err(PackError::UnsupportedExpertLayout {
                message: "per-expert v6 table offsets refer to an external model container"
                    .to_string(),
            });
        }
        let layer_entry = layout
            .layers
            .get(layer)
            .ok_or(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            })?;
        let (Some(gate_off), Some(up_off), Some(down_off)) = (
            layer_entry.gate_off,
            layer_entry.up_off,
            layer_entry.down_off,
        ) else {
            return Err(PackError::UnsupportedExpertLayout {
                message: "this expert row carries no source GGUF offsets".to_string(),
            });
        };
        let shards = self.resolved_role_shards(layer_entry);
        if shards[0] != shards[1] || shards[1] != shards[2] {
            return Err(PackError::UnsupportedExpertLayout {
                message: "per-role source shards differ; slice lengths cannot be derived from the table without role widths"
                    .to_string(),
            });
        }
        let n_experts = layout.n_experts as u64;
        let gate_span =
            up_off
                .checked_sub(gate_off)
                .ok_or_else(|| PackError::UnsupportedExpertLayout {
                    message: "gate/up source offsets are not ordered".to_string(),
                })?;
        let up_span =
            down_off
                .checked_sub(up_off)
                .ok_or_else(|| PackError::UnsupportedExpertLayout {
                    message: "up/down source offsets are not ordered".to_string(),
                })?;
        if !gate_span.is_multiple_of(n_experts) || !up_span.is_multiple_of(n_experts) {
            return Err(PackError::UnsupportedExpertLayout {
                message: "source role spans are not multiples of n_expert".to_string(),
            });
        }
        let per_gate = gate_span / n_experts;
        let per_up = up_span / n_experts;
        let per_down = layer_entry
            .blob_bytes
            .checked_sub(per_gate)
            .and_then(|value| value.checked_sub(per_up))
            .ok_or_else(|| PackError::UnsupportedExpertLayout {
                message: "source role widths exceed blob_bytes".to_string(),
            })?;
        if per_gate == 0 || per_up == 0 || per_down == 0 {
            return Err(PackError::UnsupportedExpertLayout {
                message: "source role widths must be positive".to_string(),
            });
        }
        let (role_start, role_bytes) = match role {
            ExpertRole::Gate => (gate_off, per_gate),
            ExpertRole::Up => (up_off, per_up),
            ExpertRole::Down => (down_off, per_down),
        };
        let delta = (expert as u64)
            .checked_mul(role_bytes)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role offset",
            })?;
        let offset = role_start
            .checked_add(delta)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role offset",
            })?;
        Ok(ExpertSourceSlice {
            shard: shards[role.index()].map(str::to_string),
            offset,
            bytes: role_bytes,
        })
    }

    /// Resolve one expert role using an explicit role width. This supports
    /// unordered source offsets and per-role source shards; the width comes
    /// from quantization geometry (dtype and hidden/intermediate dimensions).
    pub fn expert_role_source_with_width(
        &self,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        role_bytes: u64,
    ) -> Result<ExpertSourceSlice, PackError> {
        let layout = self.experts.as_ref().ok_or(PackError::NoExpertLayout)?;
        if layer >= layout.n_layers || expert >= layout.n_experts {
            return Err(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            });
        }
        if layout.entries.is_some() {
            return Err(PackError::UnsupportedExpertLayout {
                message: "per-expert v6 table offsets refer to an external model container"
                    .to_string(),
            });
        }
        if role_bytes == 0 {
            return Err(PackError::InvalidNativeExperts {
                line: 0,
                message: "source role width must be positive".to_string(),
            });
        }
        let layer_entry = layout
            .layers
            .get(layer)
            .ok_or(PackError::InvalidExpertIndex {
                layer,
                expert,
                n_layers: layout.n_layers,
                n_experts: layout.n_experts,
            })?;
        let role_start = match role {
            ExpertRole::Gate => layer_entry.gate_off,
            ExpertRole::Up => layer_entry.up_off,
            ExpertRole::Down => layer_entry.down_off,
        }
        .ok_or_else(|| PackError::UnsupportedExpertLayout {
            message: "this expert row carries no source GGUF offsets".to_string(),
        })?;
        let shards = self.resolved_role_shards(layer_entry);
        let delta = (expert as u64)
            .checked_mul(role_bytes)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role offset",
            })?;
        let offset = role_start
            .checked_add(delta)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role offset",
            })?;
        Ok(ExpertSourceSlice {
            shard: shards[role.index()].map(str::to_string),
            offset,
            bytes: role_bytes,
        })
    }

    /// Read a byte window from one expert role using an explicit role width.
    pub fn read_expert_role_range_with_width(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        role_bytes: u64,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        if self
            .experts
            .as_ref()
            .is_some_and(|layout| layout.hadamard_folded)
        {
            return Err(PackError::UnsupportedExpertLayout {
                message: "v5 Hadamard-folded source slices need the activation-side rotation"
                    .to_string(),
            });
        }
        self.read_expert_role_range_with_width_raw(
            source_dir, layer, expert, role, role_bytes, offset, out,
        )
    }

    /// Raw width-based source-role reader; callers own any Hadamard rotation.
    pub fn read_expert_role_range_with_width_raw(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        role_bytes: u64,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        let slice = self.expert_role_source_with_width(layer, expert, role, role_bytes)?;
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "expert source role range",
        })?;
        if end > slice.bytes {
            return Err(PackError::RangeOutOfBounds {
                what: format!("expert source ({layer},{expert}) {}", role.as_str()),
                offset,
                length,
                available: slice.bytes,
            });
        }
        let shard = slice
            .shard
            .ok_or_else(|| PackError::UnsupportedExpertLayout {
                message: "source role has no shard file name".to_string(),
            })?;
        let path = source_dir.as_ref().join(shard);
        let mut file = File::open(&path).map_err(|source| PackError::Io {
            path: path.clone(),
            message: source.to_string(),
        })?;
        let absolute = slice
            .offset
            .checked_add(offset)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role file offset",
            })?;
        file.seek(SeekFrom::Start(absolute))
            .map_err(|source| PackError::Io {
                path: path.clone(),
                message: source.to_string(),
            })?;
        file.read_exact(out).map_err(|source| PackError::Io {
            path,
            message: source.to_string(),
        })
    }

    /// Read a complete source role using an explicit role width.
    pub fn read_expert_role_with_width(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        role_bytes: u64,
    ) -> Result<Vec<u8>, PackError> {
        if self
            .experts
            .as_ref()
            .is_some_and(|layout| layout.hadamard_folded)
        {
            return Err(PackError::UnsupportedExpertLayout {
                message: "v5 Hadamard-folded source slices need the activation-side rotation"
                    .to_string(),
            });
        }
        self.read_expert_role_with_width_raw(source_dir, layer, expert, role, role_bytes)
    }

    /// Raw width-based complete source-role reader.
    pub fn read_expert_role_with_width_raw(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        role_bytes: u64,
    ) -> Result<Vec<u8>, PackError> {
        let slice = self.expert_role_source_with_width(layer, expert, role, role_bytes)?;
        let length = usize::try_from(slice.bytes).map_err(|_| PackError::SizeOverflow {
            context: "expert source role allocation",
        })?;
        let mut bytes = vec![0u8; length];
        self.read_expert_role_range_with_width_raw(
            source_dir, layer, expert, role, role_bytes, 0, &mut bytes,
        )?;
        Ok(bytes)
    }

    /// Read a byte window from one expert's projection slice in its source
    /// GGUF shard under `source_dir` (the directory holding the shard files).
    pub fn read_expert_role_range(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        if self
            .experts
            .as_ref()
            .is_some_and(|layout| layout.hadamard_folded)
        {
            return Err(PackError::UnsupportedExpertLayout {
                message: "v5 Hadamard-folded source slices need the activation-side rotation"
                    .to_string(),
            });
        }
        self.read_expert_role_range_raw(source_dir, layer, expert, role, offset, out)
    }

    /// Read a source-role slice without checking whether a v5 sidecar says the
    /// bytes are Hadamard-folded. Callers must apply the matching activation
    /// rotation before using the bytes.
    pub fn read_expert_role_range_raw(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), PackError> {
        let slice = self.expert_role_source(layer, expert, role)?;
        let length = out.len() as u64;
        let end = offset.checked_add(length).ok_or(PackError::SizeOverflow {
            context: "expert source role range",
        })?;
        if end > slice.bytes {
            return Err(PackError::RangeOutOfBounds {
                what: format!("expert source ({layer},{expert}) {}", role.as_str()),
                offset,
                length,
                available: slice.bytes,
            });
        }
        let shard = slice
            .shard
            .ok_or_else(|| PackError::UnsupportedExpertLayout {
                message: "no source shard name is recorded for this expert row".to_string(),
            })?;
        let shard_path = safe_shard_path(source_dir.as_ref(), &shard)?;
        let absolute = slice
            .offset
            .checked_add(offset)
            .ok_or(PackError::SizeOverflow {
                context: "expert source role absolute offset",
            })?;
        let mut file = File::open(&shard_path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                PackError::MissingFile {
                    path: shard_path.clone(),
                }
            } else {
                PackError::Io {
                    path: shard_path.clone(),
                    message: error.to_string(),
                }
            }
        })?;
        let file_len = file
            .metadata()
            .map_err(|error| PackError::Io {
                path: shard_path.clone(),
                message: error.to_string(),
            })?
            .len();
        if absolute
            .checked_add(length)
            .is_none_or(|end| end > file_len)
        {
            return Err(PackError::RangeOutOfBounds {
                what: format!("source shard {}", shard_path.display()),
                offset: absolute,
                length,
                available: file_len,
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        file.seek(SeekFrom::Start(absolute))
            .map_err(|error| PackError::Io {
                path: shard_path.clone(),
                message: error.to_string(),
            })?;
        file.read_exact(out).map_err(|error| PackError::Io {
            path: shard_path,
            message: error.to_string(),
        })
    }

    /// Read one complete expert projection slice from its source shard.
    pub fn read_expert_role(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
    ) -> Result<Vec<u8>, PackError> {
        let slice = self.expert_role_source(layer, expert, role)?;
        let length = usize::try_from(slice.bytes).map_err(|_| PackError::SizeOverflow {
            context: "expert source role allocation",
        })?;
        let mut bytes = vec![0u8; length];
        self.read_expert_role_range(source_dir, layer, expert, role, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Raw source-role reader for v5 Hadamard-folded bytes; callers own the
    /// rotation step.
    pub fn read_expert_role_raw(
        &self,
        source_dir: impl AsRef<Path>,
        layer: usize,
        expert: usize,
        role: ExpertRole,
    ) -> Result<Vec<u8>, PackError> {
        let slice = self.expert_role_source(layer, expert, role)?;
        let length = usize::try_from(slice.bytes).map_err(|_| PackError::SizeOverflow {
            context: "expert source role allocation",
        })?;
        let mut bytes = vec![0u8; length];
        self.read_expert_role_range_raw(source_dir, layer, expert, role, 0, &mut bytes)?;
        Ok(bytes)
    }

    fn file_for(&self, file: PackFileId) -> Result<&PackFile, PackError> {
        self.files[file.index()]
            .as_ref()
            .ok_or_else(|| PackError::MissingFile {
                path: self.root.join(file.file_name()),
            })
    }
}

fn safe_shard_path(source_dir: &Path, shard: &str) -> Result<PathBuf, PackError> {
    let relative = Path::new(shard);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return Err(PackError::UnsupportedExpertLayout {
            message: format!("source shard name {shard:?} is not a plain relative file name"),
        });
    }
    Ok(source_dir.join(relative))
}

type IndexTables = (PackIndexInfo, Vec<PackTensor>, HashMap<String, usize>);

fn parse_index(path: &Path) -> Result<IndexTables, PackError> {
    let text = fs::read_to_string(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            PackError::MissingFile {
                path: path.to_path_buf(),
            }
        } else {
            PackError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            }
        }
    })?;
    let text = text.trim_start_matches('\u{feff}');
    let mut version: Option<u32> = None;
    let mut align: Option<u64> = None;
    let mut pool: Option<u64> = None;
    let mut declared_tensors: Option<usize> = None;
    for (line_index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if !line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.trim_start_matches('#').split_whitespace().collect();
        if version.is_none() {
            for pair in tokens.windows(2) {
                if pair[0] == "index" {
                    if let Some(number) = pair[1].strip_prefix('v') {
                        if let Ok(parsed) = number.parse::<u32>() {
                            version = Some(parsed);
                            break;
                        }
                    }
                }
            }
        }
        for pair in tokens.windows(2) {
            match pair[0] {
                "align" => {
                    align = Some(pair[1].parse::<u64>().map_err(|_| {
                        PackError::InvalidIndexHeader {
                            message: format!(
                                "align value {:?} at line {} is not an integer",
                                pair[1],
                                line_index + 1
                            ),
                        }
                    })?);
                }
                "pool" => {
                    pool = Some(pair[1].parse::<u64>().map_err(|_| {
                        PackError::InvalidIndexHeader {
                            message: format!(
                                "pool value {:?} at line {} is not an integer",
                                pair[1],
                                line_index + 1
                            ),
                        }
                    })?);
                }
                "tensors" => {
                    let value =
                        pair[1]
                            .parse::<u64>()
                            .map_err(|_| PackError::InvalidIndexHeader {
                                message: format!(
                                    "tensors value {:?} at line {} is not an integer",
                                    pair[1],
                                    line_index + 1
                                ),
                            })?;
                    declared_tensors =
                        Some(usize::try_from(value).map_err(|_| PackError::SizeOverflow {
                            context: "declared tensor count",
                        })?);
                }
                _ => {}
            }
        }
    }
    let version = version.ok_or_else(|| PackError::InvalidIndexHeader {
        message: "missing pack index version marker".to_string(),
    })?;
    if version != 3 && version != 4 {
        return Err(PackError::UnsupportedIndexVersion { version });
    }
    let align = align.ok_or_else(|| PackError::InvalidIndexHeader {
        message: "missing align header field".to_string(),
    })?;
    if align == 0 {
        return Err(PackError::InvalidIndexHeader {
            message: "align must be positive".to_string(),
        });
    }
    let pool = pool.ok_or_else(|| PackError::InvalidIndexHeader {
        message: "missing pool header field".to_string(),
    })?;
    let declared_tensors = declared_tensors.ok_or_else(|| PackError::InvalidIndexHeader {
        message: "missing tensors header field".to_string(),
    })?;
    let mut tensors = Vec::new();
    let mut by_name = HashMap::new();
    for (line_index, raw) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        // v4 may mix 20-column rows (with ne2) and 19-column rows whose ne2
        // is implicitly 0, so packs without 3-D tensors stay readable.
        let row_is_v4_with_ne2 = version == 4 && fields.len() == 20;
        let row_is_19 = fields.len() == 19;
        if !row_is_19 && !row_is_v4_with_ne2 {
            return Err(PackError::InvalidRow {
                line: line_number,
                message: format!(
                    "expected 19 columns (or 20 with ne2 for index v4) for index v{version}, got {}",
                    fields.len()
                ),
            });
        }
        let name = fields[0].to_string();
        let file_number = parse_u64_field(&fields, 1, "file", line_number)?;
        let file = PackFileId::from_number(file_number).ok_or_else(|| PackError::InvalidField {
            line: line_number,
            column: "file",
            value: file_number.to_string(),
            message: "file id must be 0..=3".to_string(),
        })?;
        let kind = parse_u64_field(&fields, 2, "kind", line_number)?;
        if kind > u64::from(u8::MAX) {
            return Err(PackError::UnsupportedTensorKind { name, kind });
        }
        let kind = kind as u8;
        let src_offset = parse_u64_field(&fields, 3, "src_off", line_number)?;
        let src_bytes = parse_u64_field(&fields, 4, "src_bytes", line_number)?;
        let dst_offset = parse_u64_field(&fields, 5, "dst_off", line_number)?;
        let dst_bytes = parse_u64_field(&fields, 6, "dst_bytes", line_number)?;
        let ne0 = parse_u64_field(&fields, 7, "ne0", line_number)?;
        let ne1 = parse_u64_field(&fields, 8, "ne1", line_number)?;
        let mut offset = 9usize;
        let ne2 = if row_is_v4_with_ne2 {
            let value = parse_u64_field(&fields, offset, "ne2", line_number)?;
            offset += 1;
            value
        } else {
            0
        };
        let code_bits = parse_u64_field(&fields, offset, "code_bits", line_number)?;
        offset += 1;
        let code_bias = parse_i64_field(&fields, offset, "code_bias", line_number)?;
        offset += 1;
        let group_elems = parse_u64_field(&fields, offset, "group_elems", line_number)?;
        offset += 1;
        let codebook = u8::from(parse_bool_field(&fields, offset, "codebook", line_number)?);
        offset += 1;
        let has_offset = parse_bool_field(&fields, offset, "has_offset", line_number)?;
        offset += 1;
        let codes_bytes = parse_u64_field(&fields, offset, "codes_bytes", line_number)?;
        offset += 1;
        let scales_bytes = parse_u64_field(&fields, offset, "scales_bytes", line_number)?;
        offset += 1;
        let offset_bytes = parse_u64_field(&fields, offset, "offset_bytes", line_number)?;
        offset += 1;
        let scales_fp16 = parse_bool_field(&fields, offset, "scales_fp16", line_number)?;
        offset += 1;
        let act_kind = parse_u64_field(&fields, offset, "act_kind", line_number)?;
        let tensor = PackTensor {
            name,
            file,
            kind,
            src_offset,
            src_bytes,
            dst_offset,
            dst_bytes,
            ne0,
            ne1,
            ne2,
            code_bits: u32::try_from(code_bits).map_err(|_| PackError::InvalidField {
                line: line_number,
                column: "code_bits",
                value: code_bits.to_string(),
                message: "does not fit u32".to_string(),
            })?,
            code_bias,
            group_elems,
            codebook,
            has_offset,
            codes_bytes,
            scales_bytes,
            offset_bytes,
            scales_fp16,
            offsets_fp16: false,
            act_kind,
        };
        if !tensor.dst_offset.is_multiple_of(align) {
            return Err(PackError::InvalidTensorLayout {
                name: tensor.name.clone(),
                message: format!("dst_off {} is not aligned to {}", tensor.dst_offset, align),
            });
        }
        if by_name.insert(tensor.name.clone(), tensors.len()).is_some() {
            return Err(PackError::DuplicateTensor { name: tensor.name });
        }
        tensors.push(tensor);
    }
    if tensors.len() != declared_tensors {
        return Err(PackError::InvalidIndexHeader {
            message: format!(
                "header declares {declared_tensors} tensors but index contains {}",
                tensors.len()
            ),
        });
    }
    Ok((
        PackIndexInfo {
            version,
            align,
            pool_bytes: pool,
            tensor_count: tensors.len(),
        },
        tensors,
        by_name,
    ))
}

/// Apply per-tensor manifest widths (notably `offsets_fp16`) and check
/// manifest/index agreement for the flags the index does carry.
fn apply_manifest_tensor_metadata(
    tensors: &mut [PackTensor],
    manifest: Option<&Value>,
) -> Result<(), PackError> {
    let Some(manifest) = manifest else {
        return Ok(());
    };
    let Some(entries) = manifest.get("tensors") else {
        return Ok(());
    };
    let Some(object) = entries.as_object() else {
        return Err(PackError::InvalidManifest {
            message: "manifest tensors must be an object".to_string(),
        });
    };
    for (name, entry) in object {
        let Some(tensor) = tensors.iter_mut().find(|tensor| tensor.name == *name) else {
            return Err(PackError::ManifestMismatch {
                message: format!("manifest lists tensor {name} that is not in index.txt"),
            });
        };
        let Some(entry) = entry.as_object() else {
            return Err(PackError::InvalidManifest {
                message: format!("manifest tensor {name} must be an object"),
            });
        };
        if let Some(value) = entry.get("scales_fp16") {
            let flag = value.as_bool().ok_or_else(|| PackError::InvalidManifest {
                message: format!("manifest tensor {name} scales_fp16 must be a boolean"),
            })?;
            if flag != tensor.scales_fp16 {
                return Err(PackError::ManifestMismatch {
                    message: format!(
                        "manifest tensor {name} scales_fp16 {flag} does not match index {}",
                        tensor.scales_fp16
                    ),
                });
            }
        }
        if let Some(value) = entry.get("offsets_fp16") {
            let flag = value.as_bool().ok_or_else(|| PackError::InvalidManifest {
                message: format!("manifest tensor {name} offsets_fp16 must be a boolean"),
            })?;
            if flag && !tensor.has_offset {
                return Err(PackError::InvalidManifest {
                    message: format!(
                        "manifest tensor {name} offsets_fp16 is set without an offset plane"
                    ),
                });
            }
            if flag && tensor.offset_bytes == 0 {
                return Err(PackError::InvalidManifest {
                    message: format!(
                        "manifest tensor {name} offsets_fp16 is set without offset bytes"
                    ),
                });
            }
            tensor.offsets_fp16 = flag;
        }
    }
    Ok(())
}

fn validate_index_pool(index: &PackIndexInfo, tensors: &[PackTensor]) -> Result<(), PackError> {
    let mut max_end = 0u64;
    for tensor in tensors {
        let end =
            tensor
                .dst_offset
                .checked_add(tensor.dst_bytes)
                .ok_or(PackError::SizeOverflow {
                    context: "tensor destination end",
                })?;
        max_end = max_end.max(end);
    }
    if max_end > index.pool_bytes {
        return Err(PackError::InvalidIndexHeader {
            message: format!(
                "declared pool {} is smaller than the largest destination end {max_end}",
                index.pool_bytes
            ),
        });
    }
    if !index.pool_bytes.is_multiple_of(index.align) {
        return Err(PackError::InvalidIndexHeader {
            message: format!(
                "pool {} is not aligned to {}",
                index.pool_bytes, index.align
            ),
        });
    }
    Ok(())
}

fn validate_tensor_row(tensor: &PackTensor) -> Result<(), PackError> {
    if tensor.src_bytes == 0 && tensor.dst_bytes == 0 {
        if tensor.kind != 0 {
            return Err(PackError::InvalidTensorLayout {
                name: tensor.name.clone(),
                message: format!(
                    "zero-length destination/source is only valid for external kind 0, got kind {}",
                    tensor.kind
                ),
            });
        }
        return Ok(());
    }
    if tensor.src_bytes == 0 || tensor.dst_bytes == 0 {
        return Err(PackError::InvalidTensorLayout {
            name: tensor.name.clone(),
            message: "one of src_bytes/dst_bytes is zero while the other is non-zero".to_string(),
        });
    }
    match tensor.kind {
        0 => {
            if tensor.code_bits == 0 {
                if tensor.src_bytes != tensor.dst_bytes {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "kind 0 float/verbatim row has src_bytes {} != dst_bytes {}",
                            tensor.src_bytes, tensor.dst_bytes
                        ),
                    });
                }
            } else {
                if !matches!(tensor.code_bits, 1 | 2 | 4 | 8) {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row has unsupported code_bits {}",
                            tensor.code_bits
                        ),
                    });
                }
                if tensor.ne0 == 0 || tensor.ne1 == 0 {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row needs positive ne0/ne1, got {}x{}",
                            tensor.ne0, tensor.ne1
                        ),
                    });
                }
                if tensor.group_elems == 0 || !tensor.ne0.is_multiple_of(tensor.group_elems) {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row ne0 {} is not divisible by group_elems {}",
                            tensor.ne0, tensor.group_elems
                        ),
                    });
                }
                let groups = tensor.ne0 / tensor.group_elems;
                let elements =
                    tensor
                        .ne0
                        .checked_mul(tensor.ne1)
                        .ok_or(PackError::SizeOverflow {
                            context: "quantized element count",
                        })?;
                let expected_codes = elements.checked_mul(u64::from(tensor.code_bits)).ok_or(
                    PackError::SizeOverflow {
                        context: "quantized codes bytes",
                    },
                )? / 8;
                if tensor.codes_bytes != expected_codes {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row codes_bytes {} != ne0*ne1*code_bits/8 = {expected_codes}",
                            tensor.codes_bytes
                        ),
                    });
                }
                let expected_planes = tensor
                    .ne1
                    .checked_mul(groups)
                    .and_then(|value| value.checked_mul(4))
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized scale plane bytes",
                    })?;
                if tensor.scales_bytes != expected_planes {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row scales_bytes {} != ne1*groups*4 = {expected_planes}",
                            tensor.scales_bytes
                        ),
                    });
                }
                let expected_destination_offset = if tensor.has_offset {
                    expected_planes
                } else {
                    0
                };
                if tensor.offset_bytes != expected_destination_offset {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 row offset_bytes {} != expected {expected_destination_offset}",
                            tensor.offset_bytes
                        ),
                    });
                }
                let source_scales = if tensor.scales_fp16 {
                    tensor.scales_bytes / 2
                } else {
                    tensor.scales_bytes
                };
                if tensor.offsets_fp16 && tensor.offset_bytes == 0 {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: "offsets_fp16 is set but the row has no offset plane".to_string(),
                    });
                }
                let source_offsets = if tensor.offsets_fp16 {
                    tensor.offset_bytes / 2
                } else {
                    tensor.offset_bytes
                };
                let expected_source = tensor
                    .codes_bytes
                    .checked_add(source_scales)
                    .and_then(|value| value.checked_add(source_offsets))
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized source layout",
                    })?;
                let expected_destination = tensor
                    .codes_bytes
                    .checked_add(tensor.scales_bytes)
                    .and_then(|value| value.checked_add(tensor.offset_bytes))
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized destination layout",
                    })?;
                if tensor.src_bytes != expected_source || tensor.dst_bytes != expected_destination {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: format!(
                            "quantized kind 0 planes give source {expected_source}/destination {expected_destination}, row has {}/{}",
                            tensor.src_bytes, tensor.dst_bytes
                        ),
                    });
                }
                if tensor.has_offset && tensor.offset_bytes == 0 {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: "has_offset is set but offset_bytes is zero".to_string(),
                    });
                }
                if !tensor.has_offset && tensor.offset_bytes != 0 {
                    return Err(PackError::InvalidTensorLayout {
                        name: tensor.name.clone(),
                        message: "has_offset is clear but offset_bytes is non-zero".to_string(),
                    });
                }
            }
        }
        1 | 3 => {
            if !tensor.dst_bytes.is_multiple_of(2) {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: format!(
                        "kind {} destination bytes {} must be even",
                        tensor.kind, tensor.dst_bytes
                    ),
                });
            }
            let expected_source =
                tensor
                    .dst_bytes
                    .checked_mul(2)
                    .ok_or(PackError::SizeOverflow {
                        context: "F32 source size",
                    })?;
            if tensor.src_bytes != expected_source {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: format!(
                        "kind {} expects src_bytes = dst_bytes * 2 = {expected_source}, got {}",
                        tensor.kind, tensor.src_bytes
                    ),
                });
            }
        }
        2 => {
            if tensor.src_bytes != tensor.dst_bytes || !tensor.dst_bytes.is_multiple_of(4) {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: "kind 2 expects equal src/dst byte counts divisible by 4".to_string(),
                });
            }
        }
        4 | 5 => {
            if tensor.src_bytes != tensor.dst_bytes || !tensor.dst_bytes.is_multiple_of(2) {
                return Err(PackError::InvalidTensorLayout {
                    name: tensor.name.clone(),
                    message: format!(
                        "kind {} expects equal even src/dst byte counts",
                        tensor.kind
                    ),
                });
            }
        }
        kind => {
            return Err(PackError::UnsupportedTensorKind {
                name: tensor.name.clone(),
                kind: u64::from(kind),
            });
        }
    }
    Ok(())
}

fn validate_tensor_file_ranges(
    root: &Path,
    tensors: &[PackTensor],
    files: &[Option<PackFile>; 4],
) -> Result<(), PackError> {
    for tensor in tensors {
        if tensor.src_bytes == 0 {
            continue;
        }
        let file = files[tensor.file.index()]
            .as_ref()
            .ok_or_else(|| PackError::MissingFile {
                path: root.join(tensor.file.file_name()),
            })?;
        let end =
            tensor
                .src_offset
                .checked_add(tensor.src_bytes)
                .ok_or(PackError::SizeOverflow {
                    context: "tensor source end",
                })?;
        if end > file.len() {
            return Err(PackError::RangeOutOfBounds {
                what: format!(
                    "tensor {} source in {}",
                    tensor.name,
                    tensor.file.file_name()
                ),
                offset: tensor.src_offset,
                length: tensor.src_bytes,
                available: file.len(),
            });
        }
    }
    Ok(())
}

fn read_f32_narrowed_range(
    file: &PackFile,
    tensor: &PackTensor,
    offset: u64,
    out: &mut [u8],
) -> Result<(), PackError> {
    if !offset.is_multiple_of(2) || !out.len().is_multiple_of(2) {
        return Err(PackError::AlignmentRequired {
            what: format!("tensor {} kind {} destination", tensor.name, tensor.kind),
            offset,
            length: out.len() as u64,
            alignment: 2,
        });
    }
    let element_offset = offset / 2;
    let elements = out.len() / 2;
    let source_bytes = elements.checked_mul(4).ok_or(PackError::SizeOverflow {
        context: "narrowed source buffer",
    })?;
    let mut source = vec![0u8; source_bytes];
    let absolute = element_offset
        .checked_mul(4)
        .and_then(|delta| tensor.src_offset.checked_add(delta))
        .ok_or(PackError::SizeOverflow {
            context: "narrowed source offset",
        })?;
    file.read_exact_at(absolute, &mut source)?;
    for index in 0..elements {
        let bits = u32::from_le_bytes([
            source[index * 4],
            source[index * 4 + 1],
            source[index * 4 + 2],
            source[index * 4 + 3],
        ]);
        let half = if tensor.kind == 1 {
            (bits >> 16) as u16
        } else {
            f32_to_f16_bits(f32::from_bits(bits))
        };
        out[index * 2..index * 2 + 2].copy_from_slice(&half.to_le_bytes());
    }
    Ok(())
}

fn read_quantized_engine_range(
    file: &PackFile,
    tensor: &PackTensor,
    offset: u64,
    out: &mut [u8],
) -> Result<(), PackError> {
    let codes_end = tensor.codes_bytes;
    let scales_end = codes_end
        .checked_add(tensor.scales_bytes)
        .ok_or(PackError::SizeOverflow {
            context: "quantized scales plane",
        })?;
    let offsets_end =
        scales_end
            .checked_add(tensor.offset_bytes)
            .ok_or(PackError::SizeOverflow {
                context: "quantized offsets plane",
            })?;
    if offsets_end != tensor.dst_bytes {
        return Err(PackError::InvalidTensorLayout {
            name: tensor.name.clone(),
            message: "quantized destination planes do not sum to dst_bytes".to_string(),
        });
    }
    let source_scales_bytes = if tensor.scales_fp16 {
        tensor.scales_bytes / 2
    } else {
        tensor.scales_bytes
    };
    let mut position = offset;
    let mut written = 0usize;
    let remaining = out.len() as u64;
    let end = position
        .checked_add(remaining)
        .ok_or(PackError::SizeOverflow {
            context: "quantized destination range",
        })?;
    if end > offsets_end {
        return Err(PackError::RangeOutOfBounds {
            what: format!("tensor {} quantized destination", tensor.name),
            offset,
            length: remaining,
            available: offsets_end,
        });
    }
    if position < codes_end {
        let segment = (codes_end - position).min(remaining - written as u64) as usize;
        if segment > 0 {
            let absolute =
                tensor
                    .src_offset
                    .checked_add(position)
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized codes offset",
                    })?;
            file.read_exact_at(absolute, &mut out[written..written + segment])?;
            written += segment;
            position += segment as u64;
        }
    }
    if written < out.len() && position < scales_end {
        let segment = (scales_end - position).min(remaining - written as u64) as usize;
        if segment > 0 {
            let scale_relative = position - codes_end;
            let scale_base =
                tensor
                    .src_offset
                    .checked_add(codes_end)
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized scales base",
                    })?;
            if tensor.scales_fp16 {
                read_widened_f16_plane(
                    file,
                    scale_base,
                    scale_relative,
                    &mut out[written..written + segment],
                )?;
            } else {
                let base =
                    scale_base
                        .checked_add(scale_relative)
                        .ok_or(PackError::SizeOverflow {
                            context: "quantized scales source",
                        })?;
                file.read_exact_at(base, &mut out[written..written + segment])?;
            }
            written += segment;
            position += segment as u64;
        }
    }
    if written < out.len() && position < offsets_end {
        let segment = (offsets_end - position).min(remaining - written as u64) as usize;
        if segment > 0 {
            let relative = position - scales_end;
            let offsets_base = tensor
                .src_offset
                .checked_add(codes_end)
                .and_then(|value| value.checked_add(source_scales_bytes))
                .ok_or(PackError::SizeOverflow {
                    context: "quantized offsets base",
                })?;
            if tensor.offsets_fp16 {
                read_widened_f16_plane(
                    file,
                    offsets_base,
                    relative,
                    &mut out[written..written + segment],
                )?;
            } else {
                let base = offsets_base
                    .checked_add(relative)
                    .ok_or(PackError::SizeOverflow {
                        context: "quantized offsets source",
                    })?;
                file.read_exact_at(base, &mut out[written..written + segment])?;
            }
            written += segment;
        }
    }
    if written != out.len() {
        return Err(PackError::InvalidTensorLayout {
            name: tensor.name.clone(),
            message: "quantized range did not fill the requested buffer".to_string(),
        });
    }
    Ok(())
}

fn read_widened_f16_plane(
    file: &PackFile,
    source_scale_base: u64,
    scale_relative_offset: u64,
    out: &mut [u8],
) -> Result<(), PackError> {
    if out.is_empty() {
        return Ok(());
    }
    let end =
        scale_relative_offset
            .checked_add(out.len() as u64)
            .ok_or(PackError::SizeOverflow {
                context: "fp16 scales range",
            })?;
    let first = scale_relative_offset / 4;
    let last = (end - 1) / 4;
    let count = last
        .checked_sub(first)
        .and_then(|value| value.checked_add(1))
        .ok_or(PackError::SizeOverflow {
            context: "fp16 scale count",
        })?;
    let count_usize = usize::try_from(count).map_err(|_| PackError::SizeOverflow {
        context: "fp16 scale buffer",
    })?;
    let source_len = count_usize.checked_mul(2).ok_or(PackError::SizeOverflow {
        context: "fp16 scale source buffer",
    })?;
    let source_offset = first
        .checked_mul(2)
        .and_then(|delta| source_scale_base.checked_add(delta))
        .ok_or(PackError::SizeOverflow {
            context: "fp16 scale source offset",
        })?;
    let mut raw = vec![0u8; source_len];
    file.read_exact_at(source_offset, &mut raw)?;
    for index in 0..count_usize {
        let bits = u16::from_le_bytes([raw[index * 2], raw[index * 2 + 1]]);
        let bytes = f16_to_f32(bits).to_le_bytes();
        let scale_index = first + index as u64;
        for byte_index in 0..4u64 {
            let destination = scale_index * 4 + byte_index;
            if destination >= scale_relative_offset && destination < end {
                out[(destination - scale_relative_offset) as usize] = bytes[byte_index as usize];
            }
        }
    }
    Ok(())
}

fn parse_u64_field(
    fields: &[&str],
    index: usize,
    column: &'static str,
    line: usize,
) -> Result<u64, PackError> {
    let token = fields.get(index).ok_or_else(|| PackError::InvalidRow {
        line,
        message: format!("missing column {column}"),
    })?;
    token.parse::<u64>().map_err(|_| PackError::InvalidField {
        line,
        column,
        value: (*token).to_string(),
        message: "expected unsigned integer".to_string(),
    })
}

fn parse_i64_field(
    fields: &[&str],
    index: usize,
    column: &'static str,
    line: usize,
) -> Result<i64, PackError> {
    let token = fields.get(index).ok_or_else(|| PackError::InvalidRow {
        line,
        message: format!("missing column {column}"),
    })?;
    token.parse::<i64>().map_err(|_| PackError::InvalidField {
        line,
        column,
        value: (*token).to_string(),
        message: "expected signed integer".to_string(),
    })
}

fn parse_bool_field(
    fields: &[&str],
    index: usize,
    column: &'static str,
    line: usize,
) -> Result<bool, PackError> {
    match parse_u64_field(fields, index, column, line)? {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(PackError::InvalidField {
            line,
            column,
            value: value.to_string(),
            message: "expected 0 or 1".to_string(),
        }),
    }
}

fn read_manifest(root: &Path) -> Result<Option<Value>, PackError> {
    let path = root.join(MANIFEST_FILE);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(PackError::Io {
                path,
                message: error.to_string(),
            });
        }
    };
    let value: Value = serde_json::from_str(&text).map_err(|error| PackError::InvalidManifest {
        message: format!("{}: {error}", path.display()),
    })?;
    if !value.is_object() {
        return Err(PackError::InvalidManifest {
            message: "manifest root must be a JSON object".to_string(),
        });
    }
    Ok(Some(value))
}

fn validate_manifest(
    manifest: &Value,
    index: &PackIndexInfo,
    files: &[Option<PackFile>; 4],
) -> Result<(), PackError> {
    if let Some(format) = manifest.get("format") {
        let family = format.as_str().ok_or_else(|| PackError::InvalidManifest {
            message: "format must be a string family marker".to_string(),
        })?;
        if family.is_empty() || !family.ends_with("-pack") {
            return Err(PackError::InvalidManifest {
                message: format!("unsupported manifest format family {family:?}"),
            });
        }
    }
    if let Some(version) = manifest.get("format_version") {
        let version = version.as_u64().ok_or_else(|| PackError::InvalidManifest {
            message: "format_version must be an unsigned integer".to_string(),
        })?;
        if version == 0 {
            return Err(PackError::InvalidManifest {
                message: "format_version must be positive".to_string(),
            });
        }
    }
    if let Some(align) = manifest.get("align").and_then(Value::as_u64) {
        if align != index.align {
            return Err(PackError::ManifestMismatch {
                message: format!(
                    "manifest align {align} does not match index align {}",
                    index.align
                ),
            });
        }
    }
    if let Some(tensors) = manifest.get("tensors") {
        let object = tensors
            .as_object()
            .ok_or_else(|| PackError::InvalidManifest {
                message: "manifest tensors must be an object".to_string(),
            })?;
        if object.len() != index.tensor_count {
            return Err(PackError::ManifestMismatch {
                message: format!(
                    "manifest lists {} tensors but index has {}",
                    object.len(),
                    index.tensor_count
                ),
            });
        }
    }
    if let Some(manifest_files) = manifest.get("files") {
        let object = manifest_files
            .as_object()
            .ok_or_else(|| PackError::InvalidManifest {
                message: "manifest files must be an object".to_string(),
            })?;
        for (name, value) in object {
            let expected = value.as_u64().ok_or_else(|| PackError::InvalidManifest {
                message: format!("manifest file size for {name} is not an unsigned integer"),
            })?;
            let Some(file_id) = file_id_for_name(name) else {
                continue;
            };
            match &files[file_id.index()] {
                Some(file) if file.len() == expected => {}
                Some(file) => {
                    return Err(PackError::ManifestMismatch {
                        message: format!(
                            "manifest declares {name} size {expected}, actual size {}",
                            file.len()
                        ),
                    });
                }
                None => {
                    return Err(PackError::ManifestMismatch {
                        message: format!(
                            "manifest declares {name} size {expected}, but the file is missing"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn file_id_for_name(name: &str) -> Option<PackFileId> {
    match name {
        DENSE_FILE => Some(PackFileId::Dense),
        EMBED_FILE => Some(PackFileId::Embedding),
        EXPERTS_FILE => Some(PackFileId::Experts),
        EXTRA_FILE => Some(PackFileId::Extra),
        _ => None,
    }
}

fn summarize_manifest(manifest: &Value) -> Result<PackManifestSummary, PackError> {
    let format_version = manifest
        .get("format_version")
        .map(|value| {
            value.as_u64().ok_or_else(|| PackError::InvalidManifest {
                message: "format_version must be an unsigned integer".to_string(),
            })
        })
        .transpose()?;
    let align = manifest
        .get("align")
        .map(|value| {
            value.as_u64().ok_or_else(|| PackError::InvalidManifest {
                message: "align must be an unsigned integer".to_string(),
            })
        })
        .transpose()?;
    let n_layers = manifest
        .get("n_layers")
        .map(|value| {
            value
                .as_u64()
                .and_then(|number| usize::try_from(number).ok())
                .ok_or_else(|| PackError::InvalidManifest {
                    message: "n_layers must fit usize".to_string(),
                })
        })
        .transpose()?;
    let n_experts_per_layer = manifest
        .get("n_experts_per_layer")
        .map(|value| {
            value
                .as_u64()
                .and_then(|number| usize::try_from(number).ok())
                .ok_or_else(|| PackError::InvalidManifest {
                    message: "n_experts_per_layer must fit usize".to_string(),
                })
        })
        .transpose()?;
    let tensor_entries = manifest
        .get("tensors")
        .map(|value| {
            value
                .as_object()
                .map(|object| object.len())
                .ok_or_else(|| PackError::InvalidManifest {
                    message: "tensors must be an object".to_string(),
                })
        })
        .transpose()?;
    Ok(PackManifestSummary {
        format_version,
        align,
        n_layers,
        n_experts_per_layer,
        tensor_entries,
    })
}

fn parse_manifest_experts(manifest: &Value) -> Result<Option<ExpertLayout>, PackError> {
    let Some(experts) = manifest.get("experts") else {
        return Ok(None);
    };
    if experts.is_null() {
        return Ok(None);
    }
    let object = experts
        .as_object()
        .ok_or_else(|| PackError::InvalidManifest {
            message: "experts must be an object".to_string(),
        })?;
    let blob_bytes = object
        .get("blob_bytes")
        .and_then(Value::as_u64)
        .filter(|&value| value > 0)
        .ok_or_else(|| PackError::InvalidManifest {
            message: "experts.blob_bytes must be a positive integer".to_string(),
        })?;
    let n_experts = manifest
        .get("n_experts_per_layer")
        .and_then(Value::as_u64)
        .filter(|&value| value > 0)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| PackError::InvalidManifest {
            message: "n_experts_per_layer must be a positive integer".to_string(),
        })?;
    let layers_value = object
        .get("layers")
        .and_then(Value::as_array)
        .ok_or_else(|| PackError::InvalidManifest {
            message: "experts.layers must be an array".to_string(),
        })?;
    if layers_value.is_empty() {
        return Err(PackError::InvalidManifest {
            message: "experts.layers must not be empty".to_string(),
        });
    }
    let mut layers = Vec::with_capacity(layers_value.len());
    let mut expected_offset = 0u64;
    for (index, layer_value) in layers_value.iter().enumerate() {
        let layer_object = layer_value
            .as_object()
            .ok_or_else(|| PackError::InvalidManifest {
                message: format!("experts.layers[{index}] must be an object"),
            })?;
        let layer = layer_object
            .get("layer")
            .and_then(Value::as_u64)
            .ok_or_else(|| PackError::InvalidManifest {
                message: format!("experts.layers[{index}].layer must be an integer"),
            })?;
        let layer = usize::try_from(layer).map_err(|_| PackError::SizeOverflow {
            context: "manifest expert layer index",
        })?;
        if layer != index {
            return Err(PackError::InvalidManifest {
                message: format!(
                    "experts.layers[{index}] declares layer {layer}, expected {index}"
                ),
            });
        }
        let offset = layer_object
            .get("offset")
            .and_then(Value::as_u64)
            .ok_or_else(|| PackError::InvalidManifest {
                message: format!("experts.layers[{index}].offset must be an integer"),
            })?;
        if offset != expected_offset {
            return Err(PackError::InvalidManifest {
                message: format!(
                    "experts.layers[{index}].offset {offset} does not match contiguous offset {expected_offset}"
                ),
            });
        }
        let layer_bytes =
            blob_bytes
                .checked_mul(n_experts as u64)
                .ok_or(PackError::SizeOverflow {
                    context: "manifest expert layer bytes",
                })?;
        expected_offset =
            expected_offset
                .checked_add(layer_bytes)
                .ok_or(PackError::SizeOverflow {
                    context: "manifest expert total bytes",
                })?;
        layers.push(ExpertLayer {
            layer,
            offset,
            blob_bytes,
            gate_up_type: 0,
            down_type: 0,
            source_shard: None,
            gate_off: None,
            up_off: None,
            down_off: None,
        });
    }
    if let Some(declared_total) = object.get("total_bytes").and_then(Value::as_u64) {
        if declared_total != expected_offset {
            return Err(PackError::InvalidManifest {
                message: format!(
                    "experts.total_bytes {declared_total} does not match layer total {expected_offset}"
                ),
            });
        }
    }
    if let Some(declared_layers) = manifest.get("n_layers").and_then(Value::as_u64) {
        if declared_layers != layers.len() as u64 {
            return Err(PackError::InvalidManifest {
                message: format!(
                    "manifest n_layers {declared_layers} does not match {} expert layers",
                    layers.len()
                ),
            });
        }
    }
    let n_layers = layers.len();
    Ok(Some(ExpertLayout {
        version: None,
        n_layers,
        n_experts,
        layers,
        entries: None,
        total_bytes: expected_offset,
        hadamard_folded: false,
        hadamard: None,
        default_source_shard: None,
    }))
}

fn read_native_experts(path: &Path) -> Result<Option<ExpertLayout>, PackError> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(PackError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            });
        }
    };
    let marker = "native experts v";
    let mut version = None;
    let mut header_n_experts = None;
    let mut header_total = None;
    let mut header_line = 0usize;
    let mut header_text = String::new();
    for (line_index, raw) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw.trim();
        if !line.starts_with('#') {
            continue;
        }
        if let Some(position) = line.find(marker) {
            let rest = &line[position + marker.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if digits.is_empty() {
                return Err(PackError::InvalidNativeExperts {
                    line: line_number,
                    message: "native experts version marker has no number".to_string(),
                });
            }
            if version.is_some() {
                return Err(PackError::InvalidNativeExperts {
                    line: line_number,
                    message: "table declares more than one native experts version marker"
                        .to_string(),
                });
            }
            version = digits.parse::<u32>().ok();
            if version.is_none() {
                return Err(PackError::InvalidNativeExperts {
                    line: line_number,
                    message: "native experts version does not fit u32".to_string(),
                });
            }
            header_line = line_number;
            header_text = line.to_string();
            let tokens: Vec<&str> = line.split_whitespace().collect();
            header_n_experts = header_number(&tokens, "n_expert");
            header_total = header_number(&tokens, "total");
        }
    }
    let version = version.ok_or_else(|| PackError::InvalidNativeExperts {
        line: 1,
        message: "missing native experts version header".to_string(),
    })?;
    let mut layout = match version {
        3..=5 => parse_layer_experts(
            &text,
            version,
            header_line,
            &header_text,
            header_n_experts,
            header_total,
        )
        .map(Some)?,
        6 => parse_per_expert_table(&text, header_n_experts).map(Some)?,
        other => return Err(PackError::UnsupportedNativeExpertsVersion { version: other }),
    };
    if let Some(layout) = &mut layout {
        if layout.hadamard_folded {
            let sidecar = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(HADAMARD_FILE);
            let geometry = parse_hadamard_sidecar(&sidecar, layout)?;
            layout.hadamard = Some(geometry);
        }
    }
    Ok(layout)
}

/// Parse the v5 Hadamard sidecar and return its validated rotation geometry.
fn parse_hadamard_sidecar(
    path: &Path,
    layout: &ExpertLayout,
) -> Result<HadamardGeometry, PackError> {
    let text = fs::read_to_string(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            PackError::InvalidExpertSidecar {
                path: path.to_path_buf(),
                message: "v5 Hadamard-folded experts need this sidecar".to_string(),
            }
        } else {
            PackError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            }
        }
    })?;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: "sidecar is empty".to_string(),
        })?;
    if !header.trim_start().starts_with('#') || !header.contains("hadamard v1") {
        return Err(PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: "first line must declare hadamard v1".to_string(),
        });
    }
    let sign_mode = if let Some(position) = header.find("sign_mode") {
        let rest = header[position + "sign_mode".len()..].trim_start();
        let token = rest
            .split(|character: char| {
                character.is_whitespace() || matches!(character, ',' | ')' | ';')
            })
            .next()
            .unwrap_or("");
        match token {
            "identity" => HadamardSignMode::Identity,
            "explicit" => HadamardSignMode::Explicit,
            other => {
                return Err(PackError::InvalidExpertSidecar {
                    path: path.to_path_buf(),
                    message: format!("unsupported Hadamard sign_mode {other:?}"),
                });
            }
        }
    } else {
        HadamardSignMode::Identity
    };
    let mut block = None;
    let mut layers = vec![HadamardLayerFlags::default(); layout.n_layers];
    let mut covered = vec![false; layout.n_layers];
    let mut signs: Vec<HadamardSignVector> = Vec::new();
    for line in lines {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["block", value] => {
                let parsed = value
                    .parse::<u64>()
                    .ok()
                    .filter(|&value| value > 1 && value.is_power_of_two())
                    .and_then(|value| usize::try_from(value).ok());
                if parsed.is_none() {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: format!("block {value:?} is not a power of two greater than one"),
                    });
                }
                block = parsed;
            }
            ["signs", width, values @ ..] => {
                let Some(width) = width.parse::<usize>().ok().filter(|&width| width > 0) else {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: format!("signs width {width:?} is not a positive integer"),
                    });
                };
                if values.len() != width {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: format!("signs row for width {width} has {} values", values.len()),
                    });
                }
                if signs.iter().any(|vector| vector.width == width) {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: format!("duplicate signs row for width {width}"),
                    });
                }
                let values = values
                    .iter()
                    .map(|value| match *value {
                        "1" | "+1" => Ok(1i8),
                        "-1" => Ok(-1i8),
                        _ => Err(PackError::InvalidExpertSidecar {
                            path: path.to_path_buf(),
                            message: "signs row has a value other than +1/-1".to_string(),
                        }),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                signs.push(HadamardSignVector {
                    width,
                    signs: values,
                });
            }
            ["layer", layer, gate, up, down] => {
                let parse_bit = |value: &str| match value {
                    "0" => Some(false),
                    "1" => Some(true),
                    _ => None,
                };
                let layer = layer.parse::<usize>().ok();
                let gate = parse_bit(gate);
                let up = parse_bit(up);
                let down = parse_bit(down);
                let (Some(layer), Some(gate), Some(up), Some(down)) = (layer, gate, up, down)
                else {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: "layer row is malformed".to_string(),
                    });
                };
                let Some(flags) = layers.get_mut(layer) else {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: format!(
                            "layer {layer} is outside {}-layer table",
                            layout.n_layers
                        ),
                    });
                };
                if gate != up {
                    return Err(PackError::InvalidExpertSidecar {
                        path: path.to_path_buf(),
                        message: "layer row folds only one of gate/up".to_string(),
                    });
                }
                *flags = HadamardLayerFlags { gate, up, down };
                covered[layer] = true;
            }
            _ => {
                return Err(PackError::InvalidExpertSidecar {
                    path: path.to_path_buf(),
                    message: format!("unrecognized sidecar row {line:?}"),
                });
            }
        }
    }
    let Some(block_size) = block else {
        return Err(PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: "sidecar has no power-of-two block row".to_string(),
        });
    };
    if !covered.iter().any(|covered| *covered) {
        return Err(PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: "sidecar covers no expert layer".to_string(),
        });
    }
    if sign_mode == HadamardSignMode::Explicit && signs.is_empty() {
        return Err(PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: "explicit sign mode needs at least one signs row".to_string(),
        });
    }
    if let Some(vector) = signs
        .iter()
        .find(|vector| !vector.width.is_multiple_of(block_size))
    {
        return Err(PackError::InvalidExpertSidecar {
            path: path.to_path_buf(),
            message: format!(
                "signs width {} is not aligned to block {block_size}",
                vector.width
            ),
        });
    }
    Ok(HadamardGeometry {
        block_size,
        sign_mode,
        layers,
        signs,
    })
}

fn header_number(tokens: &[&str], key: &str) -> Option<u64> {
    for pair in tokens.windows(2) {
        let label = pair[0]
            .trim_matches(|character: char| !character.is_ascii_alphanumeric() && character != '_');
        if label == key {
            let digits: String = pair[1].chars().take_while(char::is_ascii_digit).collect();
            if let Ok(value) = digits.parse::<u64>() {
                return Some(value);
            }
        }
    }
    None
}

fn header_source_shard(header: &str) -> Option<String> {
    let position = header.find("absolute offsets in ")?;
    let rest = &header[position + "absolute offsets in ".len()..];
    let token = rest
        .split_whitespace()
        .next()?
        .trim_end_matches([',', ';', ')', '.']);
    if token.is_empty() {
        None
    } else {
        Some(token.to_string())
    }
}

fn parse_layer_experts(
    text: &str,
    version: u32,
    header_line: usize,
    header_text: &str,
    header_n_experts: Option<u64>,
    header_total: Option<u64>,
) -> Result<ExpertLayout, PackError> {
    let n_experts_u64 = header_n_experts.ok_or_else(|| PackError::InvalidNativeExperts {
        line: header_line,
        message: "header does not declare n_expert".to_string(),
    })?;
    let n_experts =
        usize::try_from(n_experts_u64).map_err(|_| PackError::InvalidNativeExperts {
            line: header_line,
            message: "n_expert does not fit usize".to_string(),
        })?;
    if n_experts == 0 {
        return Err(PackError::InvalidNativeExperts {
            line: header_line,
            message: "n_expert must be positive".to_string(),
        });
    }
    let default_source_shard = header_source_shard(header_text);
    let mut layers = Vec::new();
    let mut expected_offset = 0u64;
    for (line_index, raw) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        // 5-field rows are the NVFP4 form: offsets into a source GGUF are not
        // usable because experts.bin also carries the per-expert scale tails.
        let nvfp4_row = fields.len() == 5;
        if !nvfp4_row && fields.len() != 8 && fields.len() != 9 {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: format!(
                    "expected 5 fields (NVFP4 rows) or 8/9 fields, got {}",
                    fields.len()
                ),
            });
        }
        let parse = |index: usize, column: &str| -> Result<u64, PackError> {
            fields[index]
                .parse::<u64>()
                .map_err(|_| PackError::InvalidNativeExperts {
                    line: line_number,
                    message: format!("{column} {:?} is not an unsigned integer", fields[index]),
                })
        };
        let layer =
            usize::try_from(parse(0, "layer")?).map_err(|_| PackError::InvalidNativeExperts {
                line: line_number,
                message: "layer does not fit usize".to_string(),
            })?;
        if layer != layers.len() {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: format!(
                    "layer {layer} is not contiguous (expected {})",
                    layers.len()
                ),
            });
        }
        let gu_type = parse(1, "gu_type")?;
        let d_type = parse(2, "d_type")?;
        let offset = parse(3, "offset")?;
        let blob_bytes = parse(4, "blob_bytes")?;
        if blob_bytes == 0 {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: "blob_bytes must be positive".to_string(),
            });
        }
        let (gate_off, up_off, down_off, source_shard) = if nvfp4_row {
            (None, None, None, None)
        } else {
            let gate_off = parse(5, "gate_off")?;
            let up_off = parse(6, "up_off")?;
            let down_off = parse(7, "down_off")?;
            let source_shard = fields.get(8).map(|value| (*value).to_string());
            if let Some(shard) = &source_shard {
                if shard.contains(',') && shard.split(',').count() != 3 {
                    return Err(PackError::InvalidNativeExperts {
                        line: line_number,
                        message: "per-role shard column must name gate,up,down".to_string(),
                    });
                }
                if shard.is_empty() {
                    return Err(PackError::InvalidNativeExperts {
                        line: line_number,
                        message: "shard column must not be empty".to_string(),
                    });
                }
            }
            let per_role_shards = source_shard
                .as_deref()
                .is_some_and(|value| value.contains(','));
            // Source role offsets are independent absolute offsets and need
            // not be ordered gate < up < down. Widths are derived by the
            // caller from quantization geometry when reading source roles.
            (Some(gate_off), Some(up_off), Some(down_off), source_shard)
        };
        if offset != expected_offset {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: format!(
                    "layer offset {offset} does not match contiguous offset {expected_offset}"
                ),
            });
        }
        let layer_bytes = blob_bytes
            .checked_mul(n_experts_u64)
            .ok_or(PackError::SizeOverflow {
                context: "native experts layer bytes",
            })?;
        expected_offset =
            expected_offset
                .checked_add(layer_bytes)
                .ok_or(PackError::SizeOverflow {
                    context: "native experts total bytes",
                })?;
        let gu_type = u32::try_from(gu_type).map_err(|_| PackError::InvalidNativeExperts {
            line: line_number,
            message: "gu_type does not fit u32".to_string(),
        })?;
        let down_type = u32::try_from(d_type).map_err(|_| PackError::InvalidNativeExperts {
            line: line_number,
            message: "d_type does not fit u32".to_string(),
        })?;
        layers.push(ExpertLayer {
            layer,
            offset,
            blob_bytes,
            gate_up_type: gu_type,
            down_type,
            source_shard,
            gate_off,
            up_off,
            down_off,
        });
    }
    if layers.is_empty() {
        return Err(PackError::InvalidNativeExperts {
            line: header_line,
            message: "table has no layer rows".to_string(),
        });
    }
    if let Some(declared_total) = header_total {
        if declared_total != expected_offset {
            return Err(PackError::InvalidNativeExperts {
                line: header_line,
                message: format!(
                    "header total {declared_total} does not match layer total {expected_offset}"
                ),
            });
        }
    }
    let n_layers = layers.len();
    Ok(ExpertLayout {
        version: Some(version),
        n_layers,
        n_experts,
        layers,
        entries: None,
        total_bytes: expected_offset,
        hadamard_folded: version == 5,
        hadamard: None,
        default_source_shard,
    })
}

fn parse_per_expert_table(
    text: &str,
    header_n_experts: Option<u64>,
) -> Result<ExpertLayout, PackError> {
    let n_experts_u64 = header_n_experts.ok_or_else(|| PackError::InvalidNativeExperts {
        line: 1,
        message: "v6 header does not declare n_expert".to_string(),
    })?;
    let n_experts =
        usize::try_from(n_experts_u64).map_err(|_| PackError::InvalidNativeExperts {
            line: 1,
            message: "n_expert does not fit usize".to_string(),
        })?;
    if n_experts == 0 {
        return Err(PackError::InvalidNativeExperts {
            line: 1,
            message: "n_expert must be positive".to_string(),
        });
    }
    let mut entries = Vec::new();
    let mut total_bytes = 0u64;
    for (line_index, raw) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 8 || fields[0] != "sk" {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: "expected 8 fields beginning with sk".to_string(),
            });
        }
        let parse = |index: usize, column: &str| -> Result<u64, PackError> {
            fields[index]
                .parse::<u64>()
                .map_err(|_| PackError::InvalidNativeExperts {
                    line: line_number,
                    message: format!("{column} {:?} is not an unsigned integer", fields[index]),
                })
        };
        let layer =
            usize::try_from(parse(1, "layer")?).map_err(|_| PackError::InvalidNativeExperts {
                line: line_number,
                message: "layer does not fit usize".to_string(),
            })?;
        let expert =
            usize::try_from(parse(2, "expert")?).map_err(|_| PackError::InvalidNativeExperts {
                line: line_number,
                message: "expert does not fit usize".to_string(),
            })?;
        let expected_index = entries.len();
        let expected_layer = expected_index / n_experts;
        let expected_expert = expected_index % n_experts;
        if layer != expected_layer || expert != expected_expert {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: format!(
                    "entry ({layer},{expert}) is not contiguous (expected ({expected_layer},{expected_expert}))"
                ),
            });
        }
        let gu_code = parse(3, "gu_code")?;
        let dn_code = parse(4, "dn_code")?;
        if !(1..=8).contains(&gu_code) || !(1..=8).contains(&dn_code) {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: "gu_code and dn_code must be in 1..=8".to_string(),
            });
        }
        let dn_offset = parse(5, "dn_off")?;
        let body_bytes = parse(6, "body_bytes")?;
        if body_bytes == 0 || dn_offset >= body_bytes {
            return Err(PackError::InvalidNativeExperts {
                line: line_number,
                message: "body_bytes must be positive and greater than dn_off".to_string(),
            });
        }
        let flags = parse(7, "flags")?;
        total_bytes = total_bytes
            .checked_add(body_bytes)
            .ok_or(PackError::SizeOverflow {
                context: "per-expert table bytes",
            })?;
        entries.push(ExpertEntry {
            layer,
            expert,
            gu_code: gu_code as u8,
            dn_code: dn_code as u8,
            dn_offset,
            body_bytes,
            flags,
        });
    }
    if entries.is_empty() || entries.len() % n_experts != 0 {
        return Err(PackError::InvalidNativeExperts {
            line: 1,
            message: format!(
                "per-expert entry count {} is not a positive multiple of n_expert {n_experts}",
                entries.len()
            ),
        });
    }
    let n_layers = entries.len() / n_experts;
    Ok(ExpertLayout {
        version: Some(6),
        hadamard: None,
        n_layers,
        n_experts,
        layers: Vec::new(),
        entries: Some(entries),
        total_bytes,
        hadamard_folded: false,
        default_source_shard: None,
    })
}

/// `native_experts.txt` is the pack's completion marker (written last). A
/// leftover `.tmp` or expert payload bytes without either a native table or a
/// manifest-provided layout describe an unfinished pack.
fn check_expert_completion(root: &Path, manifest: Option<&Value>) -> Result<(), PackError> {
    let tmp = root.join(format!("{NATIVE_EXPERTS_FILE}.tmp"));
    if tmp.exists() {
        return Err(PackError::IncompletePack {
            message: format!("found unfinished sidecar {}", tmp.display()),
        });
    }
    let hadamard_tmp = root.join(format!("{HADAMARD_FILE}.tmp"));
    if hadamard_tmp.exists() {
        return Err(PackError::IncompletePack {
            message: format!("found unfinished sidecar {}", hadamard_tmp.display()),
        });
    }
    let native_present = root.join(NATIVE_EXPERTS_FILE).is_file();
    let experts_present = root.join(EXPERTS_FILE).is_file();
    let manifest_experts = manifest
        .and_then(|value| value.get("experts"))
        .is_some_and(|value| !value.is_null());
    if experts_present && !native_present && !manifest_experts {
        return Err(PackError::IncompletePack {
            message: format!(
                "{EXPERTS_FILE} is present but neither {NATIVE_EXPERTS_FILE} nor a manifest experts layout completes the pack"
            ),
        });
    }
    Ok(())
}

fn validate_experts_file(
    experts: &Option<ExpertLayout>,
    files: &[Option<PackFile>; 4],
) -> Result<(), PackError> {
    let Some(layout) = experts else {
        return Ok(());
    };
    if layout.version == Some(6) {
        return Ok(());
    }
    let Some(file) = files[PackFileId::Experts.index()].as_ref() else {
        return Ok(());
    };
    if file.len() < layout.total_bytes {
        return Err(PackError::RangeOutOfBounds {
            what: format!("{} expert blobs", EXPERTS_FILE),
            offset: 0,
            length: layout.total_bytes,
            available: file.len(),
        });
    }
    Ok(())
}

fn read_tokenizer(root: &Path) -> Result<Option<PackTokenizerInfo>, PackError> {
    let directory = root.join(TOKENIZER_DIR);
    let metadata = match fs::metadata(&directory) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(PackError::Io {
                path: directory,
                message: error.to_string(),
            });
        }
    };
    if !metadata.is_dir() {
        return Err(PackError::InvalidTokenizer {
            message: format!("{} is not a directory", directory.display()),
        });
    }
    let entries = fs::read_dir(&directory).map_err(|error| PackError::Io {
        path: directory.clone(),
        message: error.to_string(),
    })?;
    let mut file_count = 0usize;
    for entry in entries {
        entry.map_err(|error| PackError::Io {
            path: directory.clone(),
            message: error.to_string(),
        })?;
        file_count += 1;
    }
    Ok(Some(PackTokenizerInfo {
        has_vocab_json: directory.join("vocab.json").is_file(),
        has_chat_template: directory.join("chat_template.jinja").is_file(),
        directory,
        file_count,
    }))
}

/// Round-to-nearest-even F32 to F16 conversion used by tensor kind 3.
pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x7f_ffff;
    if exponent == 0xff {
        if fraction == 0 {
            return sign | 0x7c00;
        }
        let payload = (fraction >> 13) as u16;
        return sign | 0x7e00 | payload;
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let shift = (14 - half_exponent) as u32;
        let mantissa = fraction | 0x80_0000;
        let mut half = (mantissa >> shift) as u16;
        let remainder = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && (half & 1) != 0) {
            half = half.wrapping_add(1);
        }
        return sign | half;
    }
    let mantissa = fraction >> 13;
    let remainder = fraction & 0x1fff;
    let mut half = ((half_exponent as u16) << 10) | mantissa as u16;
    let halfway = 0x1000;
    if remainder > halfway || (remainder == halfway && (half & 1) != 0) {
        half = half.wrapping_add(1);
    }
    sign | half
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "bitinf_pack_model_{label}_{}_{}_{}",
                std::process::id(),
                stamp,
                sequence
            ));
            fs::create_dir_all(&path).expect("create temp pack directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.path.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create temp subdirectory");
            }
            fs::write(&path, bytes).expect("write temp pack file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn align_up(value: u64, align: u64) -> u64 {
        value.div_ceil(align) * align
    }

    #[allow(clippy::too_many_arguments)]
    fn simple_row(
        name: &str,
        file: u64,
        kind: u64,
        src_off: u64,
        src_bytes: u64,
        dst_off: u64,
        dst_bytes: u64,
        ne0: u64,
        ne1: u64,
    ) -> String {
        format!(
            "{name} {file} {kind} {src_off} {src_bytes} {dst_off} {dst_bytes} {ne0} {ne1} \
             0 0 0 0 0 0 0 0 0 0"
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn simple_row_v4(
        name: &str,
        file: u64,
        kind: u64,
        src_off: u64,
        src_bytes: u64,
        dst_off: u64,
        dst_bytes: u64,
        ne0: u64,
        ne1: u64,
        ne2: u64,
    ) -> String {
        format!(
            "{name} {file} {kind} {src_off} {src_bytes} {dst_off} {dst_bytes} {ne0} {ne1} {ne2} \
             0 0 0 0 0 0 0 0 0 0"
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn quantized_row(
        name: &str,
        src_off: u64,
        src_bytes: u64,
        dst_off: u64,
        dst_bytes: u64,
        ne0: u64,
        ne1: u64,
        codes_bytes: u64,
        scales_bytes: u64,
        offset_bytes: u64,
        scales_fp16: u64,
        has_offset: u64,
    ) -> String {
        format!(
            "{name} 0 0 {src_off} {src_bytes} {dst_off} {dst_bytes} {ne0} {ne1} \
             4 0 8 0 {has_offset} {codes_bytes} {scales_bytes} {offset_bytes} {scales_fp16} 0"
        )
    }

    fn index_text(version: u32, align: u64, pool: u64, rows: &[String]) -> String {
        format!(
            "# legacy pack index v{version} -- synthetic fixture\n\
             # align {align} pool {pool} tensors {}\n{}\n",
            rows.len(),
            rows.join("\n")
        )
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn lazy_dense_reads_and_tensor_kind_conversions() {
        let dir = TempDir::new("dense");
        let align = 64u64;
        let mut dense = Vec::new();
        let verbatim_off = dense.len() as u64;
        dense.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let bf16_off = dense.len() as u64;
        dense.extend_from_slice(&f32_bytes(&[1.0, -2.0]));
        let f32_off = dense.len() as u64;
        dense.extend_from_slice(&f32_bytes(&[3.5]));
        let f16_off = dense.len() as u64;
        let f16_values = [
            1.0f32,
            0.5,
            1.000_488_3,
            1.001_464_8,
            65504.0,
            6.103_515_6e-5,
            5.960_464_5e-8,
        ];
        dense.extend_from_slice(&f32_bytes(&f16_values));

        let mut dst = 0u64;
        let mut rows = Vec::new();
        rows.push(simple_row(
            "dense.verbatim",
            0,
            0,
            verbatim_off,
            8,
            dst,
            8,
            8,
            0,
        ));
        dst = align_up(dst + 8, align);
        rows.push(simple_row(
            "dense.bf16_from_f32",
            0,
            1,
            bf16_off,
            8,
            dst,
            4,
            2,
            0,
        ));
        dst = align_up(dst + 4, align);
        rows.push(simple_row("dense.f32", 0, 2, f32_off, 4, dst, 4, 1, 0));
        dst = align_up(dst + 4, align);
        rows.push(simple_row(
            "dense.f16_from_f32",
            0,
            3,
            f16_off,
            28,
            dst,
            14,
            7,
            0,
        ));
        dst = align_up(dst + 14, align);
        rows.push(simple_row("embedding.weight", 1, 2, 0, 4, dst, 4, 1, 0));
        dst = align_up(dst + 4, align);
        rows.push(simple_row("extra.weight", 3, 4, 0, 4, dst, 4, 2, 0));
        dst = align_up(dst + 4, align);
        rows.push(simple_row("native.external", 0, 0, 0, 0, dst, 0, 4, 2));
        let pool = dst;
        dir.write("index.txt", index_text(3, align, pool, &rows).as_bytes());
        dir.write("dense.bin", &dense);
        dir.write("embd.bin", &[0xaa, 0xbb, 0xcc, 0xdd]);
        dir.write("extra.bin", &[0x10, 0x20, 0x30, 0x40]);

        let model = PackModel::open(dir.path()).unwrap();
        assert_eq!(
            model.index_info(),
            &PackIndexInfo {
                version: 3,
                align,
                pool_bytes: pool,
                tensor_count: 7,
            }
        );
        assert_eq!(model.file_len(PackFileId::Dense), Some(dense.len() as u64));
        assert_eq!(model.file_len(PackFileId::Embedding), Some(4));
        assert_eq!(model.file_len(PackFileId::Extra), Some(4));
        assert_eq!(model.file_len(PackFileId::Experts), None);
        assert!(model.manifest().is_none());
        assert!(model.tokenizer().is_none());
        assert!(model.expert_layout().is_none());
        assert_eq!(model.tensor_names().count(), 7);
        assert!(!model.tensor("dense.verbatim").unwrap().is_external());
        assert!(model.tensor("native.external").unwrap().is_external());

        let mut window = [0u8; 4];
        model
            .read_tensor_raw_range("dense.verbatim", 2, &mut window)
            .unwrap();
        assert_eq!(window, [3, 4, 5, 6]);
        assert_eq!(
            model.read_tensor_raw("dense.verbatim").unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(matches!(
            model.read_tensor_raw_range("dense.verbatim", 7, &mut window),
            Err(PackError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            model.read_tensor_engine_range("dense.verbatim", 7, &mut window),
            Err(PackError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            model.read_tensor_raw_range("missing.weight", 0, &mut window),
            Err(PackError::TensorNotFound { .. })
        ));

        assert_eq!(
            model.read_tensor_engine("dense.bf16_from_f32").unwrap(),
            vec![0x80, 0x3f, 0x00, 0xc0]
        );
        assert_eq!(
            model.read_tensor_raw("dense.bf16_from_f32").unwrap(),
            f32_bytes(&[1.0, -2.0])
        );
        let mut half_window = [0u8; 2];
        model
            .read_tensor_engine_range("dense.bf16_from_f32", 2, &mut half_window)
            .unwrap();
        assert_eq!(half_window, [0x00, 0xc0]);
        assert!(matches!(
            model.read_tensor_engine_range("dense.bf16_from_f32", 1, &mut half_window),
            Err(PackError::AlignmentRequired { .. })
        ));

        assert_eq!(
            model.read_tensor_engine("dense.f32").unwrap(),
            f32_bytes(&[3.5])
        );
        let expected_f16: [u16; 7] = [0x3c00, 0x3800, 0x3c00, 0x3c02, 0x7bff, 0x0400, 0x0001];
        let mut expected_f16_bytes = Vec::new();
        for half in expected_f16 {
            expected_f16_bytes.extend_from_slice(&half.to_le_bytes());
        }
        assert_eq!(
            model.read_tensor_engine("dense.f16_from_f32").unwrap(),
            expected_f16_bytes
        );
        let mut f16_window = [0u8; 4];
        model
            .read_tensor_engine_range("dense.f16_from_f32", 2, &mut f16_window)
            .unwrap();
        assert_eq!(f16_window, [0x00, 0x38, 0x00, 0x3c]);
        assert_eq!(
            model.read_tensor_engine("embedding.weight").unwrap(),
            [0xaa, 0xbb, 0xcc, 0xdd]
        );
        assert_eq!(
            model.read_tensor_engine("extra.weight").unwrap(),
            [0x10, 0x20, 0x30, 0x40]
        );

        assert!(matches!(
            model.read_tensor_raw("native.external"),
            Err(PackError::TensorNotPacked { .. })
        ));
        assert!(matches!(
            model.read_tensor_engine("native.external"),
            Err(PackError::TensorNotPacked { .. })
        ));
        assert!(matches!(
            model.expert_blob_len(0, 0),
            Err(PackError::NoExpertLayout)
        ));
    }

    #[test]
    fn f32_to_f16_uses_nearest_even_and_handles_edge_cases() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(1.000_488_3), 0x3c00);
        assert_eq!(f32_to_f16_bits(1.001_464_8), 0x3c02);
        assert_eq!(f32_to_f16_bits(6.103_515_6e-5), 0x0400);
        assert_eq!(f32_to_f16_bits(5.960_464_5e-8), 0x0001);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        let nan = f32_to_f16_bits(f32::NAN);
        assert_eq!(nan & 0x7c00, 0x7c00);
        assert_ne!(nan & 0x03ff, 0);
        assert_eq!(f32_to_f16_bits(1.0e20), 0x7c00);
    }

    #[test]
    fn quantized_kind0_widens_fp16_scales_and_reads_planes() {
        let dir = TempDir::new("quantized");
        let align = 64u64;
        let mut dense = Vec::new();
        dense.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        dense.extend_from_slice(&0x3c00u16.to_le_bytes());
        dense.extend_from_slice(&f32_bytes(&[0.5]));
        let quant_src_bytes = dense.len() as u64;
        let quant_src_off = 0u64;
        let direct_off = dense.len() as u64;
        dense.extend_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x01]);

        let rows = vec![
            quantized_row(
                "quant.widened",
                quant_src_off,
                quant_src_bytes,
                0,
                12,
                8,
                1,
                4,
                4,
                4,
                1,
                1,
            ),
            quantized_row("quant.direct", direct_off, 8, 64, 8, 8, 1, 4, 4, 0, 0, 0),
        ];
        let pool = 128u64;
        dir.write("index.txt", index_text(3, align, pool, &rows).as_bytes());
        dir.write("dense.bin", &dense);
        let model = PackModel::open(dir.path()).unwrap();
        let expected = {
            let mut bytes = vec![0x11, 0x22, 0x33, 0x44];
            bytes.extend_from_slice(&f32_bytes(&[1.0]));
            bytes.extend_from_slice(&f32_bytes(&[0.5]));
            bytes
        };
        assert_eq!(model.read_tensor_engine("quant.widened").unwrap(), expected);
        let mut full_window = expected.clone();
        model
            .read_tensor_engine_range("quant.widened", 0, &mut full_window)
            .unwrap();
        assert_eq!(full_window, expected);
        let mut range = vec![0u8; 8];
        model
            .read_tensor_engine_range("quant.widened", 2, &mut range)
            .unwrap();
        assert_eq!(range, expected[2..10]);
        let mut range = vec![0u8; 6];
        model
            .read_tensor_engine_range("quant.widened", 3, &mut range)
            .unwrap();
        assert_eq!(range, expected[3..9]);
        let mut range = vec![0u8; 2];
        model
            .read_tensor_engine_range("quant.widened", 10, &mut range)
            .unwrap();
        assert_eq!(range, expected[10..12]);
        assert_eq!(
            model.read_tensor_engine("quant.direct").unwrap(),
            [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x01]
        );
        assert_eq!(
            model.read_tensor_raw("quant.direct").unwrap(),
            [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x01]
        );
    }

    #[test]
    fn native_experts_v3_v4_v5_tables_and_lazy_blob_reads() {
        let dir = TempDir::new("experts");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        let blobs: Vec<u8> = (0..20u8).collect();
        dir.write("experts.bin", &blobs);
        let header = |version: u32| {
            format!(
                "# legacy native experts v{version}: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 2, total 20; absolute offsets in model)\n"
            )
        };
        let rows = "0 2 3 0 4 100 102 104 shard-a\n1 5 6 8 6 200 202 206 shard-b,shard-c,shard-d\n";
        for (version, hadamard) in [(3, false), (4, false), (5, true)] {
            dir.write(
                "native_experts.txt",
                format!("{}{rows}", header(version)).as_bytes(),
            );
            if hadamard {
                dir.write(
                    "hadamard.txt",
                    b"# hadamard v1: normalized-sylvester-walsh-hadamard\nblock 4\nlayer 0 1 1 0\nlayer 1 0 0 1\n",
                );
            }
            let model = PackModel::open(dir.path()).unwrap();
            let layout = model.expert_layout().unwrap();
            assert_eq!(layout.version, Some(version));
            assert_eq!(layout.n_layers, 2);
            assert_eq!(layout.n_experts, 2);
            assert_eq!(layout.total_bytes, 20);
            assert_eq!(layout.hadamard_folded, hadamard);
            assert!(!layout.is_per_expert());
            assert_eq!(layout.layers.len(), 2);
            assert_eq!(layout.layers[0].offset, 0);
            assert_eq!(layout.layers[0].blob_bytes, 4);
            assert_eq!(layout.layers[0].gate_up_type, 2);
            assert_eq!(layout.layers[0].down_type, 3);
            assert_eq!(layout.layers[0].source_shard.as_deref(), Some("shard-a"));
            assert_eq!(layout.layers[1].offset, 8);
            assert_eq!(layout.layers[1].blob_bytes, 6);
            assert_eq!(
                layout.layers[1].source_shard.as_deref(),
                Some("shard-b,shard-c,shard-d")
            );
            assert_eq!(model.expert_blob_len(0, 1).unwrap(), 4);
            assert_eq!(model.expert_blob_len(1, 1).unwrap(), 6);
            if version == 5 {
                assert!(matches!(
                    model.read_expert_blob(0, 1),
                    Err(PackError::UnsupportedExpertLayout { .. })
                ));
                assert_eq!(model.read_expert_blob_raw(0, 1).unwrap(), [4, 5, 6, 7]);
            } else {
                assert_eq!(model.read_expert_blob(0, 1).unwrap(), [4, 5, 6, 7]);
                assert_eq!(
                    model.read_expert_blob(1, 1).unwrap(),
                    [14, 15, 16, 17, 18, 19]
                );
            }
            let mut window = [0u8; 2];
            if version == 5 {
                assert!(matches!(
                    model.read_expert_blob_range(1, 1, 2, &mut window),
                    Err(PackError::UnsupportedExpertLayout { .. })
                ));
                model
                    .read_expert_blob_range_raw(1, 1, 2, &mut window)
                    .unwrap();
            } else {
                model.read_expert_blob_range(1, 1, 2, &mut window).unwrap();
            }
            assert_eq!(window, [16, 17]);
            let out_of_bounds = if version == 5 {
                model.read_expert_blob_range_raw(1, 1, 5, &mut window)
            } else {
                model.read_expert_blob_range(1, 1, 5, &mut window)
            };
            assert!(matches!(
                out_of_bounds,
                Err(PackError::RangeOutOfBounds { .. })
            ));
            assert!(matches!(
                model.expert_blob_len(2, 0),
                Err(PackError::InvalidExpertIndex { .. })
            ));
            assert!(matches!(
                model.expert_blob_len(0, 2),
                Err(PackError::InvalidExpertIndex { .. })
            ));
        }

        dir.write(
            "native_experts.txt",
            format!("{}{rows}", header(3)).as_bytes(),
        );
        std::fs::remove_file(dir.path().join("experts.bin")).unwrap();
        let model = PackModel::open(dir.path()).unwrap();
        assert_eq!(model.expert_blob_len(0, 0).unwrap(), 4);
        assert!(matches!(
            model.read_expert_blob(0, 0),
            Err(PackError::ExpertsUnavailable)
        ));
    }

    #[test]
    fn native_experts_v6_table_is_parsed_but_blob_reads_are_explicitly_unsupported() {
        let dir = TempDir::new("experts_v6");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        dir.write(
            "native_experts.txt",
            b"# legacy native experts v6 (n_expert 2)\n\
              sk 0 0 1 1 512000 720896 0\n\
              sk 0 1 7 7 614400 868352 0\n\
              sk 1 0 3 4 884736 1392640 0\n\
              sk 1 1 4 4 1146880 1654784 0\n",
        );
        let model = PackModel::open(dir.path()).unwrap();
        let layout = model.expert_layout().unwrap();
        assert_eq!(layout.version, Some(6));
        assert_eq!(layout.n_layers, 2);
        assert_eq!(layout.n_experts, 2);
        assert!(layout.is_per_expert());
        assert!(layout.layers.is_empty());
        let entries = layout.entries.as_ref().unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(
            entries[0],
            ExpertEntry {
                layer: 0,
                expert: 0,
                gu_code: 1,
                dn_code: 1,
                dn_offset: 512000,
                body_bytes: 720896,
                flags: 0,
            }
        );
        assert_eq!(layout.total_bytes, 720896 + 868352 + 1392640 + 1654784);
        assert_eq!(entries[3].layer, 1);
        assert_eq!(entries[3].expert, 1);
        assert_eq!(
            model.expert_blob_len(0, 0).unwrap_err(),
            PackError::UnsupportedExpertLayout {
                message: "per-expert v6 table offsets refer to an external model container"
                    .to_string(),
            }
        );
        assert!(matches!(
            model.read_expert_blob(0, 0),
            Err(PackError::UnsupportedExpertLayout { .. })
        ));
        assert!(matches!(
            model.expert_blob_len(2, 0),
            Err(PackError::InvalidExpertIndex { .. })
        ));
    }

    #[test]
    fn manifest_fallback_experts_and_optional_tokenizer() {
        let dir = TempDir::new("manifest");
        dir.write(
            "index.txt",
            index_text(3, 64, 64, &[simple_row("dense.w", 0, 2, 0, 4, 0, 4, 1, 0)]).as_bytes(),
        );
        dir.write("dense.bin", &f32_bytes(&[7.25]));
        let blobs: Vec<u8> = (0..16u8).collect();
        dir.write("experts.bin", &blobs);
        dir.write(
            "manifest.json",
            br#"{
                "format_version": 1,
                "format": "bitinf-pack",
                "align": 64,
                "n_layers": 2,
                "n_experts_per_layer": 2,
                "files": {"dense.bin": 4, "experts.bin": 16},
                "tensors": {"dense.w": {"file": "dense.bin"}},
                "experts": {
                    "blob_bytes": 4,
                    "total_bytes": 16,
                    "layers": [
                        {"layer": 0, "offset": 0},
                        {"layer": 1, "offset": 8}
                    ]
                }
            }"#,
        );
        dir.write("tokenizer/vocab.json", b"{}");
        dir.write("tokenizer/chat_template.jinja", b"template");
        dir.write("tokenizer/merges.txt", b"merges");

        let model = PackModel::open(dir.path()).unwrap();
        let manifest = model.manifest().unwrap();
        assert_eq!(manifest.format_version, Some(1));
        assert_eq!(manifest.align, Some(64));
        assert_eq!(manifest.n_layers, Some(2));
        assert_eq!(manifest.n_experts_per_layer, Some(2));
        assert_eq!(manifest.tensor_entries, Some(1));
        let layout = model.expert_layout().unwrap();
        assert_eq!(layout.version, None);
        assert_eq!(layout.n_layers, 2);
        assert_eq!(layout.n_experts, 2);
        assert_eq!(layout.total_bytes, 16);
        assert_eq!(layout.layers[0].offset, 0);
        assert_eq!(layout.layers[1].offset, 8);
        assert_eq!(layout.layers[0].blob_bytes, 4);
        assert!(!layout.hadamard_folded);
        assert_eq!(model.read_expert_blob(1, 1).unwrap(), [12, 13, 14, 15]);
        let tokenizer = model.tokenizer().unwrap();
        assert_eq!(tokenizer.directory, dir.path().join("tokenizer"));
        assert_eq!(tokenizer.file_count, 3);
        assert!(tokenizer.has_vocab_json);
        assert!(tokenizer.has_chat_template);

        dir.write(
            "manifest.json",
            br#"{"align":64,"files":{"dense.bin":999}}"#,
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::ManifestMismatch { .. })
        ));
        dir.write("manifest.json", b"not json");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidManifest { .. })
        ));
        std::fs::remove_file(dir.path().join("manifest.json")).unwrap();
        std::fs::remove_file(dir.path().join("experts.bin")).unwrap();
        std::fs::remove_dir_all(dir.path().join("tokenizer")).unwrap();
        dir.write("tokenizer", b"not a directory");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidTokenizer { .. })
        ));
    }

    #[test]
    fn rejects_malformed_index_and_table_rows() {
        let dir = TempDir::new("errors");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::MissingFile { .. })
        ));

        dir.write(
            "index.txt",
            b"# legacy pack index v2 -- too old\n# align 64 pool 0 tensors 0\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::UnsupportedIndexVersion { version: 2 })
        ));

        let row = simple_row("same.weight", 0, 0, 0, 0, 0, 0, 4, 0);
        dir.write(
            "index.txt",
            index_text(3, 64, 0, &[row.clone(), row]).as_bytes(),
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::DuplicateTensor { .. })
        ));

        dir.write(
            "index.txt",
            index_text(
                3,
                64,
                0,
                &[simple_row("bad.weight", 0, 9, 0, 4, 0, 4, 4, 0)],
            )
            .as_bytes(),
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::UnsupportedTensorKind { kind: 9, .. })
        ));

        dir.write("dense.bin", &[0u8; 4]);
        dir.write(
            "index.txt",
            index_text(
                3,
                64,
                64,
                &[simple_row("short.weight", 0, 2, 2, 4, 0, 4, 1, 0)],
            )
            .as_bytes(),
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::RangeOutOfBounds { .. })
        ));

        dir.write(
            "index.txt",
            b"# legacy pack index v3 -- test\n# align 64 pool 0 tensors 1\nbad row\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidRow { line: 3, .. })
        ));

        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        dir.write(
            "native_experts.txt",
            b"# legacy native experts v2 (n_expert 2)\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::UnsupportedNativeExpertsVersion { version: 2 })
        ));
        dir.write(
            "native_experts.txt",
            b"# legacy native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 2, total 20)\n\
              0 2 3 0 4 100 200 300\n\
              1 2 3 9 4 400 500 600\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidNativeExperts { .. })
        ));
    }

    #[test]
    fn v4_index_parses_ne2_and_large_offsets_are_read_positionally() {
        let dir = TempDir::new("v4_lazy");
        let file_size = 8 * 1024 * 1024u64;
        let data_offset = file_size - 8;
        let path = dir.path().join("dense.bin");
        let mut file = File::create(&path).unwrap();
        file.set_len(file_size).unwrap();
        file.seek(SeekFrom::Start(data_offset)).unwrap();
        file.write_all(&[9, 8, 7, 6, 5, 4, 3, 2]).unwrap();
        drop(file);
        let row = simple_row_v4("big.weight", 0, 0, data_offset, 8, 0, 8, 2, 2, 2);
        dir.write("index.txt", index_text(4, 64, 64, &[row]).as_bytes());
        let model = PackModel::open(dir.path()).unwrap();
        assert_eq!(model.index_info().version, 4);
        let tensor = model.tensor("big.weight").unwrap();
        assert_eq!(tensor.ne2, 2);
        assert_eq!(model.file_len(PackFileId::Dense), Some(file_size));
        let mut window = [0u8; 3];
        model
            .read_tensor_raw_range("big.weight", 3, &mut window)
            .unwrap();
        assert_eq!(window, [6, 5, 4]);
        assert_eq!(
            model.read_tensor_engine("big.weight").unwrap(),
            [9, 8, 7, 6, 5, 4, 3, 2]
        );
    }

    #[test]
    fn v4_mixed_19_and_20_column_rows_parse_with_implicit_zero_ne2() {
        let dir = TempDir::new("v4_mixed");
        let mut dense = vec![0u8; 8];
        dense.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        dir.write("dense.bin", &dense);
        let rows = vec![
            simple_row("two.d", 0, 0, 0, 8, 0, 8, 2, 2),
            simple_row_v4("three.d", 0, 0, 8, 8, 64, 8, 2, 2, 2),
        ];
        dir.write("index.txt", index_text(4, 64, 128, &rows).as_bytes());
        let model = PackModel::open(dir.path()).unwrap();
        assert_eq!(model.index_info().version, 4);
        assert_eq!(model.tensor("two.d").unwrap().ne2, 0);
        assert_eq!(model.tensor("three.d").unwrap().ne2, 2);
        assert_eq!(model.read_tensor_engine("two.d").unwrap(), [0u8; 8]);
        assert_eq!(
            model.read_tensor_engine("three.d").unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn manifest_offsets_fp16_widens_offset_plane_and_plane_span_reports_widths() {
        let dir = TempDir::new("offset_fp16");
        let mut dense = Vec::new();
        dense.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        dense.extend_from_slice(&f32_bytes(&[2.0]));
        dense.extend_from_slice(&0x3800u16.to_le_bytes());
        let row = quantized_row(
            "q.offset16",
            0,
            dense.len() as u64,
            0,
            12,
            8,
            1,
            4,
            4,
            4,
            0,
            1,
        );
        dir.write("index.txt", index_text(3, 64, 64, &[row]).as_bytes());
        dir.write("dense.bin", &dense);
        dir.write(
            "manifest.json",
            br#"{
                "format": "bitinf-pack",
                "format_version": 1,
                "align": 64,
                "tensors": {
                    "q.offset16": {
                        "file": "dense.bin",
                        "scales_fp16": false,
                        "offsets_fp16": true
                    }
                }
            }"#,
        );
        let model = PackModel::open(dir.path()).unwrap();
        let tensor = model.tensor("q.offset16").unwrap();
        assert!(tensor.offsets_fp16);
        assert!(!tensor.scales_fp16);
        let mut expected = vec![0x11, 0x22, 0x33, 0x44];
        expected.extend_from_slice(&f32_bytes(&[2.0]));
        expected.extend_from_slice(&f32_bytes(&[0.5]));
        assert_eq!(model.read_tensor_engine("q.offset16").unwrap(), expected);
        let mut tail = [0u8; 2];
        model
            .read_tensor_engine_range("q.offset16", 10, &mut tail)
            .unwrap();
        assert_eq!(tail, expected[10..12]);
        let codes = tensor.plane_span(TensorPlane::Codes).unwrap();
        assert_eq!(
            (
                codes.source_offset,
                codes.source_bytes,
                codes.destination_offset,
                codes.destination_bytes
            ),
            (0, 4, 0, 4)
        );
        let scales = tensor.plane_span(TensorPlane::Scales).unwrap();
        assert_eq!(
            (
                scales.source_offset,
                scales.source_bytes,
                scales.destination_offset,
                scales.destination_bytes
            ),
            (4, 4, 4, 4)
        );
        let offsets = tensor.plane_span(TensorPlane::Offsets).unwrap();
        assert_eq!(
            (
                offsets.source_offset,
                offsets.source_bytes,
                offsets.destination_offset,
                offsets.destination_bytes
            ),
            (8, 2, 8, 4)
        );
    }

    #[test]
    fn iq3_native_pack_without_experts_bin_resolves_lazy_source_slices() {
        let dir = TempDir::new("iq3_source");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        let header = "# legacy native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 2, total 80; absolute offsets in model.gguf)\n";
        let rows = "0 11 12 0 20 100 108 124 shard-a.gguf\n1 11 12 40 20 200 208 224\n";
        dir.write("native_experts.txt", format!("{header}{rows}").as_bytes());
        let mut shard_a = vec![0u8; 200];
        shard_a[100..104].copy_from_slice(&[10, 11, 12, 13]);
        shard_a[104..108].copy_from_slice(&[14, 15, 16, 17]);
        shard_a[108..116].copy_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27]);
        shard_a[116..124].copy_from_slice(&[28, 29, 30, 31, 32, 33, 34, 35]);
        shard_a[124..132].copy_from_slice(&[40, 41, 42, 43, 44, 45, 46, 47]);
        shard_a[132..140].copy_from_slice(&[50, 51, 52, 53, 54, 55, 56, 57]);
        dir.write("shard-a.gguf", &shard_a);
        let mut model_gguf = vec![0u8; 300];
        model_gguf[200..204].copy_from_slice(&[60, 61, 62, 63]);
        model_gguf[208..216].copy_from_slice(&[70, 71, 72, 73, 74, 75, 76, 77]);
        model_gguf[224..232].copy_from_slice(&[80, 81, 82, 83, 84, 85, 86, 87]);
        dir.write("model.gguf", &model_gguf);

        let model = PackModel::open(dir.path()).unwrap();
        let gate = model.expert_role_source(0, 1, ExpertRole::Gate).unwrap();
        assert_eq!(gate.shard.as_deref(), Some("shard-a.gguf"));
        assert_eq!((gate.offset, gate.bytes), (104, 4));
        let up = model.expert_role_source(0, 1, ExpertRole::Up).unwrap();
        assert_eq!((up.offset, up.bytes), (116, 8));
        let down = model.expert_role_source(0, 1, ExpertRole::Down).unwrap();
        assert_eq!((down.offset, down.bytes), (132, 8));
        assert_eq!(
            model
                .read_expert_role(dir.path(), 0, 1, ExpertRole::Up)
                .unwrap(),
            [28, 29, 30, 31, 32, 33, 34, 35]
        );
        let mut window = [0u8; 3];
        model
            .read_expert_role_range(dir.path(), 0, 1, ExpertRole::Gate, 1, &mut window)
            .unwrap();
        assert_eq!(window, [15, 16, 17]);
        let default_gate = model.expert_role_source(1, 0, ExpertRole::Gate).unwrap();
        assert_eq!(default_gate.shard.as_deref(), Some("model.gguf"));
        assert_eq!((default_gate.offset, default_gate.bytes), (200, 4));
        assert_eq!(
            model
                .read_expert_role(dir.path(), 1, 0, ExpertRole::Down)
                .unwrap(),
            [80, 81, 82, 83, 84, 85, 86, 87]
        );
        let mut too_long = [0u8; 5];
        assert!(matches!(
            model.read_expert_role_range(dir.path(), 0, 0, ExpertRole::Down, 4, &mut too_long),
            Err(PackError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            model.read_expert_role(dir.path(), 2, 0, ExpertRole::Gate),
            Err(PackError::InvalidExpertIndex { .. })
        ));

        dir.write(
            "native_experts.txt",
            b"# legacy native experts v4 (n_expert 2, total 40)\n0 11 12 0 20 100 108 124 a.gguf,b.gguf,c.gguf\n",
        );
        let model = PackModel::open(dir.path()).unwrap();
        assert!(matches!(
            model.expert_role_source(0, 0, ExpertRole::Gate),
            Err(PackError::UnsupportedExpertLayout { .. })
        ));
    }

    #[test]
    fn nvfp4_five_field_rows_keep_blob_layout_without_source_offsets() {
        let dir = TempDir::new("nvfp4");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        let blobs: Vec<u8> = (0..40u8).collect();
        dir.write("experts.bin", &blobs);
        dir.write(
            "native_experts.txt",
            b"# legacy native experts v3 (n_expert 2, total 40)\n0 40 41 0 20\n",
        );
        let model = PackModel::open(dir.path()).unwrap();
        let layer = &model.expert_layout().unwrap().layers[0];
        assert_eq!(layer.blob_bytes, 20);
        assert_eq!(
            (layer.gate_off, layer.up_off, layer.down_off),
            (None, None, None)
        );
        assert_eq!(model.expert_blob_len(0, 1).unwrap(), 20);
        assert_eq!(
            model.read_expert_blob(0, 1).unwrap(),
            (20..40).collect::<Vec<u8>>()
        );
        assert!(matches!(
            model.expert_role_source(0, 0, ExpertRole::Gate),
            Err(PackError::UnsupportedExpertLayout { .. })
        ));
    }

    #[test]
    fn completion_markers_and_manifest_family_are_validated() {
        let dir = TempDir::new("completion");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        dir.write("native_experts.txt.tmp", b"partial");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::IncompletePack { .. })
        ));
        std::fs::remove_file(dir.path().join("native_experts.txt.tmp")).unwrap();

        dir.write("experts.bin", &[0u8; 4]);
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::IncompletePack { .. })
        ));
        dir.write(
            "manifest.json",
            br#"{"format":"wrong-family","tensors":{}}"#,
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidManifest { .. })
        ));
        dir.write(
            "manifest.json",
            br#"{"format":"bitinf-pack","format_version":0,"tensors":{}}"#,
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidManifest { .. })
        ));
        dir.write(
            "manifest.json",
            br#"{"format":"bitinf-pack","format_version":1,"tensors":{}}"#,
        );
        // A manifest still does not complete expert bytes without a layout.
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::IncompletePack { .. })
        ));
        std::fs::remove_file(dir.path().join("experts.bin")).unwrap();
        assert!(PackModel::open(dir.path()).is_ok());
    }

    #[test]
    fn v5_requires_a_valid_hadamard_sidecar() {
        let dir = TempDir::new("v5_sidecar");
        dir.write("index.txt", index_text(3, 64, 0, &[]).as_bytes());
        dir.write("experts.bin", &(0..40u8).collect::<Vec<u8>>());
        dir.write(
            "native_experts.txt",
            b"# legacy native experts v5 (n_expert 2, total 40)\n0 11 12 0 20 100 108 124 shard-a\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidExpertSidecar { .. })
        ));
        dir.write("hadamard.txt", b"# hadamard v1\nblock 3\nlayer 0 1 1 0\n");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidExpertSidecar { .. })
        ));
        dir.write("hadamard.txt", b"# hadamard v1\nblock 4\nlayer 0 1 0 0\n");
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidExpertSidecar { .. })
        ));
        dir.write("hadamard.txt", b"# hadamard v1\nblock 4\nlayer 0 1 1 0\n");
        let model = PackModel::open(dir.path()).unwrap();
        let layout = model.expert_layout().unwrap();
        assert!(layout.hadamard_folded);
        let geometry = layout.hadamard.as_ref().expect("parsed geometry");
        assert_eq!(geometry.block_size, 4);
        assert_eq!(geometry.sign_mode, HadamardSignMode::Identity);
        assert_eq!(
            geometry.layer(0),
            Some(HadamardLayerFlags {
                gate: true,
                up: true,
                down: false,
            })
        );
        assert!(geometry.signs.is_empty());
        // Raw path is explicit; the default read still refuses folded bytes.
        assert!(matches!(
            model.read_expert_blob(0, 0),
            Err(PackError::UnsupportedExpertLayout { .. })
        ));
        assert_eq!(model.read_expert_blob_raw(0, 0).unwrap().len(), 20);

        dir.write(
            "hadamard.txt",
            b"# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode explicit\nblock 4\nsigns 8 1 -1 1 -1 1 -1 1 -1\nlayer 0 1 1 0\n",
        );
        let model = PackModel::open(dir.path()).unwrap();
        let geometry = model
            .expert_layout()
            .and_then(|layout| layout.hadamard.as_ref())
            .expect("explicit geometry");
        assert_eq!(geometry.block_size, 4);
        assert_eq!(geometry.sign_mode, HadamardSignMode::Explicit);
        assert_eq!(
            geometry.signs_for_width(8),
            Some([1i8, -1, 1, -1, 1, -1, 1, -1].as_slice())
        );
        dir.write(
            "hadamard.txt",
            b"# hadamard v1: sign_mode explicit\nblock 4\nsigns 8 1 -1 1\nlayer 0 1 1 0\n",
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidExpertSidecar { .. })
        ));
    }

    #[test]
    fn stronger_quantized_shape_and_manifest_flag_checks() {
        let dir = TempDir::new("strong_checks");
        dir.write(
            "index.txt",
            index_text(
                3,
                64,
                64,
                &[quantized_row(
                    "bad.scales",
                    0,
                    10,
                    0,
                    16,
                    8,
                    1,
                    4,
                    8,
                    4,
                    1,
                    1,
                )],
            )
            .as_bytes(),
        );
        dir.write("dense.bin", &[0u8; 10]);
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidTensorLayout { .. })
        ));

        dir.write(
            "index.txt",
            index_text(
                3,
                64,
                64,
                &[quantized_row(
                    "bad.codes",
                    0,
                    10,
                    0,
                    12,
                    8,
                    1,
                    5,
                    4,
                    4,
                    1,
                    1,
                )],
            )
            .as_bytes(),
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidTensorLayout { .. })
        ));

        dir.write(
            "index.txt",
            index_text(
                3,
                64,
                64,
                &[quantized_row("flags", 0, 8, 0, 8, 8, 1, 4, 4, 0, 0, 0)],
            )
            .as_bytes(),
        );
        dir.write("dense.bin", &[0u8; 10]);
        dir.write(
            "manifest.json",
            br#"{"format":"bitinf-pack","tensors":{"flags":{"offsets_fp16":true}}}"#,
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidManifest { .. })
        ));
        dir.write(
            "manifest.json",
            br#"{"format":"bitinf-pack","tensors":{"flags":{"scales_fp16":true}}}"#,
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::ManifestMismatch { .. })
        ));

        dir.write(
            "index.txt",
            b"# legacy pack index v4\n# align 64 pool 64 tensors 1\nok 0 0 0 4 0 4 1 1 0 0 0 0 0 0 0 0 0\n".as_slice(),
        );
        assert!(matches!(
            PackModel::open(dir.path()),
            Err(PackError::InvalidRow { .. })
        ));
        let _ = &dir;
    }
}
