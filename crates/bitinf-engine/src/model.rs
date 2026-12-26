//! Reference model loading for the Rust engine.
//!
//! The GGUF path uses `bitinf_control::gguf::GgufFile` for header/metadata/tensor-directory
//! parsing and `crate::tensors` for dtype-aware payload validation and loading. [`Model`]
//! resolves split shards (`name-NNNNN-of-MMMMM.gguf`), extracts generic architecture metadata
//! (embedding width, layer count, attention heads, vocabulary, and related dimensions),
//! indexes loaded tensors by name, optionally selects and loads an `mmproj` projector, and
//! enforces a payload-byte memory budget before reading any tensor payload. Tensor lookup also
//! accepts common Hugging Face Qwen/Llama aliases for llama.cpp GGUF tensor names, including
//! router, shared-expert and stacked-expert tensors.
//!
//! The companion [`BitInfFile`] reader parses the native container v1.x 4 KiB/16 KiB headers,
//! decodes the compressed Section 0 manifest (stored/RLE zstd frames locally, compressed zstd
//! through system `libzstd` loaded with `dlopen`, plus uncompressed JSON fallback), loads
//! Section 1 trunk tensors into typed [`Tensor`] values (F32/F16/BF16 and legacy S_K codecs
//! S1.5/S2_K/S3_K/S4_K/S5_K/S6_K/S2_E8P/S8_K), and decodes Qwen4-style Section 3/4 expert slabs
//! into F16 row scales plus F32 gate/up and down tensors. File reads use positioned
//! `FileExt::read_at` (with seek fallback on non-Unix) so the whole container file is never
//! owned in memory.
//!
//! Scope and gaps:
//!
//! * GGUF payloads are read into owned [`Tensor`] buffers. This is not an OS `mmap` mapping and
//!   does not share pages or provide zero-copy GGUF views; container sections and tensors use
//!   bounded positioned reads instead.
//! * The GGUF memory budget counts loaded tensor payload bytes only, including a selected
//!   projector's payloads. Header metadata and allocator overhead are not included; container
//!   loads are on-demand and bounded per call.
//! * Architecture parsing is generic GGUF metadata parsing. It validates core transformer,
//!   attention, MoE and PLE table relationships when present; it does not enforce compiled
//!   kernel geometry or runnable-family restrictions.
//! * Typed container decoding covers the legacy S_K codes listed above. S1.25, raw U8/I16/BIN
//!   tables (readable only through [`BitInfFile::read_tensor_raw`]) remain unsupported.
//!   Typed expert slabs currently cover the Qwen4 (`qwen4_moe`/`qwen4exp_q4_lite`) Section 3/4
//!   layout; manifests and trunk tensors from other families such as `hy_v4_flash`,
//!   `inkling2_loop`, and `ling_3_2_air` can be inspected, but their expert layouts are not
//!   decoded. Compressed zstd manifests require a loadable system `libzstd`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use bitinf_control::gguf::{GgufError, GgufFile, GgufValue, MetadataMap};
use serde_json::Value;

use crate::gguf_lazy::{GgufLazyError, GgufLazySet, LazyGgufTensor};
use crate::legacy_tokens::{EXT, MAGIC_DISPLAY};
use crate::tensors::{
    self, checked_numel, expected_bytes, f16_to_f32, shape_from_gguf_dims, DType, NamedTensor,
    Tensor, TensorError,
};

/// Default payload budget used by [`ModelConfig::new`]: 1 GiB.
pub const DEFAULT_MAX_MEMORY_BYTES: u64 = 1 << 30;

/// Environment variable that overrides the local model-loading payload budget.
///
/// The value is a whole number of bytes. A missing value keeps
/// [`DEFAULT_MAX_MEMORY_BYTES`]; for example, `107374182400` requests 100 GiB.
pub const MAX_MODEL_BYTES_ENV: &str = "BITINF_MAX_MODEL_BYTES";

/// Parse an optional [`MAX_MODEL_BYTES_ENV`] value into a byte budget.
///
/// `None` selects [`DEFAULT_MAX_MEMORY_BYTES`]. Values must be whole decimal
/// byte counts; malformed, empty, negative, or overflowing values return
/// [`ModelError::InvalidMemoryBudget`].
pub fn parse_max_model_bytes(value: Option<&str>) -> Result<u64, ModelError> {
    let Some(raw) = value else {
        return Ok(DEFAULT_MAX_MEMORY_BYTES);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ModelError::InvalidMemoryBudget {
            value: raw.to_string(),
            reason: "expected a whole number of bytes, for example 107374182400 for 100 GiB"
                .to_string(),
        });
    }
    match trimmed.parse::<u64>() {
        Ok(bytes) => Ok(bytes),
        Err(error) => {
            let reason = match error.kind() {
                std::num::IntErrorKind::PosOverflow => {
                    "value is too large for a 64-bit byte count".to_string()
                }
                _ => "expected a whole number of bytes, for example 107374182400 for 100 GiB"
                    .to_string(),
            };
            Err(ModelError::InvalidMemoryBudget {
                value: raw.to_string(),
                reason,
            })
        }
    }
}

/// Read [`MAX_MODEL_BYTES_ENV`] from the process environment.
///
/// A missing variable keeps [`DEFAULT_MAX_MEMORY_BYTES`]. Invalid or
/// non-Unicode values return [`ModelError::InvalidMemoryBudget`].
pub fn max_model_bytes_from_env() -> Result<u64, ModelError> {
    match std::env::var_os(MAX_MODEL_BYTES_ENV) {
        None => Ok(DEFAULT_MAX_MEMORY_BYTES),
        Some(raw) => match raw.to_str() {
            Some(value) => parse_max_model_bytes(Some(value)),
            None => Err(ModelError::InvalidMemoryBudget {
                value: "<non-Unicode>".to_string(),
                reason: "value must be valid UTF-8".to_string(),
            }),
        },
    }
}

/// A typed model-loading or native-container error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// A GGUF header could not be opened or parsed.
    Gguf { path: PathBuf, source: GgufError },
    /// Lazy GGUF shard/header/payload access failed.
    GgufLazy { source: GgufLazyError },
    /// A raw GGUF window on an eagerly loaded tensor is out of bounds.
    GgufRangeOutOfBounds {
        name: String,
        offset: u64,
        length: u64,
        available: u64,
    },
    /// A row range is outside the logical row count of a tensor.
    GgufRowRangeOutOfBounds {
        name: String,
        row_start: usize,
        row_count: usize,
        total_rows: usize,
    },
    /// Dequantizing selected rows failed.
    GgufRowDequantize { name: String, source: TensorError },
    /// One tensor directory entry has an unsupported dtype or invalid shape/byte geometry.
    TensorMetadata {
        path: PathBuf,
        tensor: String,
        source: TensorError,
    },
    /// Loading tensor payloads from a shard failed.
    TensorLoad { path: PathBuf, source: TensorError },
    /// The tensor loader returned entries that do not match the parsed header directory.
    TensorDirectoryMismatch { path: PathBuf, message: String },
    /// A filesystem operation outside GGUF header parsing failed.
    Io { path: PathBuf, message: String },
    /// A required GGUF metadata key is absent.
    MissingMetadata { key: String },
    /// A GGUF metadata value has the wrong type or an invalid value.
    InvalidMetadata { key: String, message: String },
    /// A requested tensor name is not present in the loaded model.
    MissingTensor { name: String },
    /// Two selected shards define the same tensor name.
    DuplicateTensor {
        name: String,
        first_shard: usize,
        second_shard: usize,
    },
    /// A split GGUF shard named by the shard pattern does not exist.
    MissingShard {
        path: PathBuf,
        shard: usize,
        total: usize,
    },
    /// A requested one-based shard number is outside the resolved shard count.
    InvalidShardSelection { requested: usize, available: usize },
    /// Loaded tensor payloads would exceed the configured byte budget.
    MemoryBudgetExceeded { required: u64, limit: u64 },
    /// The configured model payload budget could not be parsed.
    InvalidMemoryBudget { value: String, reason: String },
    /// Automatic `mmproj` discovery found more than one candidate.
    AmbiguousMmproj {
        directory: PathBuf,
        candidates: Vec<PathBuf>,
    },
    /// Tensor payload byte arithmetic overflowed `u64`.
    PayloadOverflow { path: PathBuf },
    /// A native container header does not match either supported layout.
    InvalidBitInfHeader { path: PathBuf, message: String },
    /// A container section id is outside `0..6`.
    InvalidBitInfSection { path: PathBuf, section: usize },
    /// A container section range extends beyond the file or does not fit in memory.
    BitInfSectionOutOfBounds {
        path: PathBuf,
        section: usize,
        offset: u64,
        length: u64,
        file_len: u64,
    },
    /// A raw container byte range is outside the file.
    BitInfRangeOutOfBounds {
        path: PathBuf,
        offset: u64,
        length: u64,
        file_len: u64,
    },
    /// Allocating a checked payload or section buffer failed.
    AllocationFailed { path: PathBuf, bytes: u64 },
    /// A container Section 0 manifest could not be decompressed or parsed.
    InvalidBitInfManifest { path: PathBuf, message: String },
    /// A container manifest does not name the requested tensor.
    BitInfTensorNotFound { path: PathBuf, name: String },
    /// A container tensor uses a format that cannot be represented as a typed [`Tensor`].
    BitInfUnsupportedFormat {
        path: PathBuf,
        tensor: String,
        format: String,
    },
    /// A container tensor range lies outside its section.
    BitInfTensorOutOfSection {
        path: PathBuf,
        tensor: String,
        section: usize,
        offset: u64,
        bytes: u64,
        section_len: u64,
    },
    /// A container tensor entry has an invalid shape or byte count.
    InvalidBitInfTensor {
        path: PathBuf,
        tensor: String,
        message: String,
    },
    /// A requested container section is absent or empty.
    MissingBitInfSection { path: PathBuf, section: usize },
    /// The container expert directory entry is invalid or uses an unsupported layout.
    InvalidBitInfExpert { path: PathBuf, message: String },
    /// A container expert directory index is outside the directory.
    BitInfExpertOutOfBounds {
        path: PathBuf,
        directory_index: usize,
        count: usize,
    },
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf { path, source } => {
                write!(f, "failed to read GGUF header {}: {source}", path.display())
            }
            Self::GgufLazy { source } => write!(f, "{source}"),
            Self::GgufRangeOutOfBounds {
                name,
                offset,
                length,
                available,
            } => write!(
                f,
                "raw GGUF read for {name} out of bounds: offset {offset} length {length} available {available}"
            ),
            Self::GgufRowRangeOutOfBounds {
                name,
                row_start,
                row_count,
                total_rows,
            } => write!(
                f,
                "GGUF row range for {name} out of bounds: row_start {row_start} row_count {row_count} total_rows {total_rows}"
            ),
            Self::GgufRowDequantize { name, source } => {
                write!(f, "GGUF row dequantization failed for {name}: {source}")
            }
            Self::TensorMetadata {
                path,
                tensor,
                source,
            } => write!(
                f,
                "invalid tensor metadata for {tensor:?} in {}: {source}",
                path.display()
            ),
            Self::TensorLoad { path, source } => {
                write!(f, "failed to load tensor payloads from {}: {source}", path.display())
            }
            Self::TensorDirectoryMismatch { path, message } => write!(
                f,
                "tensor loader disagreed with header directory in {}: {message}",
                path.display()
            ),
            Self::Io { path, message } => write!(f, "I/O error at {}: {message}", path.display()),
            Self::MissingMetadata { key } => write!(f, "missing required GGUF metadata {key:?}"),
            Self::InvalidMetadata { key, message } => {
                write!(f, "invalid GGUF metadata {key:?}: {message}")
            }
            Self::MissingTensor { name } => write!(f, "tensor {name:?} is not present in the model"),
            Self::DuplicateTensor {
                name,
                first_shard,
                second_shard,
            } => write!(
                f,
                "tensor {name:?} occurs in shard {first_shard} and again in shard {second_shard}"
            ),
            Self::MissingShard {
                path,
                shard,
                total,
            } => write!(
                f,
                "missing model shard {} (shard {shard} of {total}; is the download complete?)",
                path.display()
            ),
            Self::InvalidShardSelection {
                requested,
                available,
            } => write!(
                f,
                "requested shard {requested}, but only {available} shard(s) are available"
            ),
            Self::MemoryBudgetExceeded { required, limit } => write!(
                f,
                "model payloads require {required} bytes, exceeding the {limit}-byte memory budget; \
                 set {MAX_MODEL_BYTES_ENV} to a larger whole-byte value (for example \
                 107374182400 for 100 GiB)"
            ),
            Self::InvalidMemoryBudget { value, reason } => write!(
                f,
                "invalid {MAX_MODEL_BYTES_ENV} value {value:?}: {reason}"
            ),
            Self::AmbiguousMmproj {
                directory,
                candidates,
            } => {
                write!(f, "multiple mmproj candidates in {}:", directory.display())?;
                for candidate in candidates {
                    write!(f, " {}", candidate.display())?;
                }
                Ok(())
            }
            Self::PayloadOverflow { path } => write!(
                f,
                "tensor payload byte arithmetic overflowed while loading {}",
                path.display()
            ),
            Self::InvalidBitInfHeader { path, message } => {
                write!(f, "invalid {EXT} header in {}: {message}", path.display())
            }
            Self::InvalidBitInfSection { path, section } => write!(
                f,
                "invalid {EXT} section id {section} for {} (expected 0..6)",
                path.display()
            ),
            Self::BitInfSectionOutOfBounds {
                path,
                section,
                offset,
                length,
                file_len,
            } => write!(
                f,
                "{EXT} section {section} of {} at [{offset}, +{length}) exceeds file length {file_len}",
                path.display()
            ),
            Self::BitInfRangeOutOfBounds {
                path,
                offset,
                length,
                file_len,
            } => write!(
                f,
                "{EXT} read [{offset}, +{length}) of {} exceeds file length {file_len}",
                path.display()
            ),
            Self::AllocationFailed { path, bytes } => {
                write!(f, "failed to allocate {bytes} bytes for {}", path.display())
            }
            Self::InvalidBitInfManifest { path, message } => {
                write!(f, "invalid {EXT} manifest in {}: {message}", path.display())
            }
            Self::BitInfTensorNotFound { path, name } => {
                write!(f, "{EXT} tensor {name:?} is absent from {}", path.display())
            }
            Self::BitInfUnsupportedFormat {
                path,
                tensor,
                format,
            } => write!(
                f,
                "{EXT} tensor {tensor:?} in {} uses unsupported format {format:?}",
                path.display()
            ),
            Self::BitInfTensorOutOfSection {
                path,
                tensor,
                section,
                offset,
                bytes,
                section_len,
            } => write!(
                f,
                "{EXT} tensor {tensor:?} range [{offset}, +{bytes}) exceeds section {section} length {section_len} in {}",
                path.display()
            ),
            Self::InvalidBitInfTensor {
                path,
                tensor,
                message,
            } => write!(
                f,
                "invalid {EXT} tensor {tensor:?} in {}: {message}",
                path.display()
            ),
            Self::MissingBitInfSection { path, section } => {
                write!(f, "{EXT} section {section} is missing or empty in {}", path.display())
            }
            Self::InvalidBitInfExpert { path, message } => {
                write!(f, "invalid {EXT} expert payload in {}: {message}", path.display())
            }
            Self::BitInfExpertOutOfBounds {
                path,
                directory_index,
                count,
            } => write!(
                f,
                "{EXT} expert directory index {directory_index} is out of bounds for {count} entries in {}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf { source, .. } => Some(source),
            Self::GgufLazy { source } => Some(source),
            Self::GgufRowDequantize { source, .. } => Some(source),
            Self::TensorMetadata { source, .. } | Self::TensorLoad { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Which GGUF shards a load should materialize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShardSelection {
    /// Load every resolved shard in split order.
    #[default]
    All,
    /// Load only one one-based shard index while still reading metadata from shard 1.
    Only(usize),
}

/// How a multimodal projector (`mmproj`) is selected.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum MmprojSelection {
    /// Do not load a projector.
    #[default]
    None,
    /// Discover a unique `mmproj*.gguf` beside the model file.
    Auto,
    /// Load the projector at this explicit path.
    Path(PathBuf),
}

/// Options for [`Model::open`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    /// Primary model path, or any shard path of a split model.
    pub path: PathBuf,
    /// Which shard(s) to load payloads from.
    pub shard_selection: ShardSelection,
    /// Whether and which `mmproj` projector to load.
    pub mmproj: MmprojSelection,
    /// Maximum combined tensor payload bytes for the model and selected projector.
    pub max_memory_bytes: u64,
}

impl ModelConfig {
    /// Create a config for `path` with all shards selected, no projector, and a 1 GiB
    /// payload budget.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            shard_selection: ShardSelection::All,
            mmproj: MmprojSelection::None,
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
        }
    }

    /// Create a config whose payload budget comes from [`MAX_MODEL_BYTES_ENV`].
    ///
    /// A missing variable keeps the 1 GiB default. Other fields match
    /// [`ModelConfig::new`], and invalid values return
    /// [`ModelError::InvalidMemoryBudget`].
    pub fn from_env(path: impl Into<PathBuf>) -> Result<Self, ModelError> {
        Ok(Self::new(path).with_max_memory_bytes(max_model_bytes_from_env()?))
    }

    /// Create a config from an explicit optional environment value.
    ///
    /// This is the pure counterpart of [`ModelConfig::from_env`] and keeps
    /// [`ModelConfig::new`] defaults for every field other than the budget.
    pub fn from_env_value(
        path: impl Into<PathBuf>,
        value: Option<&str>,
    ) -> Result<Self, ModelError> {
        Ok(Self::new(path).with_max_memory_bytes(parse_max_model_bytes(value)?))
    }

    /// Select all shards.
    pub fn with_all_shards(mut self) -> Self {
        self.shard_selection = ShardSelection::All;
        self
    }

    /// Select only one one-based shard index.
    pub fn with_shard(mut self, shard: usize) -> Self {
        self.shard_selection = ShardSelection::Only(shard);
        self
    }

    /// Load a projector from an explicit path.
    pub fn with_mmproj_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.mmproj = MmprojSelection::Path(path.into());
        self
    }

    /// Discover a unique `mmproj*.gguf` file beside the model.
    pub fn with_auto_mmproj(mut self) -> Self {
        self.mmproj = MmprojSelection::Auto;
        self
    }

    /// Do not load a projector.
    pub fn without_mmproj(mut self) -> Self {
        self.mmproj = MmprojSelection::None;
        self
    }

    /// Set the combined payload-byte budget.
    pub fn with_max_memory_bytes(mut self, bytes: u64) -> Self {
        self.max_memory_bytes = bytes;
        self
    }
}

/// Generic architecture metadata extracted from the metadata shard.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArchitecture {
    /// The `general.architecture` identifier.
    pub architecture: String,
    /// `<arch>.embedding_length`.
    pub embedding_length: Option<u64>,
    /// `<arch>.block_count` as declared (including any in-file MTP tail).
    pub block_count: Option<u64>,
    /// `<arch>.nextn_predict_layers`.
    pub nextn_predict_layers: Option<u64>,
    /// `<arch>.context_length`.
    pub context_length: Option<u64>,
    /// `<arch>.attention.head_count` (scalar or common non-zero per-layer value).
    pub head_count: Option<u64>,
    /// `<arch>.attention.head_count_kv` (scalar or common non-zero per-layer value).
    pub head_count_kv: Option<u64>,
    /// `<arch>.attention.key_length`.
    pub key_length: Option<u64>,
    /// `<arch>.attention.value_length`.
    pub value_length: Option<u64>,
    /// `<arch>.attention_bias`.
    pub attention_bias: Option<bool>,
    /// `<arch>.attention.sliding_window`.
    pub attention_sliding_window: Option<u64>,
    /// `<arch>.attention.scale`.
    pub attention_scale: Option<f64>,
    /// `<arch>.attention.compress_ratios`.
    pub attention_compress_ratios: Option<Vec<u64>>,
    /// `<arch>.attention.indexer.head_count`.
    pub attention_indexer_head_count: Option<u64>,
    /// `<arch>.attention.indexer.key_length`.
    pub attention_indexer_key_length: Option<u64>,
    /// `<arch>.attention.indexer.top_k`.
    pub attention_indexer_top_k: Option<u64>,
    /// `<arch>.rope.dimension_count`.
    pub rope_dimension_count: Option<u64>,
    /// `<arch>.rope.freq_base`.
    pub rope_freq_base: Option<f64>,
    /// `<arch>.rope.freq_scale`.
    pub rope_freq_scale: Option<f64>,
    /// `<arch>.rope.scaling.type`.
    pub rope_scaling_type: Option<String>,
    /// `<arch>.rope.scaling.factor`.
    pub rope_scaling_factor: Option<f64>,
    /// `<arch>.feed_forward_length`.
    pub feed_forward_length: Option<u64>,
    /// `<arch>.expert_count`.
    pub expert_count: Option<u64>,
    /// `<arch>.expert_used_count`.
    pub expert_used_count: Option<u64>,
    /// `<arch>.expert_feed_forward_length`.
    pub expert_feed_forward_length: Option<u64>,
    /// `<arch>.expert_shared_feed_forward_length`.
    pub expert_shared_feed_forward_length: Option<u64>,
    /// `<arch>.expert_shared_count`.
    pub expert_shared_count: Option<u64>,
    /// `<arch>.expert_gating_func`.
    pub expert_gating_func: Option<u64>,
    /// `<arch>.expert_weights_scale`.
    pub expert_weights_scale: Option<f64>,
    /// `<arch>.expert_weights_norm`.
    pub expert_weights_norm: Option<bool>,
    /// `<arch>.expert_latent_length`.
    pub expert_latent_length: Option<u64>,
    /// `<arch>.full_attention_interval`.
    pub full_attention_interval: Option<u64>,
    /// `<arch>.embedding_length_per_layer_input` (PLE).
    pub ple_embedding_length: Option<u64>,
    /// `<arch>.ple.ngram_size`.
    pub ple_ngram_size: Option<u64>,
    /// `<arch>.ple.heads_per_ngram`.
    pub ple_heads_per_ngram: Option<u64>,
    /// `<arch>.ple.layers` (layer indices/ids using per-layer embeddings).
    pub ple_layers: Option<Vec<u64>>,
    /// Token count from `<arch>.vocab_size` or `tokenizer.ggml.tokens`.
    pub vocab_size: Option<u64>,
    /// `<arch>.attention.layer_norm_rms_epsilon`.
    pub rms_eps: Option<f64>,
    /// `clip.projector_type` (for `mmproj` files).
    pub projector_type: Option<String>,
    /// `clip.has_vision_encoder`.
    pub has_vision_encoder: Option<bool>,
    /// `general.file_type`.
    pub file_type: Option<u64>,
}

impl ModelArchitecture {
    /// Declared trunk layers after subtracting `nextn_predict_layers` (if present).
    pub fn trunk_layers(&self) -> Option<u64> {
        let block_count = self.block_count?;
        let mtp = self.nextn_predict_layers.unwrap_or(0);
        block_count.checked_sub(mtp)
    }

    fn from_gguf(gguf: &GgufFile, require_transformer: bool) -> Result<Self, ModelError> {
        let architecture = gguf
            .architecture()
            .ok_or_else(|| ModelError::MissingMetadata {
                key: "general.architecture".to_string(),
            })?;
        if architecture.is_empty() {
            return Err(ModelError::InvalidMetadata {
                key: "general.architecture".to_string(),
                message: "architecture identifier is empty".to_string(),
            });
        }
        let prefix = format!("{architecture}.");
        let embedding_length = optional_positive_uint(gguf, &format!("{prefix}embedding_length"))?;
        let block_count = optional_positive_uint(gguf, &format!("{prefix}block_count"))?;
        let nextn_predict_layers = optional_uint(gguf, &format!("{prefix}nextn_predict_layers"))?;
        if let (Some(block_count), Some(mtp)) = (block_count, nextn_predict_layers) {
            if mtp >= block_count {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}nextn_predict_layers"),
                    message: format!(
                        "{mtp} leaves no trunk layers out of block_count {block_count}"
                    ),
                });
            }
        }
        let context_length = optional_positive_uint(gguf, &format!("{prefix}context_length"))?;
        let head_count =
            optional_layer_count(gguf, &format!("{prefix}attention.head_count"), block_count)?;
        let head_count_kv = optional_layer_count(
            gguf,
            &format!("{prefix}attention.head_count_kv"),
            block_count,
        )?;
        if let (Some(head_count), Some(head_count_kv)) = (head_count, head_count_kv) {
            if head_count_kv == 0 || !head_count.is_multiple_of(head_count_kv) {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}attention.head_count"),
                    message: format!(
                        "{head_count} is not a multiple of head_count_kv {head_count_kv}"
                    ),
                });
            }
        }
        let key_length = optional_positive_uint(gguf, &format!("{prefix}attention.key_length"))?;
        let value_length =
            optional_positive_uint(gguf, &format!("{prefix}attention.value_length"))?;
        let attention_bias = optional_bool(gguf, &format!("{prefix}attention_bias"))?;
        let attention_sliding_window =
            optional_positive_uint(gguf, &format!("{prefix}attention.sliding_window"))?;
        let attention_scale = optional_positive_number(gguf, &format!("{prefix}attention.scale"))?;
        let attention_compress_ratios =
            optional_u64_array(gguf, &format!("{prefix}attention.compress_ratios"))?;
        if let (Some(ratios), Some(blocks)) = (&attention_compress_ratios, block_count) {
            let trunk = blocks
                .checked_sub(nextn_predict_layers.unwrap_or(0))
                .unwrap_or(blocks);
            let listed = ratios.len() as u64;
            if listed != blocks && listed != trunk {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}attention.compress_ratios"),
                    message: format!(
                        "array length {listed} must equal block_count {blocks} or trunk layers {trunk}"
                    ),
                });
            }
        }
        let attention_indexer_head_count =
            optional_positive_uint(gguf, &format!("{prefix}attention.indexer.head_count"))?;
        let attention_indexer_key_length =
            optional_positive_uint(gguf, &format!("{prefix}attention.indexer.key_length"))?;
        let attention_indexer_top_k =
            optional_positive_uint(gguf, &format!("{prefix}attention.indexer.top_k"))?;
        let rope_dimension_count =
            optional_positive_uint(gguf, &format!("{prefix}rope.dimension_count"))?;
        if let Some(rope_dimensions) = rope_dimension_count {
            if !rope_dimensions.is_multiple_of(2) {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}rope.dimension_count"),
                    message: format!("{rope_dimensions} must be even"),
                });
            }
            if let Some(head_dimensions) = key_length {
                if rope_dimensions > head_dimensions {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{prefix}rope.dimension_count"),
                        message: format!(
                            "{rope_dimensions} exceeds attention.key_length {head_dimensions}"
                        ),
                    });
                }
            }
        }
        let rope_freq_base = optional_positive_number(gguf, &format!("{prefix}rope.freq_base"))?;
        let rope_freq_scale = optional_positive_number(gguf, &format!("{prefix}rope.freq_scale"))?;
        let rope_scaling_type = optional_string(gguf, &format!("{prefix}rope.scaling.type"))?;
        let rope_scaling_factor =
            optional_positive_number(gguf, &format!("{prefix}rope.scaling.factor"))?;
        let feed_forward_length = optional_uint(gguf, &format!("{prefix}feed_forward_length"))?;
        let expert_count = optional_uint(gguf, &format!("{prefix}expert_count"))?;
        let expert_used_count = optional_uint(gguf, &format!("{prefix}expert_used_count"))?;
        if let (Some(total), Some(used)) = (expert_count, expert_used_count) {
            if used > total {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}expert_used_count"),
                    message: format!("{used} exceeds expert_count {total}"),
                });
            }
        }
        let expert_feed_forward_length =
            optional_uint(gguf, &format!("{prefix}expert_feed_forward_length"))?;
        let expert_shared_feed_forward_length =
            optional_uint(gguf, &format!("{prefix}expert_shared_feed_forward_length"))?;
        let expert_shared_count = optional_uint(gguf, &format!("{prefix}expert_shared_count"))?;
        let expert_gating_func = optional_uint(gguf, &format!("{prefix}expert_gating_func"))?;
        let expert_weights_scale =
            optional_positive_number(gguf, &format!("{prefix}expert_weights_scale"))?;
        let expert_weights_norm = optional_bool(gguf, &format!("{prefix}expert_weights_norm"))?;
        let expert_latent_length =
            optional_positive_uint(gguf, &format!("{prefix}expert_latent_length"))?;
        let full_attention_interval =
            optional_positive_uint(gguf, &format!("{prefix}full_attention_interval"))?;
        let ple_embedding_length =
            optional_positive_uint(gguf, &format!("{prefix}embedding_length_per_layer_input"))?;
        let ple_ngram_size = optional_positive_uint(gguf, &format!("{prefix}ple.ngram_size"))?;
        let ple_heads_per_ngram =
            optional_positive_uint(gguf, &format!("{prefix}ple.heads_per_ngram"))?;
        let ple_layers = optional_u64_array(gguf, &format!("{prefix}ple.layers"))?;
        let ple_head_offsets = optional_u64_array(gguf, &format!("{prefix}ple.head_offsets"))?;
        let ple_head_vocab_sizes =
            optional_u64_array(gguf, &format!("{prefix}ple.head_vocab_sizes"))?;
        let ple_layer_multipliers =
            optional_u64_array(gguf, &format!("{prefix}ple.layer_multipliers"))?;
        if let (Some(ngram_size), Some(heads)) = (ple_ngram_size, ple_heads_per_ngram) {
            let columns = ngram_size
                .checked_sub(1)
                .and_then(|value| value.checked_mul(heads));
            let Some(columns) = columns.filter(|columns| *columns > 0) else {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{prefix}ple.ngram_size"),
                    message: "ngram_size and heads_per_ngram must describe at least one column"
                        .to_string(),
                });
            };
            if let Some(layers) = &ple_layers {
                let tables =
                    u64::try_from(layers.len()).map_err(|_| ModelError::InvalidMetadata {
                        key: format!("{prefix}ple.layers"),
                        message: "array length overflowed".to_string(),
                    })?;
                let expected_heads =
                    tables
                        .checked_mul(columns)
                        .ok_or_else(|| ModelError::InvalidMetadata {
                            key: format!("{prefix}ple.layers"),
                            message: "PLE lookup table size overflowed".to_string(),
                        })?;
                for (key, array) in [
                    ("ple.head_offsets", ple_head_offsets.as_ref()),
                    ("ple.head_vocab_sizes", ple_head_vocab_sizes.as_ref()),
                ] {
                    if let Some(array) = array {
                        let length = array.len() as u64;
                        if length != expected_heads {
                            return Err(ModelError::InvalidMetadata {
                                key: format!("{prefix}{key}"),
                                message: format!(
                                    "array length {length} must be {expected_heads} (layers x columns)"
                                ),
                            });
                        }
                    }
                }
                let expected_multipliers =
                    tables
                        .checked_mul(ngram_size)
                        .ok_or_else(|| ModelError::InvalidMetadata {
                            key: format!("{prefix}ple.layer_multipliers"),
                            message: "PLE multiplier table size overflowed".to_string(),
                        })?;
                if let Some(array) = &ple_layer_multipliers {
                    let length = array.len() as u64;
                    if length != expected_multipliers {
                        return Err(ModelError::InvalidMetadata {
                            key: format!("{prefix}ple.layer_multipliers"),
                            message: format!(
                                "array length {length} must be {expected_multipliers} (layers x ngram_size)"
                            ),
                        });
                    }
                }
            }
        }
        if let (Some(layers), Some(blocks)) = (&ple_layers, block_count) {
            let trunk = blocks
                .checked_sub(nextn_predict_layers.unwrap_or(0))
                .unwrap_or(blocks);
            for &layer in layers {
                if layer >= trunk {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{prefix}ple.layers"),
                        message: format!("layer {layer} is outside the {trunk} trunk layers"),
                    });
                }
            }
        }
        let rms_eps =
            optional_positive_number(gguf, &format!("{prefix}attention.layer_norm_rms_epsilon"))?;
        let vocab_size = match optional_positive_uint(gguf, &format!("{prefix}vocab_size"))? {
            Some(size) => Some(size),
            None => gguf
                .tokens()
                .and_then(|tokens| u64::try_from(tokens.len()).ok())
                .filter(|size| *size > 0),
        };
        let projector_type = optional_string(gguf, "clip.projector_type")?;
        let has_vision_encoder = optional_bool(gguf, "clip.has_vision_encoder")?;
        let file_type = optional_uint(gguf, "general.file_type")?;

        if require_transformer {
            if embedding_length.is_none() {
                return Err(ModelError::MissingMetadata {
                    key: format!("{prefix}embedding_length"),
                });
            }
            if block_count.is_none() {
                return Err(ModelError::MissingMetadata {
                    key: format!("{prefix}block_count"),
                });
            }
            if head_count.is_none() {
                return Err(ModelError::MissingMetadata {
                    key: format!("{prefix}attention.head_count"),
                });
            }
        }

        Ok(Self {
            architecture: architecture.to_string(),
            embedding_length,
            block_count,
            nextn_predict_layers,
            context_length,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            attention_bias,
            attention_sliding_window,
            attention_scale,
            attention_compress_ratios,
            attention_indexer_head_count,
            attention_indexer_key_length,
            attention_indexer_top_k,
            rope_dimension_count,
            rope_freq_base,
            rope_freq_scale,
            rope_scaling_type,
            rope_scaling_factor,
            feed_forward_length,
            expert_count,
            expert_used_count,
            expert_feed_forward_length,
            expert_shared_feed_forward_length,
            expert_shared_count,
            expert_gating_func,
            expert_weights_scale,
            expert_weights_norm,
            expert_latent_length,
            full_attention_interval,
            ple_embedding_length,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_layers,
            vocab_size,
            rms_eps,
            projector_type,
            has_vision_encoder,
            file_type,
        })
    }
}

fn optional_uint(gguf: &GgufFile, key: &str) -> Result<Option<u64>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_u64()
        .map(Some)
        .ok_or_else(|| ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a non-negative integer".to_string(),
        })
}

fn optional_positive_uint(gguf: &GgufFile, key: &str) -> Result<Option<u64>, ModelError> {
    match optional_uint(gguf, key)? {
        Some(0) => Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a positive integer".to_string(),
        }),
        value => Ok(value),
    }
}

fn optional_u64_array(gguf: &GgufFile, key: &str) -> Result<Option<Vec<u64>>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected an integer array".to_string(),
        });
    };
    let Some(items) = array.as_i64s() else {
        return Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "array elements must be integers".to_string(),
        });
    };
    let mut values = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        let value = u64::try_from(item).map_err(|_| ModelError::InvalidMetadata {
            key: key.to_string(),
            message: format!("entry {index} is negative"),
        })?;
        values.push(value);
    }
    Ok(Some(values))
}

fn optional_layer_count(
    gguf: &GgufFile,
    key: &str,
    block_count: Option<u64>,
) -> Result<Option<u64>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    if let Some(scalar) = value.as_u64() {
        if scalar == 0 {
            return Err(ModelError::InvalidMetadata {
                key: key.to_string(),
                message: "expected a positive integer".to_string(),
            });
        }
        return Ok(Some(scalar));
    }
    let Some(array) = value.as_array() else {
        return Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a positive integer or per-layer integer array".to_string(),
        });
    };
    let block_count = block_count.ok_or_else(|| ModelError::InvalidMetadata {
        key: key.to_string(),
        message: "a per-layer array requires block_count".to_string(),
    })?;
    let array_len = u64::try_from(array.len()).map_err(|_| ModelError::InvalidMetadata {
        key: key.to_string(),
        message: "per-layer array length overflowed".to_string(),
    })?;
    if array_len != block_count {
        return Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: format!("array length {array_len} does not match block_count {block_count}"),
        });
    }
    let items = array.as_i64s().ok_or_else(|| ModelError::InvalidMetadata {
        key: key.to_string(),
        message: "per-layer array elements must be integers".to_string(),
    })?;
    let mut common = None;
    for (index, item) in items.into_iter().enumerate() {
        if item < 0 {
            return Err(ModelError::InvalidMetadata {
                key: key.to_string(),
                message: format!("entry {index} is negative"),
            });
        }
        if item > 0 {
            let value = item as u64;
            if let Some(existing) = common {
                if existing != value {
                    return Err(ModelError::InvalidMetadata {
                        key: key.to_string(),
                        message: format!(
                            "entry {index} = {value} disagrees with other non-zero entries ({existing})"
                        ),
                    });
                }
            } else {
                common = Some(value);
            }
        }
    }
    match common {
        Some(value) => Ok(Some(value)),
        None => Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "per-layer array has no positive head count".to_string(),
        }),
    }
}

fn optional_number(gguf: &GgufFile, key: &str) -> Result<Option<f64>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    let number = match value {
        GgufValue::Float32(value) => f64::from(*value),
        GgufValue::Float64(value) => *value,
        _ => match value.as_i64() {
            Some(value) => value as f64,
            None => match value.as_u64() {
                Some(value) => value as f64,
                None => {
                    return Err(ModelError::InvalidMetadata {
                        key: key.to_string(),
                        message: "expected a number".to_string(),
                    });
                }
            },
        },
    };
    if !number.is_finite() {
        return Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "number is not finite".to_string(),
        });
    }
    Ok(Some(number))
}

fn optional_positive_number(gguf: &GgufFile, key: &str) -> Result<Option<f64>, ModelError> {
    match optional_number(gguf, key)? {
        Some(value) if value > 0.0 => Ok(Some(value)),
        Some(_) => Err(ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a positive number".to_string(),
        }),
        None => Ok(None),
    }
}

fn optional_string(gguf: &GgufFile, key: &str) -> Result<Option<String>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_str()
        .map(|value| Some(value.to_string()))
        .ok_or_else(|| ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a string".to_string(),
        })
}

fn optional_bool(gguf: &GgufFile, key: &str) -> Result<Option<bool>, ModelError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_bool()
        .map(Some)
        .ok_or_else(|| ModelError::InvalidMetadata {
            key: key.to_string(),
            message: "expected a boolean".to_string(),
        })
}

fn hf_layers_to_gguf(suffix: &str) -> Option<&'static str> {
    Some(match suffix {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "mlp.gate.weight" | "mlp.router.weight" => "ffn_gate_inp.weight",
        "mlp.experts.gate_proj.weight" => "ffn_gate_exps.weight",
        "mlp.experts.up_proj.weight" => "ffn_up_exps.weight",
        "mlp.experts.down_proj.weight" => "ffn_down_exps.weight",
        "mlp.shared_expert.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight" => "ffn_down_shexp.weight",
        "mlp.shared_expert_gate.weight" | "mlp.shared_expert.gate.weight" => {
            "ffn_gate_inp_shexp.weight"
        }
        _ => return None,
    })
}

fn gguf_layers_to_hf(suffix: &str) -> Option<&'static str> {
    Some(match suffix {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "ffn_gate_exps.weight" => "mlp.experts.gate_proj.weight",
        "ffn_up_exps.weight" => "mlp.experts.up_proj.weight",
        "ffn_down_exps.weight" => "mlp.experts.down_proj.weight",
        "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
        _ => return None,
    })
}

fn push_alias(aliases: &mut Vec<String>, alias: impl Into<String>) {
    let alias = alias.into();
    if !aliases.contains(&alias) {
        aliases.push(alias);
    }
}

/// Candidate tensor names for exact lookup, in priority order.
///
/// Exact input is always first. Common Hugging Face Qwen/Llama names and llama.cpp GGUF
/// names are added as aliases, including router/shared-expert/expert-stack tensors.
/// Per-expert HF names such as `...experts.0.gate_proj.weight` are not collapsed into the
/// stacked GGUF tensor because selecting one expert requires a slice view.
pub fn tensor_alias_candidates(name: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    push_alias(&mut aliases, name);

    if matches!(name, "lm_head.weight") {
        push_alias(&mut aliases, "output.weight");
    }
    for prefix in [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "language_model.",
    ] {
        let Some(body) = name.strip_prefix(prefix) else {
            continue;
        };
        match body {
            "embed_tokens.weight" | "tok_embeddings.weight" => {
                push_alias(&mut aliases, "token_embd.weight");
                push_alias(&mut aliases, "model.embed_tokens.weight");
                push_alias(&mut aliases, "model.language_model.embed_tokens.weight");
            }
            "norm.weight" => {
                push_alias(&mut aliases, "output_norm.weight");
                push_alias(&mut aliases, "model.norm.weight");
                push_alias(&mut aliases, "model.language_model.norm.weight");
            }
            "lm_head.weight" => push_alias(&mut aliases, "output.weight"),
            _ => {
                let Some(layer_body) = body.strip_prefix("layers.") else {
                    continue;
                };
                let Some((layer, suffix)) = layer_body.split_once('.') else {
                    continue;
                };
                if layer.is_empty() || !layer.bytes().all(|byte| byte.is_ascii_digit()) {
                    continue;
                }
                push_alias(&mut aliases, format!("model.layers.{layer}.{suffix}"));
                push_alias(
                    &mut aliases,
                    format!("model.language_model.layers.{layer}.{suffix}"),
                );
                if let Some(gguf_suffix) = hf_layers_to_gguf(suffix) {
                    push_alias(&mut aliases, format!("blk.{layer}.{gguf_suffix}"));
                }
            }
        }
    }

    match name {
        "token_embd.weight" => {
            push_alias(&mut aliases, "model.embed_tokens.weight");
            push_alias(&mut aliases, "model.language_model.embed_tokens.weight");
        }
        "output.weight" => push_alias(&mut aliases, "lm_head.weight"),
        "output_norm.weight" => {
            push_alias(&mut aliases, "model.norm.weight");
            push_alias(&mut aliases, "model.language_model.norm.weight");
        }
        _ => {
            if let Some(layer_body) = name.strip_prefix("blk.") {
                if let Some((layer, suffix)) = layer_body.split_once('.') {
                    if !layer.is_empty() && layer.bytes().all(|byte| byte.is_ascii_digit()) {
                        if let Some(hf_suffix) = gguf_layers_to_hf(suffix) {
                            push_alias(&mut aliases, format!("model.layers.{layer}.{hf_suffix}"));
                            push_alias(
                                &mut aliases,
                                format!("model.language_model.layers.{layer}.{hf_suffix}"),
                            );
                        }
                    }
                }
            }
        }
    }
    aliases
}

/// Canonical llama.cpp-style tensor name for common Qwen/Llama Hugging Face names.
/// Unknown names are returned unchanged.
pub fn canonical_tensor_name(name: &str) -> String {
    for alias in tensor_alias_candidates(name) {
        if alias.starts_with("blk.")
            || matches!(
                alias.as_str(),
                "token_embd.weight" | "output.weight" | "output_norm.weight"
            )
        {
            return alias;
        }
    }
    name.to_string()
}

/// Metadata for one GGUF tensor without any payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelTensorMetadata {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub byte_len: u64,
    /// One-based shard index.
    pub shard: usize,
    /// Resolved shard file containing the payload.
    pub shard_path: PathBuf,
    /// Absolute byte offset in the shard file.
    pub file_offset: u64,
    /// Raw GGML type id.
    pub ggml_type: u32,
    /// Contiguous logical elements per row.
    pub row_len: usize,
    /// Number of contiguous rows.
    pub row_count: usize,
    /// Packed byte stride of one contiguous row.
    pub row_bytes: u64,
}

impl ModelTensorMetadata {
    /// Number of logical elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn from_lazy(tensor: &LazyGgufTensor) -> Self {
        Self {
            name: tensor.name.clone(),
            dtype: tensor.dtype,
            shape: tensor.shape.clone(),
            byte_len: tensor.byte_len,
            shard: tensor.shard,
            shard_path: tensor.shard_path.clone(),
            file_offset: tensor.file_offset,
            ggml_type: tensor.ggml_type,
            row_len: tensor.row_len,
            row_count: tensor.row_count,
            row_bytes: tensor.row_bytes,
        }
    }
}

/// A loaded tensor with its source shard and absolute shard-file offset.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelTensor {
    pub name: String,
    pub tensor: Tensor,
    /// One-based shard index.
    pub shard: usize,
    /// Absolute byte offset in the shard file.
    pub file_offset: u64,
}

impl ModelTensor {
    /// Packed payload bytes held by this tensor.
    pub fn byte_len(&self) -> usize {
        self.tensor.data().len()
    }
}

/// Description of one resolved shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    /// One-based shard index.
    pub index: usize,
    pub path: PathBuf,
    /// Whether this shard's payloads were loaded into the model.
    pub selected: bool,
    pub tensor_count: usize,
}

/// Whether a [`Model`] is the main model or an `mmproj` projector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRole {
    Model,
    Projector,
}

/// A loaded GGUF model with indexed tensors and optional projector.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    config: ModelConfig,
    role: ModelRole,
    header: GgufFile,
    architecture: ModelArchitecture,
    shards: Vec<ShardInfo>,
    tensors: BTreeMap<String, ModelTensor>,
    tensor_metadata_map: BTreeMap<String, ModelTensorMetadata>,
    total_payload_bytes: u64,
    projector: Option<Box<Model>>,
    lazy: Option<Arc<GgufLazySet>>,
}

impl Model {
    /// Open a model using [`ModelConfig`], loading all selected shard payloads and any
    /// selected projector under the configured combined memory budget.
    pub fn open(config: ModelConfig) -> Result<Self, ModelError> {
        let mut model = Self::load_gguf(&config, ModelRole::Model, config.max_memory_bytes)?;
        if let Some(projector_path) = resolve_mmproj_path(&config)? {
            let remaining = config
                .max_memory_bytes
                .saturating_sub(model.total_payload_bytes);
            let projector_config = ModelConfig {
                path: projector_path,
                shard_selection: ShardSelection::All,
                mmproj: MmprojSelection::None,
                max_memory_bytes: remaining,
            };
            let projector =
                match Self::load_gguf(&projector_config, ModelRole::Projector, remaining) {
                    Ok(projector) => projector,
                    Err(ModelError::MemoryBudgetExceeded { required, .. }) => {
                        let combined =
                            model
                                .total_payload_bytes
                                .checked_add(required)
                                .ok_or_else(|| ModelError::PayloadOverflow {
                                    path: model.config.path.clone(),
                                })?;
                        return Err(ModelError::MemoryBudgetExceeded {
                            required: combined,
                            limit: config.max_memory_bytes,
                        });
                    }
                    Err(error) => return Err(error),
                };
            model.projector = Some(Box::new(projector));
        }
        Ok(model)
    }

    /// Convenience wrapper around [`Model::open`] with default options.
    pub fn open_path(path: impl Into<PathBuf>) -> Result<Self, ModelError> {
        Self::open(ModelConfig::new(path))
    }

    /// Open a metadata-only model for lazy inspection and Qwen4 configuration checks.
    ///
    /// Every resolved shard is opened and its header/metadata/tensor directory is parsed
    /// and validated, but no tensor payload bytes are loaded. The returned [`Model`] has
    /// correct architecture, metadata, tensor names/shapes/dtypes and row geometry
    /// (via [`Self::tensor_metadata`]) and an attached [`GgufLazySet`] for raw
    /// positional reads ([`Self::read_gguf_raw_range`]) and selected-row
    /// dequantization ([`Self::read_tensor_rows_range`]). If the config selects an
    /// `mmproj`, it is
    /// opened in the same metadata-only mode. `shard_selection` is ignored because all
    /// resolved shards are needed for the metadata index; `shards()[..].selected` is
    /// false and `total_payload_bytes()` is zero.
    pub fn open_metadata(config: ModelConfig) -> Result<Self, ModelError> {
        let mut model = Self::load_metadata_only(&config, ModelRole::Model)?;
        if let Some(projector_path) = resolve_mmproj_path(&config)? {
            let projector_config = ModelConfig {
                path: projector_path,
                shard_selection: ShardSelection::All,
                mmproj: MmprojSelection::None,
                max_memory_bytes: config.max_memory_bytes,
            };
            let projector = Self::load_metadata_only(&projector_config, ModelRole::Projector)?;
            model.projector = Some(Box::new(projector));
        }
        Ok(model)
    }

    /// Convenience wrapper around [`Model::open_metadata`].
    pub fn open_metadata_path(path: impl Into<PathBuf>) -> Result<Self, ModelError> {
        Self::open_metadata(ModelConfig::new(path))
    }

    /// Open one projector file in metadata-only mode (no payload bytes loaded).
    pub(crate) fn open_metadata_projector(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let config = ModelConfig::new(path.as_ref());
        Self::load_metadata_only(&config, ModelRole::Projector)
    }

    fn load_metadata_only(config: &ModelConfig, role: ModelRole) -> Result<Self, ModelError> {
        let paths = resolve_gguf_shards(&config.path)?;
        let lazy = GgufLazySet::open(&paths).map_err(|source| ModelError::GgufLazy { source })?;
        let architecture =
            ModelArchitecture::from_gguf(lazy.primary_header(), role == ModelRole::Model)?;
        let header = lazy.primary_header().clone();
        let shards = lazy
            .shards()
            .iter()
            .map(|shard| ShardInfo {
                index: shard.index,
                path: shard.path.clone(),
                selected: false,
                tensor_count: shard.header.tensors.len(),
            })
            .collect();
        let tensor_metadata_map = lazy
            .tensors()
            .map(|tensor| (tensor.name.clone(), ModelTensorMetadata::from_lazy(tensor)))
            .collect();
        Ok(Self {
            config: config.clone(),
            role,
            header,
            architecture,
            shards,
            tensors: BTreeMap::new(),
            tensor_metadata_map,
            total_payload_bytes: 0,
            projector: None,
            lazy: Some(Arc::new(lazy)),
        })
    }

    fn load_gguf(
        config: &ModelConfig,
        role: ModelRole,
        memory_limit: u64,
    ) -> Result<Self, ModelError> {
        let paths = resolve_gguf_shards(&config.path)?;
        let available = paths.len();
        let selected: Vec<bool> = match config.shard_selection {
            ShardSelection::All => vec![true; available],
            ShardSelection::Only(requested) => {
                if requested == 0 || requested > available {
                    return Err(ModelError::InvalidShardSelection {
                        requested,
                        available,
                    });
                }
                (0..available).map(|index| index + 1 == requested).collect()
            }
        };

        let mut headers = Vec::with_capacity(paths.len());
        for path in &paths {
            headers.push(
                GgufFile::from_path(path).map_err(|source| ModelError::Gguf {
                    path: path.clone(),
                    source,
                })?,
            );
        }
        let architecture = ModelArchitecture::from_gguf(&headers[0], role == ModelRole::Model)?;

        let mut required_bytes = 0u64;
        for (index, &is_selected) in selected.iter().enumerate() {
            if !is_selected {
                continue;
            }
            let shard_bytes = shard_payload_bytes(&headers[index], &paths[index])?;
            required_bytes = required_bytes.checked_add(shard_bytes).ok_or_else(|| {
                ModelError::PayloadOverflow {
                    path: paths[index].clone(),
                }
            })?;
        }
        if required_bytes > memory_limit {
            return Err(ModelError::MemoryBudgetExceeded {
                required: required_bytes,
                limit: memory_limit,
            });
        }

        let mut tensors: BTreeMap<String, ModelTensor> = BTreeMap::new();
        let mut tensor_metadata_map: BTreeMap<String, ModelTensorMetadata> = BTreeMap::new();
        let mut total_payload_bytes = 0u64;
        for (index, &is_selected) in selected.iter().enumerate() {
            if !is_selected {
                continue;
            }
            let path = &paths[index];
            let loaded =
                tensors::load_gguf_tensors(path).map_err(|source| ModelError::TensorLoad {
                    path: path.clone(),
                    source,
                })?;
            let header = &headers[index];
            if loaded.len() != header.tensors.len() {
                return Err(ModelError::TensorDirectoryMismatch {
                    path: path.clone(),
                    message: format!(
                        "header lists {} tensors but loader returned {}",
                        header.tensors.len(),
                        loaded.len()
                    ),
                });
            }
            for (info, named) in header.tensors.iter().zip(loaded) {
                if named.name != info.name {
                    return Err(ModelError::TensorDirectoryMismatch {
                        path: path.clone(),
                        message: format!(
                            "expected tensor {:?}, loader returned {:?}",
                            info.name, named.name
                        ),
                    });
                }
                let dtype = DType::from_ggml_type(info.ggml_type).map_err(|source| {
                    ModelError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source,
                    }
                })?;
                let shape = shape_from_gguf_dims(&info.dims).map_err(|source| {
                    ModelError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source,
                    }
                })?;
                if named.tensor.dtype() != dtype || named.tensor.shape() != shape.as_slice() {
                    return Err(ModelError::TensorDirectoryMismatch {
                        path: path.clone(),
                        message: format!(
                            "loaded tensor {:?} does not match header dtype/shape",
                            info.name
                        ),
                    });
                }
                let file_offset = header
                    .data_offset
                    .checked_add(info.offset)
                    .ok_or_else(|| ModelError::PayloadOverflow { path: path.clone() })?;
                let byte_len = u64::try_from(named.tensor.data().len())
                    .map_err(|_| ModelError::PayloadOverflow { path: path.clone() })?;
                let row_len = *shape.last().ok_or_else(|| ModelError::TensorMetadata {
                    path: path.clone(),
                    tensor: info.name.clone(),
                    source: TensorError::EmptyShape,
                })?;
                let row_bytes =
                    dtype
                        .row_size(row_len)
                        .map_err(|source| ModelError::TensorMetadata {
                            path: path.clone(),
                            tensor: info.name.clone(),
                            source,
                        })?;
                let row_count = shape[..shape.len() - 1]
                    .iter()
                    .try_fold(1usize, |total, &dim| total.checked_mul(dim))
                    .ok_or_else(|| ModelError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source: TensorError::ShapeOverflow,
                    })?;
                let row_bytes = u64::try_from(row_bytes)
                    .map_err(|_| ModelError::PayloadOverflow { path: path.clone() })?;
                total_payload_bytes = total_payload_bytes
                    .checked_add(byte_len)
                    .ok_or_else(|| ModelError::PayloadOverflow { path: path.clone() })?;
                let name = named.name;
                if let Some(existing) = tensors.get(&name) {
                    return Err(ModelError::DuplicateTensor {
                        name,
                        first_shard: existing.shard,
                        second_shard: index + 1,
                    });
                }
                tensor_metadata_map.insert(
                    name.clone(),
                    ModelTensorMetadata {
                        name: name.clone(),
                        dtype,
                        shape: shape.clone(),
                        byte_len,
                        shard: index + 1,
                        shard_path: path.clone(),
                        file_offset,
                        ggml_type: info.ggml_type,
                        row_len,
                        row_count,
                        row_bytes,
                    },
                );
                tensors.insert(
                    name.clone(),
                    ModelTensor {
                        name,
                        tensor: named.tensor,
                        shard: index + 1,
                        file_offset,
                    },
                );
            }
        }
        if total_payload_bytes != required_bytes {
            return Err(ModelError::TensorDirectoryMismatch {
                path: config.path.clone(),
                message: format!(
                    "loaded {total_payload_bytes} payload bytes, header expected {required_bytes}"
                ),
            });
        }

        let shards = headers
            .iter()
            .enumerate()
            .map(|(index, header)| ShardInfo {
                index: index + 1,
                path: paths[index].clone(),
                selected: selected[index],
                tensor_count: header.tensors.len(),
            })
            .collect();
        let header = headers.remove(0);
        Ok(Self {
            config: config.clone(),
            role,
            header,
            architecture,
            shards,
            tensors,
            tensor_metadata_map,
            total_payload_bytes,
            projector: None,
            lazy: None,
        })
    }

    /// The configuration used to load this model.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether this is a main model or a projector.
    pub fn role(&self) -> ModelRole {
        self.role
    }

    /// The primary GGUF header (always shard 1, including when only another shard is selected).
    pub fn header(&self) -> &GgufFile {
        &self.header
    }

    /// The primary GGUF metadata map.
    pub fn metadata(&self) -> &MetadataMap {
        &self.header.metadata
    }

    /// Display name from the primary GGUF metadata, if present.
    pub fn name(&self) -> Option<&str> {
        self.header.name()
    }

    /// Parsed architecture metadata from shard 1.
    pub fn architecture(&self) -> &ModelArchitecture {
        &self.architecture
    }

    /// All resolved shards and whether each was selected for payload loading.
    pub fn shards(&self) -> &[ShardInfo] {
        &self.shards
    }

    fn lookup_tensor_entry(&self, name: &str) -> Option<&ModelTensor> {
        for candidate in tensor_alias_candidates(name) {
            if let Some(entry) = self.tensors.get(&candidate) {
                return Some(entry);
            }
        }
        None
    }

    fn lookup_tensor_metadata(&self, name: &str) -> Option<&ModelTensorMetadata> {
        for candidate in tensor_alias_candidates(name) {
            if let Some(entry) = self.tensor_metadata_map.get(&candidate) {
                return Some(entry);
            }
        }
        None
    }

    /// Look up a loaded tensor by exact name or a common Qwen/Llama alias.
    ///
    /// A metadata-only model returns `None` because it holds no payload tensors; use
    /// [`Self::tensor_metadata`] for names, shapes and dtypes, and
    /// [`Self::read_gguf_raw_range`] for lazy payload windows.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.lookup_tensor_entry(name).map(|entry| &entry.tensor)
    }

    /// Look up tensor metadata (name, dtype, shape, byte length, shard/offset) without
    /// requiring a payload allocation. Works for eager and metadata-only models.
    pub fn tensor_metadata(&self, name: &str) -> Option<&ModelTensorMetadata> {
        self.lookup_tensor_metadata(name)
    }

    /// Iterate tensor metadata in exact-name order.
    pub fn tensor_metadata_iter(&self) -> impl Iterator<Item = &ModelTensorMetadata> {
        self.tensor_metadata_map.values()
    }

    /// Look up a tensor entry with shard and file-offset metadata.
    pub fn tensor_entry(&self, name: &str) -> Option<&ModelTensor> {
        self.lookup_tensor_entry(name)
    }

    /// Look up a tensor by name or alias, returning a typed error when absent.
    pub fn require_tensor(&self, name: &str) -> Result<&Tensor, ModelError> {
        self.tensor(name).ok_or_else(|| ModelError::MissingTensor {
            name: name.to_string(),
        })
    }

    /// Iterate loaded tensors in name order (empty for a metadata-only model).
    pub fn tensors(&self) -> impl Iterator<Item = &ModelTensor> {
        self.tensors.values()
    }

    /// Iterate tensor names in name order, including metadata-only tensors.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_metadata_map.keys().map(String::as_str)
    }

    /// Number of indexed tensors (loaded tensors for eager models; all resolved shard
    /// metadata entries for metadata-only models).
    pub fn tensor_count(&self) -> usize {
        self.tensor_metadata_map.len()
    }

    /// Whether this model was opened through [`Self::open_metadata`] with no payloads.
    pub fn is_metadata_only(&self) -> bool {
        self.lazy.is_some()
    }

    /// The attached lazy GGUF set for metadata-only models.
    pub fn lazy_gguf(&self) -> Option<&GgufLazySet> {
        self.lazy.as_deref()
    }

    /// Read a bounded raw GGUF payload window by tensor name.
    ///
    /// Metadata-only models read from the owning shard file positionally using their
    /// attached [`GgufLazySet`]. Eager models copy from the already-loaded raw tensor
    /// bytes. The offset is relative to the start of the tensor payload.
    pub fn read_gguf_raw_range(
        &self,
        name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), ModelError> {
        if let Some(lazy) = &self.lazy {
            return lazy
                .read_tensor_range(name, offset, out)
                .map_err(Self::map_lazy_error);
        }
        let entry = self
            .lookup_tensor_entry(name)
            .ok_or_else(|| ModelError::MissingTensor {
                name: name.to_string(),
            })?;
        let data = entry.tensor.data();
        let length = out.len() as u64;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| ModelError::PayloadOverflow {
                path: self.config.path.clone(),
            })?;
        if end > data.len() as u64 {
            return Err(ModelError::GgufRangeOutOfBounds {
                name: entry.name.clone(),
                offset,
                length,
                available: data.len() as u64,
            });
        }
        let start = usize::try_from(offset).map_err(|_| ModelError::PayloadOverflow {
            path: self.config.path.clone(),
        })?;
        out.copy_from_slice(&data[start..start + out.len()]);
        Ok(())
    }

    /// Read a complete raw GGUF tensor payload by name.
    ///
    /// This allocates the tensor payload; prefer [`Self::read_gguf_raw_range`] for large
    /// tensors.
    pub fn read_gguf_raw(&self, name: &str) -> Result<Vec<u8>, ModelError> {
        if let Some(lazy) = &self.lazy {
            return lazy.read_tensor(name).map_err(Self::map_lazy_error);
        }
        let entry = self
            .lookup_tensor_entry(name)
            .ok_or_else(|| ModelError::MissingTensor {
                name: name.to_string(),
            })?;
        Ok(entry.tensor.data().to_vec())
    }

    /// Read and dequantize only the requested contiguous rows of a tensor.
    ///
    /// Metadata-only models read the requested byte span positionally through their
    /// attached [`GgufLazySet`] and dequantize only those rows; eager models slice
    /// the already-loaded bytes. Row indices refer to the flattened outer
    /// dimensions, and quantized dtypes use the row stride exposed in
    /// [`Self::tensor_metadata`].
    pub fn read_tensor_rows_range(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<Vec<f32>, ModelError> {
        if let Some(lazy) = &self.lazy {
            return lazy
                .read_tensor_rows_range(name, row_start, row_count)
                .map_err(Self::map_lazy_error);
        }
        let metadata =
            self.lookup_tensor_metadata(name)
                .ok_or_else(|| ModelError::MissingTensor {
                    name: name.to_string(),
                })?;
        let entry = self
            .lookup_tensor_entry(name)
            .ok_or_else(|| ModelError::MissingTensor {
                name: name.to_string(),
            })?;
        let end_row = row_start
            .checked_add(row_count)
            .ok_or_else(|| ModelError::GgufLazy {
                source: GgufLazyError::SizeOverflow {
                    path: metadata.shard_path.clone(),
                },
            })?;
        if end_row > metadata.row_count {
            return Err(ModelError::GgufRowRangeOutOfBounds {
                name: metadata.name.clone(),
                row_start,
                row_count,
                total_rows: metadata.row_count,
            });
        }
        if row_count == 0 {
            return Ok(Vec::new());
        }
        let row_bytes =
            usize::try_from(metadata.row_bytes).map_err(|_| ModelError::PayloadOverflow {
                path: metadata.shard_path.clone(),
            })?;
        let byte_start =
            row_start
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::PayloadOverflow {
                    path: metadata.shard_path.clone(),
                })?;
        let byte_length =
            row_count
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::PayloadOverflow {
                    path: metadata.shard_path.clone(),
                })?;
        let byte_end =
            byte_start
                .checked_add(byte_length)
                .ok_or_else(|| ModelError::PayloadOverflow {
                    path: metadata.shard_path.clone(),
                })?;
        let data = entry.tensor.data();
        if byte_end > data.len() {
            return Err(ModelError::GgufRangeOutOfBounds {
                name: metadata.name.clone(),
                offset: byte_start as u64,
                length: byte_length as u64,
                available: data.len() as u64,
            });
        }
        let row_tensor = Tensor::new(
            metadata.dtype,
            [row_count, metadata.row_len],
            data[byte_start..byte_end].to_vec(),
        )
        .map_err(|source| ModelError::GgufRowDequantize {
            name: metadata.name.clone(),
            source,
        })?;
        let values = row_tensor
            .dequantize_to_f32()
            .map_err(|source| ModelError::GgufRowDequantize {
                name: metadata.name.clone(),
                source,
            })?
            .into_vec();
        Ok(values)
    }

    fn map_lazy_error(error: GgufLazyError) -> ModelError {
        match error {
            GgufLazyError::MissingTensor { name } => ModelError::MissingTensor { name },
            GgufLazyError::RowRangeOutOfBounds {
                name,
                row_start,
                row_count,
                total_rows,
            } => ModelError::GgufRowRangeOutOfBounds {
                name,
                row_start,
                row_count,
                total_rows,
            },
            GgufLazyError::Dequantize { name, source } => {
                ModelError::GgufRowDequantize { name, source }
            }
            source => ModelError::GgufLazy { source },
        }
    }

    /// Packed tensor payload bytes held by this model (excluding any projector).
    pub fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }

    /// Packed tensor payload bytes held by this model plus any loaded projector.
    pub fn total_loaded_bytes(&self) -> u64 {
        self.total_payload_bytes.saturating_add(
            self.projector
                .as_deref()
                .map_or(0, Model::total_loaded_bytes),
        )
    }

    /// The loaded projector, when one was selected.
    pub fn projector(&self) -> Option<&Model> {
        self.projector.as_deref()
    }
}

fn shard_payload_bytes(header: &GgufFile, path: &Path) -> Result<u64, ModelError> {
    let mut total = 0u64;
    for info in &header.tensors {
        let dtype =
            DType::from_ggml_type(info.ggml_type).map_err(|source| ModelError::TensorMetadata {
                path: path.to_path_buf(),
                tensor: info.name.clone(),
                source,
            })?;
        let shape =
            shape_from_gguf_dims(&info.dims).map_err(|source| ModelError::TensorMetadata {
                path: path.to_path_buf(),
                tensor: info.name.clone(),
                source,
            })?;
        let bytes = expected_bytes(dtype, &shape).map_err(|source| ModelError::TensorMetadata {
            path: path.to_path_buf(),
            tensor: info.name.clone(),
            source,
        })?;
        let bytes = u64::try_from(bytes).map_err(|_| ModelError::PayloadOverflow {
            path: path.to_path_buf(),
        })?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| ModelError::PayloadOverflow {
                path: path.to_path_buf(),
            })?;
    }
    Ok(total)
}

/// Resolve a GGUF path to its shards.
///
/// A path without the llama.cpp `-NNNNN-of-MMMMM.gguf` suffix resolves to itself. A matching
/// split path resolves to shard 1 through N in order and reports any missing shard. This
/// follows the upstream `gguf_split_paths` contract: every named shard must exist.
pub fn resolve_gguf_shards(path: impl AsRef<Path>) -> Result<Vec<PathBuf>, ModelError> {
    let path = path.as_ref();
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some(at) = name.rfind("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let bytes = name.as_bytes();
    if at < 6
        || bytes[at - 6] != b'-'
        || name.len() != at + 14
        || &bytes[at + 9..at + 14] != b".gguf"
    {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut number = 0usize;
    let mut total = 0usize;
    for digit in 0..5 {
        let current = bytes[at - 5 + digit];
        let wanted = bytes[at + 4 + digit];
        if !current.is_ascii_digit() || !wanted.is_ascii_digit() {
            return Ok(vec![path.to_path_buf()]);
        }
        number = number * 10 + usize::from(current - b'0');
        total = total * 10 + usize::from(wanted - b'0');
    }
    if total == 0 || number == 0 || number > total {
        return Ok(vec![path.to_path_buf()]);
    }
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let mut shards = Vec::with_capacity(total);
    for shard in 1..=total {
        let mut shard_name = name.to_string();
        shard_name.replace_range(at - 5..at, &format!("{shard:05}"));
        let candidate = parent.join(shard_name);
        let is_file = std::fs::metadata(&candidate)
            .map(|metadata| metadata.is_file())
            .unwrap_or(false);
        if !is_file {
            return Err(ModelError::MissingShard {
                path: candidate,
                shard,
                total,
            });
        }
        shards.push(candidate);
    }
    Ok(shards)
}

pub(crate) fn resolve_mmproj_path(config: &ModelConfig) -> Result<Option<PathBuf>, ModelError> {
    match &config.mmproj {
        MmprojSelection::None => Ok(None),
        MmprojSelection::Path(path) => Ok(Some(path.clone())),
        MmprojSelection::Auto => {
            let directory = config
                .path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let entries = std::fs::read_dir(directory).map_err(|error| ModelError::Io {
                path: directory.to_path_buf(),
                message: error.to_string(),
            })?;
            let mut candidates = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|error| ModelError::Io {
                    path: directory.to_path_buf(),
                    message: error.to_string(),
                })?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                    continue;
                };
                let lowered = name.to_ascii_lowercase();
                if lowered.starts_with("mmproj") && lowered.ends_with(".gguf") {
                    candidates.push(path);
                }
            }
            candidates.sort();
            match candidates.len() {
                0 => Ok(None),
                1 => Ok(candidates.pop()),
                _ => Err(ModelError::AmbiguousMmproj {
                    directory: directory.to_path_buf(),
                    candidates,
                }),
            }
        }
    }
}

/// Native container v1.x 4 KiB layout marker.
pub const BITINF_PAGE_SIZE: u64 = 4096;
/// Native container v1.x 16 KiB layout page size.
pub const BITINF_PAGE_SIZE_16K: u64 = 16384;
/// Minimum header frame read by the native reader.
pub const BITINF_HEADER_FRAME_BYTES: usize = 4096;
/// Number of section entries in the container header.
pub const BITINF_NUM_SECTIONS: usize = 6;
/// Native container magic bytes.
pub const BITINF_MAGIC: [u8; 8] = [b'S', b'T', b'R', b'A', b'T', b'A', 0x00, 0x01];

/// Native container layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitInfLayout {
    Page4K,
    Page16K,
}

/// Native container profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitInfProfile {
    Tiered,
    Unified,
    EngramShard,
    VisionShard,
    Unknown(u16),
}

/// One 64-byte container section table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitInfSection {
    pub file_offset: u64,
    pub byte_length: u64,
    pub sha256: [u8; 32],
    pub section_id: u32,
    pub flags: u32,
    pub reserved: u64,
}

/// Parsed native container header frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitInfHeader {
    pub flags: u32,
    pub format_minor: u8,
    pub profile: BitInfProfile,
    pub num_sections: u16,
    pub layout: BitInfLayout,
    pub page_size: u32,
    pub section_table_offset: u32,
    pub tile_layout_id: u16,
    pub sections: [BitInfSection; BITINF_NUM_SECTIONS],
    pub engram_shard_sha256: [u8; 32],
    pub file_size: u64,
}

impl BitInfHeader {
    /// Look up a section by id (`0..6`).
    pub fn section(&self, section_id: usize) -> Option<&BitInfSection> {
        self.sections.get(section_id)
    }

    /// Whether the header profile marks this as a vision shard.
    pub fn is_vision_shard(&self) -> bool {
        self.profile == BitInfProfile::VisionShard
    }
}

/// Maximum decompressed container manifest size accepted by this reader.
pub const MAX_BITINF_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug)]
enum ZstdFrameError {
    NeedsLibrary,
    Invalid(String),
    TooLarge,
}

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
    type FindFrameSize = unsafe extern "C" fn(*const c_void, usize) -> usize;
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
        find_frame_size: FindFrameSize,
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
                    Some(find_frame_size),
                    Some(is_error),
                    Some(error_name),
                ) = (
                    symbol("ZSTD_createDStream"),
                    symbol("ZSTD_freeDStream"),
                    symbol("ZSTD_initDStream"),
                    symbol("ZSTD_decompressStream"),
                    symbol("ZSTD_findFrameCompressedSize"),
                    symbol("ZSTD_isError"),
                    symbol("ZSTD_getErrorName"),
                )
                else {
                    continue;
                };
                let api = unsafe {
                    Api {
                        create: std::mem::transmute::<*mut c_void, Create>(create),
                        free: std::mem::transmute::<*mut c_void, Free>(free),
                        init: std::mem::transmute::<*mut c_void, Init>(init),
                        decompress: std::mem::transmute::<*mut c_void, DecompressStream>(
                            decompress,
                        ),
                        find_frame_size: std::mem::transmute::<*mut c_void, FindFrameSize>(
                            find_frame_size,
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

    #[cfg(test)]
    pub fn available() -> bool {
        load().is_some()
    }

    pub fn decompress(raw: &[u8], limit: u64) -> Option<Result<Vec<u8>, String>> {
        let api = load()?;
        Some(unsafe { decompress_frame(api, raw, limit) })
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

    unsafe fn decompress_frame(api: Api, raw: &[u8], limit: u64) -> Result<Vec<u8>, String> {
        let frame_size = unsafe { (api.find_frame_size)(raw.as_ptr().cast(), raw.len()) };
        if unsafe { (api.is_error)(frame_size) } != 0 {
            return Err(unsafe { error_name(api, frame_size) });
        }
        if frame_size == 0 || frame_size > raw.len() {
            return Err("zstd frame size is invalid".to_string());
        }
        unsafe { decompress_with(api, &raw[..frame_size], limit) }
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

fn decode_zstd_frame(raw: &[u8], limit: u64) -> Result<Vec<u8>, String> {
    match decode_zstd_stored(raw, limit) {
        Ok(output) => Ok(output),
        Err(ZstdFrameError::NeedsLibrary) => match zstd_runtime::decompress(raw, limit) {
            Some(Ok(output)) => Ok(output),
            Some(Err(message)) => Err(format!("zstd decompression failed: {message}")),
            None => {
                Err("manifest is compressed with zstd, but libzstd is not available".to_string())
            }
        },
        Err(ZstdFrameError::Invalid(message)) => Err(message),
        Err(ZstdFrameError::TooLarge) => Err(format!(
            "decompressed manifest exceeds the {limit}-byte limit"
        )),
    }
}

fn decode_zstd_stored(raw: &[u8], limit: u64) -> Result<Vec<u8>, ZstdFrameError> {
    if raw.len() < 6 || read_u32_le(raw, 0) != 0xFD2F_B528 {
        return Err(ZstdFrameError::Invalid(
            "Section 0 is not a zstd frame".to_string(),
        ));
    }
    let descriptor = raw[4];
    let single_segment = (descriptor >> 5) & 1 == 1;
    let mut pos = 5usize;
    if !single_segment {
        if pos >= raw.len() {
            return Err(ZstdFrameError::Invalid(
                "Section 0 is cut short".to_string(),
            ));
        }
        pos += 1;
    }
    let dictionary_size = [0usize, 1, 2, 4][(descriptor & 3) as usize];
    let fcs_size = match descriptor >> 6 {
        0 if single_segment => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if pos + dictionary_size + fcs_size > raw.len() {
        return Err(ZstdFrameError::Invalid(
            "Section 0 is cut short".to_string(),
        ));
    }
    pos += dictionary_size;
    if fcs_size > 0 {
        let mut content_size = 0u64;
        for index in 0..fcs_size {
            content_size |= u64::from(raw[pos + index]) << (8 * index);
        }
        if fcs_size == 2 {
            content_size += 256;
        }
        if content_size > limit {
            return Err(ZstdFrameError::TooLarge);
        }
    }
    pos += fcs_size;
    let mut output = Vec::new();
    loop {
        if pos + 3 > raw.len() {
            return Err(ZstdFrameError::Invalid(
                "Section 0 is cut short".to_string(),
            ));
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
                    return Err(ZstdFrameError::Invalid(
                        "Section 0 is cut short".to_string(),
                    ));
                }
                if output.len() as u64 + size as u64 > limit {
                    return Err(ZstdFrameError::TooLarge);
                }
                output.extend_from_slice(&raw[pos..pos + size]);
                pos += size;
            }
            1 => {
                if pos >= raw.len() {
                    return Err(ZstdFrameError::Invalid(
                        "Section 0 is cut short".to_string(),
                    ));
                }
                if output.len() as u64 + size as u64 > limit {
                    return Err(ZstdFrameError::TooLarge);
                }
                output.extend(std::iter::repeat_n(raw[pos], size));
                pos += 1;
            }
            _ => return Err(ZstdFrameError::NeedsLibrary),
        }
        if last {
            return Ok(output);
        }
    }
}

/// One tensor entry from a container manifest tensor table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitInfTensorInfo {
    pub name: String,
    pub format: Option<String>,
    pub shape: Vec<usize>,
    /// Byte offset relative to the start of this tensor's section.
    pub offset: u64,
    pub bytes: u64,
    /// Section 1 for trunk tensors, section 2 for `section2_preknowing`.
    pub section: u8,
}

/// Parsed container Section 0 manifest fields used by model loading.
#[derive(Debug, Clone, PartialEq)]
pub struct BitInfManifest {
    pub raw: Value,
    pub arch: Option<String>,
    pub format: Option<String>,
    pub model_name: Option<String>,
    pub tier: Option<String>,
    pub geometry: Option<String>,
    pub shard_role: Option<String>,
    pub hidden_size: Option<usize>,
    pub intermediate_size: Option<usize>,
    pub num_layers: Option<usize>,
    pub num_physical_layers: Option<usize>,
    pub experts_per_layer: Option<usize>,
    pub top_k: Option<usize>,
    pub trunk_tensors: Vec<BitInfTensorInfo>,
    pub section2_tensors: Vec<BitInfTensorInfo>,
}

impl BitInfManifest {
    fn from_value(value: Value) -> Result<Self, String> {
        if !value.is_object() {
            return Err("manifest is not a JSON object".to_string());
        }
        let arch = first_string(
            &value,
            &[
                &["arch"],
                &["config", "model_type"],
                &["config", "text_config", "model_type"],
            ],
        )?;
        let hidden_size = first_usize(
            &value,
            &[
                &["config", "text_config", "hidden_size"],
                &["config", "hidden_size"],
                &["hidden_size"],
            ],
        )?;
        let intermediate_size = first_usize(
            &value,
            &[
                &["config", "text_config", "moe_intermediate_size"],
                &["config", "moe_intermediate_size"],
                &["intermediate_size"],
            ],
        )?;
        let num_layers = first_usize(
            &value,
            &[
                &["config", "text_config", "num_hidden_layers"],
                &["config", "num_hidden_layers"],
                &["num_layers"],
            ],
        )?;
        let num_physical_layers = first_usize(
            &value,
            &[&["num_physical_layers"], &["config", "num_physical_layers"]],
        )?;
        let experts_per_layer = first_usize(
            &value,
            &[
                &["num_experts_per_layer"],
                &["num_experts"],
                &["config", "text_config", "num_experts"],
                &["config", "num_experts"],
            ],
        )?;
        let top_k = first_usize(
            &value,
            &[
                &["top_k"],
                &["num_experts_per_tok"],
                &["config", "text_config", "num_experts_per_tok"],
                &["config", "num_experts_per_tok"],
            ],
        )?;
        let trunk_tensors = parse_bitinf_tensor_array(&value, "trunk_tensors", 1)?;
        let section2_tensors = parse_bitinf_tensor_array(&value, "section2_preknowing", 2)?;
        Ok(Self {
            raw: value.clone(),
            arch,
            format: first_string(&value, &[&["format"]])?,
            model_name: first_string(&value, &[&["model_name"]])?,
            tier: first_string(&value, &[&["tier"]])?,
            geometry: first_string(&value, &[&["geometry"]])?,
            shard_role: first_string(&value, &[&["shard_role"]])?,
            hidden_size,
            intermediate_size,
            num_layers,
            num_physical_layers,
            experts_per_layer,
            top_k,
            trunk_tensors,
            section2_tensors,
        })
    }

    /// Find a trunk tensor by exact name or common tensor alias.
    pub fn tensor(&self, name: &str) -> Option<&BitInfTensorInfo> {
        for candidate in tensor_alias_candidates(name) {
            if let Some(info) = self
                .trunk_tensors
                .iter()
                .find(|info| info.name == candidate)
            {
                return Some(info);
            }
        }
        None
    }

    /// Find a trunk tensor by exact name only.
    pub fn tensor_exact(&self, name: &str) -> Option<&BitInfTensorInfo> {
        self.trunk_tensors.iter().find(|info| info.name == name)
    }
}

fn json_path<'a>(value: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut current = value;
    for key in path {
        current = current.get(key)?;
    }
    Some(current)
}

fn first_string(value: &Value, paths: &[&[&str]]) -> Result<Option<String>, String> {
    for path in paths {
        if let Some(found) = json_path(value, path) {
            let string = found
                .as_str()
                .ok_or_else(|| format!("{} must be a string", path.join(".")))?;
            return Ok(Some(string.to_string()));
        }
    }
    Ok(None)
}

fn first_usize(value: &Value, paths: &[&[&str]]) -> Result<Option<usize>, String> {
    for path in paths {
        if let Some(found) = json_path(value, path) {
            let number = found
                .as_u64()
                .ok_or_else(|| format!("{} must be a non-negative integer", path.join(".")))?;
            let number = usize::try_from(number)
                .map_err(|_| format!("{} does not fit usize", path.join(".")))?;
            return Ok(Some(number));
        }
    }
    Ok(None)
}

fn parse_bitinf_tensor_array(
    value: &Value,
    key: &str,
    section: u8,
) -> Result<Vec<BitInfTensorInfo>, String> {
    let Some(entries) = value.get(key) else {
        return Ok(Vec::new());
    };
    let entries = entries
        .as_array()
        .ok_or_else(|| format!("{key} must be an array"))?;
    let mut output = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let object = entry
            .as_object()
            .ok_or_else(|| format!("{key}[{index}] must be an object"))?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| format!("{key}[{index}].name must be a non-empty string"))?
            .to_string();
        let offset = object
            .get("offset")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("{key}[{index}].offset must be a non-negative integer"))?;
        let bytes = object
            .get("bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("{key}[{index}].bytes must be a non-negative integer"))?;
        let format = match object.get("format") {
            Some(format) => Some(
                format
                    .as_str()
                    .ok_or_else(|| format!("{key}[{index}].format must be a string"))?
                    .to_string(),
            ),
            None => None,
        };
        let mut shape = Vec::new();
        if let Some(shape_value) = object.get("shape") {
            let dimensions = shape_value
                .as_array()
                .ok_or_else(|| format!("{key}[{index}].shape must be an array"))?;
            for (dimension_index, dimension) in dimensions.iter().enumerate() {
                let dimension = dimension.as_u64().ok_or_else(|| {
                    format!(
                        "{key}[{index}].shape[{dimension_index}] must be a non-negative integer"
                    )
                })?;
                shape.push(usize::try_from(dimension).map_err(|_| {
                    format!("{key}[{index}].shape[{dimension_index}] does not fit usize")
                })?);
            }
        }
        if output
            .iter()
            .any(|item: &BitInfTensorInfo| item.name == name)
        {
            return Err(format!("{key} contains duplicate tensor name {name:?}"));
        }
        output.push(BitInfTensorInfo {
            name,
            format,
            shape,
            offset,
            bytes,
            section,
        });
    }
    Ok(output)
}

/// One 32-byte container Section 3 expert directory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitInfExpertEntry {
    pub expert_id: u16,
    pub gu_code_id: u8,
    pub dn_code_id: u8,
    pub cluster_id: u16,
    pub flags: u16,
    pub body_offset: u64,
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

/// Typed Qwen4-style container expert slab decoded into row scales and S_K weight tensors.
#[derive(Debug, Clone, PartialEq)]
pub struct BitInfExpert {
    pub directory_index: usize,
    pub layer: Option<usize>,
    pub entry: BitInfExpertEntry,
    /// F16 `S_xd[I]` row scales (`shape = [I]`).
    pub scales: Tensor,
    /// F32 gate/up weights (`shape = [2*I, D]`) decoded from `gu_code_id`.
    pub gate_up: Tensor,
    /// F32 down weights (`shape = [D, I]`) decoded from `dn_code_id`.
    pub down: Tensor,
}

/// A bounded reader for native container headers and raw sections.
#[derive(Debug)]
pub struct BitInfFile {
    path: PathBuf,
    file: File,
    header: BitInfHeader,
    manifest: OnceLock<Result<BitInfManifest, ModelError>>,
}

impl BitInfFile {
    /// Open a container file by the upstream path and read/validate both supported header layouts.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|error| ModelError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
        let file_size = file
            .metadata()
            .map_err(|error| ModelError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            })?
            .len();
        if file_size < BITINF_HEADER_FRAME_BYTES as u64 {
            return Err(ModelError::InvalidBitInfHeader {
                path: path.to_path_buf(),
                message: format!(
                    "short {EXT} header frame ({} bytes, need {BITINF_HEADER_FRAME_BYTES})",
                    file_size
                ),
            });
        }
        let mut frame = [0u8; BITINF_HEADER_FRAME_BYTES];
        file.seek(SeekFrom::Start(0))
            .map_err(|error| ModelError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            })?;
        file.read_exact(&mut frame)
            .map_err(|error| ModelError::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            })?;
        let header = parse_bitinf_header(&frame, file_size).map_err(|message| {
            ModelError::InvalidBitInfHeader {
                path: path.to_path_buf(),
                message,
            }
        })?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            header,
            manifest: OnceLock::new(),
        })
    }

    /// The parsed header.
    pub fn header(&self) -> &BitInfHeader {
        &self.header
    }

    /// The path this reader was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read a complete raw section by id, with bounds and allocation checks.
    pub fn read_section(&self, section_id: usize) -> Result<Vec<u8>, ModelError> {
        let section = self.header.sections.get(section_id).ok_or_else(|| {
            ModelError::InvalidBitInfSection {
                path: self.path.clone(),
                section: section_id,
            }
        })?;
        let file_len = self.header.file_size;
        let length = usize::try_from(section.byte_length).map_err(|_| {
            ModelError::BitInfSectionOutOfBounds {
                path: self.path.clone(),
                section: section_id,
                offset: section.file_offset,
                length: section.byte_length,
                file_len,
            }
        })?;
        if length == 0 {
            return Ok(Vec::new());
        }
        let end = section
            .file_offset
            .checked_add(section.byte_length)
            .ok_or_else(|| ModelError::BitInfSectionOutOfBounds {
                path: self.path.clone(),
                section: section_id,
                offset: section.file_offset,
                length: section.byte_length,
                file_len,
            })?;
        if end > file_len {
            return Err(ModelError::BitInfSectionOutOfBounds {
                path: self.path.clone(),
                section: section_id,
                offset: section.file_offset,
                length: section.byte_length,
                file_len,
            });
        }
        let mut data = Vec::new();
        data.try_reserve_exact(length)
            .map_err(|_| ModelError::AllocationFailed {
                path: self.path.clone(),
                bytes: section.byte_length,
            })?;
        data.resize(length, 0);
        self.read_into(section.file_offset, &mut data)?;
        Ok(data)
    }

    /// Read a bounded byte range into a caller buffer without owning the whole file.
    pub fn read_at_into(&self, offset: u64, data: &mut [u8]) -> Result<(), ModelError> {
        let file_len = self.header.file_size;
        let length = u64::try_from(data.len()).map_err(|_| ModelError::BitInfRangeOutOfBounds {
            path: self.path.clone(),
            offset,
            length: u64::MAX,
            file_len,
        })?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| ModelError::BitInfRangeOutOfBounds {
                path: self.path.clone(),
                offset,
                length,
                file_len,
            })?;
        if end > file_len {
            return Err(ModelError::BitInfRangeOutOfBounds {
                path: self.path.clone(),
                offset,
                length,
                file_len,
            });
        }
        if !data.is_empty() {
            self.read_into(offset, data)?;
        }
        Ok(())
    }

    /// Read an arbitrary raw byte range with overflow and file-size checks.
    pub fn read_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, ModelError> {
        let file_len = self.header.file_size;
        let length_u64 = u64::try_from(length).map_err(|_| ModelError::BitInfRangeOutOfBounds {
            path: self.path.clone(),
            offset,
            length: u64::MAX,
            file_len,
        })?;
        let end =
            offset
                .checked_add(length_u64)
                .ok_or_else(|| ModelError::BitInfRangeOutOfBounds {
                    path: self.path.clone(),
                    offset,
                    length: length_u64,
                    file_len,
                })?;
        if end > file_len {
            return Err(ModelError::BitInfRangeOutOfBounds {
                path: self.path.clone(),
                offset,
                length: length_u64,
                file_len,
            });
        }
        let mut data = Vec::new();
        data.try_reserve_exact(length)
            .map_err(|_| ModelError::AllocationFailed {
                path: self.path.clone(),
                bytes: length_u64,
            })?;
        data.resize(length, 0);
        if length > 0 {
            self.read_into(offset, &mut data)?;
        }
        Ok(data)
    }

    /// Parse and cache the compressed Section 0 manifest.
    pub fn manifest(&self) -> Result<&BitInfManifest, ModelError> {
        let cached = self.manifest.get_or_init(|| self.read_manifest_uncached());
        match cached {
            Ok(manifest) => Ok(manifest),
            Err(error) => Err(error.clone()),
        }
    }

    fn read_manifest_uncached(&self) -> Result<BitInfManifest, ModelError> {
        let section = self
            .header
            .section(0)
            .ok_or_else(|| ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 0,
            })?;
        if section.byte_length == 0 {
            return Err(ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 0,
            });
        }
        if section.byte_length > MAX_BITINF_MANIFEST_BYTES {
            return Err(ModelError::InvalidBitInfManifest {
                path: self.path.clone(),
                message: format!(
                    "manifest is {} bytes, exceeding the {MAX_BITINF_MANIFEST_BYTES}-byte limit",
                    section.byte_length
                ),
            });
        }
        let raw = self.read_section(0)?;
        let starts_with_json = raw
            .iter()
            .find(|byte| !byte.is_ascii_whitespace())
            .is_some_and(|byte| *byte == b'{');
        let text = if starts_with_json {
            raw
        } else {
            decode_zstd_frame(&raw, MAX_BITINF_MANIFEST_BYTES).map_err(|message| {
                ModelError::InvalidBitInfManifest {
                    path: self.path.clone(),
                    message: format!("Section 0 manifest: {message}"),
                }
            })?
        };
        let value: Value =
            serde_json::from_slice(&text).map_err(|error| ModelError::InvalidBitInfManifest {
                path: self.path.clone(),
                message: format!("manifest JSON: {error}"),
            })?;
        BitInfManifest::from_value(value).map_err(|message| ModelError::InvalidBitInfManifest {
            path: self.path.clone(),
            message,
        })
    }

    /// Trunk tensor entries from the manifest (Section 1 payloads).
    pub fn tensor_infos(&self) -> Result<&[BitInfTensorInfo], ModelError> {
        Ok(&self.manifest()?.trunk_tensors)
    }

    /// Find a trunk tensor by exact name or common alias.
    pub fn tensor_info(&self, name: &str) -> Result<&BitInfTensorInfo, ModelError> {
        self.manifest()?
            .tensor(name)
            .ok_or_else(|| ModelError::BitInfTensorNotFound {
                path: self.path.clone(),
                name: name.to_string(),
            })
    }

    /// Read one tensor entry's raw payload from Section 1 or 2.
    pub fn read_tensor_raw(&self, info: &BitInfTensorInfo) -> Result<Vec<u8>, ModelError> {
        let section_id = usize::from(info.section);
        if section_id != 1 && section_id != 2 {
            return Err(ModelError::InvalidBitInfTensor {
                path: self.path.clone(),
                tensor: info.name.clone(),
                message: format!("tensor section must be 1 or 2, got {section_id}"),
            });
        }
        let section =
            self.header
                .section(section_id)
                .ok_or_else(|| ModelError::MissingBitInfSection {
                    path: self.path.clone(),
                    section: section_id,
                })?;
        let range_error = || ModelError::BitInfTensorOutOfSection {
            path: self.path.clone(),
            tensor: info.name.clone(),
            section: section_id,
            offset: info.offset,
            bytes: info.bytes,
            section_len: section.byte_length,
        };
        let end = info
            .offset
            .checked_add(info.bytes)
            .ok_or_else(range_error)?;
        if end > section.byte_length {
            return Err(range_error());
        }
        let length = usize::try_from(info.bytes).map_err(|_| range_error())?;
        if length == 0 {
            return Ok(Vec::new());
        }
        let absolute = section
            .file_offset
            .checked_add(info.offset)
            .ok_or_else(range_error)?;
        self.read_at(absolute, length)
    }

    /// Load the named trunk tensor, accepting GGUF/HF name aliases.
    pub fn load_tensor(&self, name: &str) -> Result<Tensor, ModelError> {
        let info = self.manifest()?.tensor(name).cloned().ok_or_else(|| {
            ModelError::BitInfTensorNotFound {
                path: self.path.clone(),
                name: name.to_string(),
            }
        })?;
        self.load_tensor_info(&info)
    }

    /// Load one manifest tensor entry into a typed [`Tensor`].
    pub fn load_tensor_info(&self, info: &BitInfTensorInfo) -> Result<Tensor, ModelError> {
        let format = info
            .format
            .as_deref()
            .ok_or_else(|| ModelError::BitInfUnsupportedFormat {
                path: self.path.clone(),
                tensor: info.name.clone(),
                format: "<missing>".to_string(),
            })?;
        let raw = self.read_tensor_raw(info)?;
        if let Some(dtype) = bitinf_plain_dtype(format) {
            if info.shape.is_empty() {
                return Err(ModelError::InvalidBitInfTensor {
                    path: self.path.clone(),
                    tensor: info.name.clone(),
                    message: "missing shape".to_string(),
                });
            }
            return Tensor::new(dtype, info.shape.as_slice(), raw).map_err(|source| {
                ModelError::InvalidBitInfTensor {
                    path: self.path.clone(),
                    tensor: info.name.clone(),
                    message: source.to_string(),
                }
            });
        }
        if bitinf_sk_format(format).is_none() {
            return Err(ModelError::BitInfUnsupportedFormat {
                path: self.path.clone(),
                tensor: info.name.clone(),
                format: format.to_string(),
            });
        }
        if info.shape.is_empty() {
            return Err(ModelError::InvalidBitInfTensor {
                path: self.path.clone(),
                tensor: info.name.clone(),
                message: "missing shape".to_string(),
            });
        }
        let e8p = if format == "S2_E8P" {
            Some(self.bitinf_e8p_table()?)
        } else {
            None
        };
        let values =
            decode_bitinf_sk(&raw, format, &info.shape, e8p.as_deref()).map_err(|message| {
                ModelError::InvalidBitInfTensor {
                    path: self.path.clone(),
                    tensor: info.name.clone(),
                    message,
                }
            })?;
        Tensor::from_f32(info.shape.as_slice(), values).map_err(|source| {
            ModelError::InvalidBitInfTensor {
                path: self.path.clone(),
                tensor: info.name.clone(),
                message: source.to_string(),
            }
        })
    }

    /// Load every trunk tensor with a supported float/S_K format in manifest order.
    ///
    /// Raw metadata tables (for example `U8`/`I16`/`BIN` entries and the
    /// `sq.e8p_tables` codebook) are skipped; they remain reachable through
    /// [`BitInfFile::read_tensor_raw`] and [`BitInfFile::tensor_info`].
    pub fn load_tensors(&self) -> Result<Vec<NamedTensor>, ModelError> {
        let infos = self.manifest()?.trunk_tensors.clone();
        let mut tensors = Vec::with_capacity(infos.len());
        for info in &infos {
            let Some(format) = info.format.as_deref() else {
                continue;
            };
            if bitinf_plain_dtype(format).is_none() && bitinf_sk_format(format).is_none() {
                continue;
            }
            let tensor = self.load_tensor_info(info)?;
            tensors.push(NamedTensor {
                name: info.name.clone(),
                tensor,
            });
        }
        Ok(tensors)
    }

    fn bitinf_e8p_table(&self) -> Result<Vec<u8>, ModelError> {
        let manifest = self.manifest()?;
        let info = manifest.tensor_exact("sq.e8p_tables").ok_or_else(|| {
            ModelError::InvalidBitInfTensor {
                path: self.path.clone(),
                tensor: "sq.e8p_tables".to_string(),
                message: "S2_E8P requires sq.e8p_tables in Section 1".to_string(),
            }
        })?;
        let raw = self.read_tensor_raw(info)?;
        if raw.len() < 2048 {
            return Err(ModelError::InvalidBitInfTensor {
                path: self.path.clone(),
                tensor: "sq.e8p_tables".to_string(),
                message: format!(
                    "sq.e8p_tables has {} bytes, expected at least 2048",
                    raw.len()
                ),
            });
        }
        Ok(raw[..2048].to_vec())
    }

    /// Parse Section 3 into the 32-byte expert directory entries.
    pub fn expert_entries(&self) -> Result<Vec<BitInfExpertEntry>, ModelError> {
        let manifest = self.manifest()?;
        let section = self
            .header
            .section(3)
            .ok_or_else(|| ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 3,
            })?;
        if section.byte_length == 0 {
            return Err(ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 3,
            });
        }
        let bytes = self.read_section(3)?;
        let has_order = section.flags & 1 != 0;
        let entry_bytes = if has_order { 34u64 } else { 32u64 };
        let manifest_count = if self.header.layout == BitInfLayout::Page16K {
            match (manifest.num_physical_layers, manifest.experts_per_layer) {
                (Some(layers), Some(experts)) if layers > 0 && experts > 0 => layers
                    .checked_mul(experts)
                    .and_then(|count| u64::try_from(count).ok()),
                _ => None,
            }
        } else {
            None
        };
        let count = if let Some(expected) = manifest_count {
            let needed = expected.checked_mul(entry_bytes).ok_or_else(|| {
                ModelError::InvalidBitInfExpert {
                    path: self.path.clone(),
                    message: "expert directory size overflowed".to_string(),
                }
            })?;
            if needed > section.byte_length
                || section.byte_length - needed >= u64::from(self.header.page_size)
            {
                return Err(ModelError::InvalidBitInfExpert {
                    path: self.path.clone(),
                    message: format!(
                        "Section 3 ({} B) does not match the manifest's {expected} expert entries",
                        section.byte_length
                    ),
                });
            }
            usize::try_from(expected).map_err(|_| ModelError::InvalidBitInfExpert {
                path: self.path.clone(),
                message: "expert directory count does not fit usize".to_string(),
            })?
        } else {
            if section.byte_length % entry_bytes != 0 {
                return Err(ModelError::InvalidBitInfExpert {
                    path: self.path.clone(),
                    message: format!(
                        "Section 3 length {} is not a multiple of {entry_bytes}",
                        section.byte_length
                    ),
                });
            }
            usize::try_from(section.byte_length / entry_bytes).map_err(|_| {
                ModelError::InvalidBitInfExpert {
                    path: self.path.clone(),
                    message: "expert directory count does not fit usize".to_string(),
                }
            })?
        };
        let directory_bytes =
            count
                .checked_mul(32)
                .ok_or_else(|| ModelError::InvalidBitInfExpert {
                    path: self.path.clone(),
                    message: "expert directory byte count overflowed".to_string(),
                })?;
        if bytes.len() < directory_bytes {
            return Err(ModelError::InvalidBitInfExpert {
                path: self.path.clone(),
                message: "Section 3 is shorter than its expert directory".to_string(),
            });
        }
        let mut entries = Vec::with_capacity(count);
        for index in 0..count {
            let base = index * 32;
            entries.push(parse_bitinf_expert_entry(&bytes[base..base + 32]));
        }
        if self.header.layout == BitInfLayout::Page16K && manifest_count.is_none() && !has_order {
            while entries
                .last()
                .is_some_and(|entry| *entry == BitInfExpertEntry::default())
            {
                entries.pop();
            }
        }
        Ok(entries)
    }

    /// Load one Qwen4-style container expert slab into typed tensors.
    pub fn load_expert(&self, directory_index: usize) -> Result<BitInfExpert, ModelError> {
        let manifest = self.manifest()?;
        let entries = self.expert_entries()?;
        let count = entries.len();
        let entry =
            *entries
                .get(directory_index)
                .ok_or_else(|| ModelError::BitInfExpertOutOfBounds {
                    path: self.path.clone(),
                    directory_index,
                    count,
                })?;
        let invalid = |message: String| ModelError::InvalidBitInfExpert {
            path: self.path.clone(),
            message,
        };
        let hidden_size = manifest
            .hidden_size
            .filter(|size| *size > 0)
            .ok_or_else(|| invalid("manifest lacks config.text_config.hidden_size".to_string()))?;
        let intermediate_size = manifest
            .intermediate_size
            .filter(|size| *size > 0)
            .ok_or_else(|| {
                invalid("manifest lacks config.text_config.moe_intermediate_size".to_string())
            })?;
        let gu_format = bitinf_sk_format_for_code(entry.gu_code_id)
            .ok_or_else(|| invalid(format!("unsupported gu_code_id {}", entry.gu_code_id)))?;
        let dn_format = bitinf_sk_format_for_code(entry.dn_code_id)
            .ok_or_else(|| invalid(format!("unsupported dn_code_id {}", entry.dn_code_id)))?;
        let gu_superblock = bitinf_sk_format(gu_format).unwrap() as u64;
        let dn_superblock = bitinf_sk_format(dn_format).unwrap() as u64;
        if let Some(per_layer) = manifest.experts_per_layer.filter(|per| *per > 0) {
            if usize::from(entry.expert_id) != directory_index % per_layer {
                return Err(invalid(format!(
                    "expert_id {} does not match directory index {} modulo {} experts per layer",
                    entry.expert_id, directory_index, per_layer
                )));
            }
        }

        let hidden = u64::try_from(hidden_size)
            .map_err(|_| invalid("hidden_size does not fit u64".to_string()))?;
        let intermediate = u64::try_from(intermediate_size)
            .map_err(|_| invalid("intermediate_size does not fit u64".to_string()))?;
        let two_intermediate = intermediate
            .checked_mul(2)
            .ok_or_else(|| invalid("2 * intermediate_size overflowed".to_string()))?;
        let gu_elements = two_intermediate
            .checked_mul(hidden)
            .ok_or_else(|| invalid("gate/up element count overflowed".to_string()))?;
        let dn_elements = hidden
            .checked_mul(intermediate)
            .ok_or_else(|| invalid("down element count overflowed".to_string()))?;
        if !gu_elements.is_multiple_of(256) || !dn_elements.is_multiple_of(256) {
            return Err(invalid(
                "expert matrix dimensions are not multiples of 256 elements".to_string(),
            ));
        }
        let scales_bytes = two_intermediate;
        let gu_bytes = (gu_elements / 256)
            .checked_mul(gu_superblock)
            .ok_or_else(|| invalid("gate/up byte count overflowed".to_string()))?;
        let dn_bytes = (dn_elements / 256)
            .checked_mul(dn_superblock)
            .ok_or_else(|| invalid("down byte count overflowed".to_string()))?;
        let dn_offset_expected = scales_bytes
            .checked_add(gu_bytes)
            .ok_or_else(|| invalid("dn_offset overflowed".to_string()))?;
        if u64::from(entry.dn_offset) != dn_offset_expected {
            return Err(invalid(format!(
                "dn_offset {} != expected {dn_offset_expected}",
                entry.dn_offset
            )));
        }
        let raw_bytes = dn_offset_expected
            .checked_add(dn_bytes)
            .ok_or_else(|| invalid("expert raw byte count overflowed".to_string()))?;
        let body_bytes = u64::from(entry.body_bytes);
        if raw_bytes > body_bytes || body_bytes - raw_bytes >= BITINF_PAGE_SIZE_16K {
            return Err(invalid(format!(
                "body_bytes {body_bytes} is not the {raw_bytes}-byte slab rounded to a page"
            )));
        }
        if !entry.body_offset.is_multiple_of(BITINF_PAGE_SIZE_16K)
            || !body_bytes.is_multiple_of(BITINF_PAGE_SIZE_16K)
        {
            return Err(invalid(
                "expert slab offset and body_bytes must be 16 KiB aligned".to_string(),
            ));
        }
        let section4 = self
            .header
            .section(4)
            .ok_or_else(|| ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 4,
            })?;
        if section4.byte_length == 0 {
            return Err(ModelError::MissingBitInfSection {
                path: self.path.clone(),
                section: 4,
            });
        }
        let body_end = entry
            .body_offset
            .checked_add(body_bytes)
            .ok_or_else(|| invalid("expert slab range overflowed".to_string()))?;
        if body_end > section4.byte_length {
            return Err(invalid(format!(
                "expert slab [{}, +{body_bytes}) exceeds Section 4 length {}",
                entry.body_offset, section4.byte_length
            )));
        }
        let absolute = section4
            .file_offset
            .checked_add(entry.body_offset)
            .ok_or_else(|| invalid("expert slab offset overflowed".to_string()))?;
        let raw_length = usize::try_from(raw_bytes)
            .map_err(|_| invalid("expert slab size does not fit usize".to_string()))?;
        let raw = self.read_at(absolute, raw_length)?;
        let scales_len = usize::try_from(scales_bytes)
            .map_err(|_| invalid("scale byte count does not fit usize".to_string()))?;
        let gu_len = usize::try_from(gu_bytes)
            .map_err(|_| invalid("gate/up byte count does not fit usize".to_string()))?;
        let dn_len = usize::try_from(dn_bytes)
            .map_err(|_| invalid("down byte count does not fit usize".to_string()))?;
        let gu_end = scales_len
            .checked_add(gu_len)
            .ok_or_else(|| invalid("gate/up slice overflowed".to_string()))?;
        let raw_end = gu_end
            .checked_add(dn_len)
            .ok_or_else(|| invalid("down slice overflowed".to_string()))?;
        if scales_len > raw.len() || gu_end > raw.len() || raw_end > raw.len() {
            return Err(invalid("expert slab is shorter than expected".to_string()));
        }
        if raw_end != raw.len() {
            return Err(invalid("expert slab byte count mismatch".to_string()));
        }
        let two_intermediate_usize = usize::try_from(two_intermediate)
            .map_err(|_| invalid("2 * intermediate_size does not fit usize".to_string()))?;

        let scales = Tensor::new(DType::F16, [intermediate_size], raw[..scales_len].to_vec())
            .map_err(|error| invalid(format!("row scales: {error}")))?;
        let e8p = if entry.gu_code_id == 7 || entry.dn_code_id == 7 {
            Some(self.bitinf_e8p_table()?)
        } else {
            None
        };
        let gu_values = decode_bitinf_sk(
            &raw[scales_len..gu_end],
            gu_format,
            &[two_intermediate_usize, hidden_size],
            e8p.as_deref(),
        )
        .map_err(|message| invalid(format!("gate/up weights: {message}")))?;
        let gate_up = Tensor::from_f32([two_intermediate_usize, hidden_size], gu_values)
            .map_err(|error| invalid(format!("gate/up tensor: {error}")))?;
        let dn_values = decode_bitinf_sk(
            &raw[gu_end..raw_end],
            dn_format,
            &[hidden_size, intermediate_size],
            e8p.as_deref(),
        )
        .map_err(|message| invalid(format!("down weights: {message}")))?;
        let down = Tensor::from_f32([hidden_size, intermediate_size], dn_values)
            .map_err(|error| invalid(format!("down tensor: {error}")))?;
        let layer = manifest
            .experts_per_layer
            .filter(|per| *per > 0)
            .map(|per| directory_index / per);
        Ok(BitInfExpert {
            directory_index,
            layer,
            entry,
            scales,
            gate_up,
            down,
        })
    }

    fn read_into(&self, offset: u64, data: &mut [u8]) -> Result<(), ModelError> {
        if data.is_empty() {
            return Ok(());
        }
        read_file_range_exact(&self.file, offset, data).map_err(|error| ModelError::Io {
            path: self.path.clone(),
            message: error.to_string(),
        })
    }
}

fn parse_bitinf_expert_entry(bytes: &[u8]) -> BitInfExpertEntry {
    BitInfExpertEntry {
        expert_id: read_u16_le(bytes, 0),
        gu_code_id: bytes[2],
        dn_code_id: bytes[3],
        cluster_id: read_u16_le(bytes, 4),
        flags: read_u16_le(bytes, 6),
        body_offset: read_u64_le(bytes, 8),
        body_bytes: read_u32_le(bytes, 16),
        dn_offset: read_u32_le(bytes, 20),
        aux_offsets: [read_u32_le(bytes, 24), read_u32_le(bytes, 28)],
    }
}

fn bitinf_plain_dtype(format: &str) -> Option<DType> {
    match format {
        "F32" => Some(DType::F32),
        "F16" => Some(DType::F16),
        "BF16" => Some(DType::BF16),
        _ => None,
    }
}

fn bitinf_sk_format(format: &str) -> Option<usize> {
    match format {
        "S1.5" | "S1_5" => Some(58),
        "S2_K" => Some(70),
        "S3_K" => Some(102),
        "S4_K" => Some(134),
        "S5_K" => Some(166),
        "S6_K" => Some(198),
        "S2_E8P" => Some(70),
        "S8_K" => Some(262),
        _ => None,
    }
}

fn bitinf_sk_format_for_code(code: u8) -> Option<&'static str> {
    Some(match code {
        1 => "S1.5",
        2 => "S2_K",
        3 => "S3_K",
        4 => "S4_K",
        5 => "S5_K",
        6 => "S6_K",
        7 => "S2_E8P",
        8 => "S8_K",
        _ => return None,
    })
}

fn decode_bitinf_sk(
    raw: &[u8],
    format: &str,
    shape: &[usize],
    e8p: Option<&[u8]>,
) -> Result<Vec<f32>, String> {
    let superblock_bytes =
        bitinf_sk_format(format).ok_or_else(|| format!("unsupported S_K format {format:?}"))?;
    let elements = checked_numel(shape).map_err(|error| error.to_string())?;
    if !elements.is_multiple_of(256) {
        return Err(format!("element count {elements} is not a multiple of 256"));
    }
    let expected = (elements / 256)
        .checked_mul(superblock_bytes)
        .ok_or_else(|| "S_K byte count overflowed".to_string())?;
    if raw.len() != expected {
        return Err(format!(
            "byte count {} != expected {expected} for {elements} elements",
            raw.len()
        ));
    }
    if format == "S2_E8P" {
        let table = e8p.ok_or_else(|| "S2_E8P requires sq.e8p_tables".to_string())?;
        if table.len() < 2048 {
            return Err(format!(
                "E8P codebook has {} bytes, expected 2048",
                table.len()
            ));
        }
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(elements)
        .map_err(|_| format!("failed to allocate {elements} decoded elements"))?;
    output.resize(elements, 0.0f32);
    for block in 0..elements / 256 {
        let superblock = &raw[block * superblock_bytes..(block + 1) * superblock_bytes];
        let d = f16_to_f32(read_u16_le(superblock, 0));
        let u = &superblock[2..6];
        let payload = &superblock[6..];
        let mut eff = [0.0f32; 4];
        for group in 0..4 {
            eff[group] = d * (u[group] as f32 / 255.0f32);
        }
        let target = &mut output[block * 256..(block + 1) * 256];
        match format {
            "S8_K" => {
                for group in 0..4 {
                    for index in 0..64 {
                        let q = payload[group * 64 + index] as i8 as f32;
                        target[group * 64 + index] = q * eff[group];
                    }
                }
            }
            "S1.5" | "S1_5" => {
                let mut q = [0i8; 256];
                for (byte_index, &raw_byte) in payload[..51].iter().enumerate() {
                    let mut value = u32::from(raw_byte);
                    for trit in 0..5 {
                        q[byte_index * 5 + trit] = (value % 3) as i8 - 1;
                        value /= 3;
                    }
                }
                q[255] = (u32::from(payload[51]) % 3) as i8 - 1;
                for group in 0..4 {
                    for index in 0..64 {
                        let q = q[group * 64 + index] as f32;
                        target[group * 64 + index] = q * eff[group];
                    }
                }
            }
            "S2_E8P" => {
                let table = e8p.ok_or_else(|| "S2_E8P requires sq.e8p_tables".to_string())?;
                for (pair, pair_bytes) in payload.as_chunks::<2>().0.iter().enumerate() {
                    let codebook_index = usize::from(pair_bytes[0]);
                    let signs = pair_bytes[1];
                    for bit in 0..8 {
                        let index = pair * 8 + bit;
                        let magnitude = table[codebook_index * 8 + bit] as f32;
                        let signed = if signs & (1u8 << bit) != 0 {
                            -magnitude
                        } else {
                            magnitude
                        };
                        target[index] = signed * eff[index / 64];
                    }
                }
            }
            "S2_K" => {
                for (byte_index, &byte) in payload[..64].iter().enumerate() {
                    for shift in 0..4 {
                        let index = byte_index * 4 + shift;
                        let q = ((byte >> (2 * shift)) & 3) as f32;
                        target[index] = (q - 1.5f32) * eff[index / 64];
                    }
                }
            }
            "S3_K" => {
                let mut low = [0u8; 256];
                for (byte_index, &byte) in payload[..64].iter().enumerate() {
                    for shift in 0..4 {
                        low[byte_index * 4 + shift] = (byte >> (2 * shift)) & 3;
                    }
                }
                let high = &payload[64..96];
                for (byte_index, &byte) in high.iter().enumerate() {
                    for bit in 0..8 {
                        let index = byte_index * 8 + bit;
                        let q = low[index] | (((byte >> bit) & 1) << 2);
                        target[index] = (q as f32 - 3.5f32) * eff[index / 64];
                    }
                }
            }
            "S4_K" => {
                for (byte_index, &byte) in payload[..128].iter().enumerate() {
                    for half in 0..2 {
                        let index = byte_index * 2 + half;
                        let q = if half == 0 { byte & 0x0f } else { byte >> 4 };
                        target[index] = (q as f32 - 7.5f32) * eff[index / 64];
                    }
                }
            }
            "S5_K" => {
                let mut low = [0u8; 256];
                for (byte_index, &byte) in payload[..128].iter().enumerate() {
                    low[byte_index * 2] = byte & 0x0f;
                    low[byte_index * 2 + 1] = byte >> 4;
                }
                let high = &payload[128..160];
                for (byte_index, &byte) in high.iter().enumerate() {
                    for bit in 0..8 {
                        let index = byte_index * 8 + bit;
                        let q = low[index] | (((byte >> bit) & 1) << 4);
                        target[index] = (q as f32 - 15.5f32) * eff[index / 64];
                    }
                }
            }
            "S6_K" => {
                let mut low = [0u8; 256];
                for (byte_index, &byte) in payload[..128].iter().enumerate() {
                    low[byte_index * 2] = byte & 0x0f;
                    low[byte_index * 2 + 1] = byte >> 4;
                }
                let high = &payload[128..192];
                for (byte_index, &byte) in high.iter().enumerate() {
                    for shift in 0..4 {
                        let index = byte_index * 4 + shift;
                        let q = low[index] | (((byte >> (2 * shift)) & 3) << 4);
                        target[index] = (q as f32 - 31.5f32) * eff[index / 64];
                    }
                }
            }
            _ => return Err(format!("unsupported S_K format {format:?}")),
        }
    }
    Ok(output)
}

#[cfg(unix)]
fn read_file_range_exact(file: &File, offset: u64, data: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < data.len() {
        let position = offset
            .checked_add(done as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        let read = file.read_at(&mut data[done..], position)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read from mapped file range",
            ));
        }
        done += read;
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_file_range_exact(file: &File, offset: u64, data: &mut [u8]) -> io::Result<()> {
    let mut file = file.try_clone()?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(data)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

struct BitInfProbe {
    sections: [BitInfSection; BITINF_NUM_SECTIONS],
    aligned: bool,
    ids: bool,
    ranges: bool,
    any_section: bool,
    why: String,
}

impl BitInfProbe {
    fn strict(&self) -> bool {
        self.aligned && self.ids && self.ranges && self.any_section
    }
}

fn probe_bitinf_table(frame: &[u8], table_offset: usize, page: u64, file_size: u64) -> BitInfProbe {
    let mut probe = BitInfProbe {
        sections: [BitInfSection::default(); BITINF_NUM_SECTIONS],
        aligned: true,
        ids: true,
        ranges: true,
        any_section: false,
        why: String::new(),
    };
    for (index, slot) in probe.sections.iter_mut().enumerate() {
        let base = table_offset + index * 64;
        let section = BitInfSection {
            file_offset: read_u64_le(frame, base),
            byte_length: read_u64_le(frame, base + 8),
            sha256: frame[base + 16..base + 48].try_into().unwrap(),
            section_id: read_u32_le(frame, base + 48),
            flags: read_u32_le(frame, base + 52),
            reserved: read_u64_le(frame, base + 56),
        };
        *slot = section;
        if section.section_id != index as u32 {
            probe.ids = false;
            if probe.why.is_empty() {
                probe.why = format!("entry {index} has section_id {}", section.section_id);
            }
        }
        if section.byte_length == 0 {
            continue;
        }
        probe.any_section = true;
        if !section.file_offset.is_multiple_of(page) {
            probe.aligned = false;
            if probe.why.is_empty() {
                probe.why = format!(
                    "section {index} is not {}-KiB aligned (offset {})",
                    page / 1024,
                    section.file_offset
                );
            }
        }
        match section.file_offset.checked_add(section.byte_length) {
            Some(end)
                if section.file_offset >= BITINF_PAGE_SIZE
                    && (file_size == 0 || end <= file_size) => {}
            Some(_) => {
                probe.ranges = false;
                if probe.why.is_empty() {
                    probe.why = format!(
                        "section {index} has an impossible or out-of-file range (offset {}, length {})",
                        section.file_offset, section.byte_length
                    );
                }
            }
            None => {
                probe.ranges = false;
                if probe.why.is_empty() {
                    probe.why = format!(
                        "section {index} range overflows u64 (offset {}, length {})",
                        section.file_offset, section.byte_length
                    );
                }
            }
        }
    }
    if probe.ranges {
        let mut ranges: Vec<(u64, u64, u32)> = probe
            .sections
            .iter()
            .filter(|section| section.byte_length != 0)
            .map(|section| {
                (
                    section.file_offset,
                    section.file_offset + section.byte_length,
                    section.section_id,
                )
            })
            .collect();
        ranges.sort_unstable_by_key(|range| range.0);
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                probe.ranges = false;
                if probe.why.is_empty() {
                    probe.why = format!("Sections {} and {} overlap", pair[0].2, pair[1].2);
                }
                break;
            }
        }
    }
    probe
}

fn parse_bitinf_header(frame: &[u8], file_size: u64) -> Result<BitInfHeader, String> {
    if frame.len() < BITINF_HEADER_FRAME_BYTES {
        return Err(format!("short {EXT} header frame"));
    }
    if frame[..8] != BITINF_MAGIC {
        return Err(format!("invalid {EXT} magic (expected {MAGIC_DISPLAY})"));
    }
    let flags = read_u32_le(frame, 8);
    let profile_raw = read_u16_le(frame, 12);
    let profile = match profile_raw {
        0 => BitInfProfile::Tiered,
        1 => BitInfProfile::Unified,
        2 => BitInfProfile::EngramShard,
        3 => BitInfProfile::VisionShard,
        other => BitInfProfile::Unknown(other),
    };
    let num_sections = read_u16_le(frame, 14);
    if usize::from(num_sections) != BITINF_NUM_SECTIONS {
        return Err(format!("unexpected {EXT} num_sections: {num_sections}"));
    }
    let page4k = probe_bitinf_table(frame, 0x10, BITINF_PAGE_SIZE, file_size);
    let page16k = probe_bitinf_table(frame, 0x20, BITINF_PAGE_SIZE_16K, file_size);
    if page4k.strict() && page16k.strict() {
        return Err(
            "ambiguous {EXT} header: section table reads as both 4 KiB and 16 KiB layout"
                .to_string(),
        );
    }
    let (layout, page_size, section_table_offset, probe) = if page16k.strict() {
        (BitInfLayout::Page16K, 16384u32, 0x20u32, page16k)
    } else if page4k.aligned && page4k.ids && page4k.any_section {
        (BitInfLayout::Page4K, 4096u32, 0x10u32, page4k)
    } else {
        return Err(format!(
            "invalid {EXT} header: neither the 4 KiB layout ({}) nor the 16 KiB layout ({}) matched",
            if page4k.why.is_empty() {
                "no section has any bytes"
            } else {
                &page4k.why
            },
            if page16k.why.is_empty() {
                "no section has any bytes"
            } else {
                &page16k.why
            }
        ));
    };
    let tile_layout_id = if layout == BitInfLayout::Page16K {
        read_u16_le(frame, 0x10)
    } else {
        0
    };
    let sha_offset = section_table_offset as usize + BITINF_NUM_SECTIONS * 64;
    let engram_shard_sha256: [u8; 32] = frame[sha_offset..sha_offset + 32]
        .try_into()
        .map_err(|_| format!("short {EXT} engram sha"))?;
    Ok(BitInfHeader {
        flags,
        format_minor: (flags & 0xff) as u8,
        profile,
        num_sections,
        layout,
        page_size,
        section_table_offset,
        tile_layout_id,
        sections: probe.sections,
        engram_shard_sha256,
        file_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "bitinf-model-{label}-{}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.path.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn q8_payload() -> Vec<u8> {
        let mut q = [0i8; 32];
        for (index, slot) in q.iter_mut().enumerate() {
            *slot = index as i8 - 16;
        }
        let mut block = Vec::with_capacity(34);
        block.extend_from_slice(&0x3400u16.to_le_bytes());
        block.extend(q.iter().map(|&value| value as u8));
        [block.clone(), block].concat()
    }

    #[derive(Default)]
    struct GgufBuilder {
        metadata: Vec<u8>,
        metadata_count: u64,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self::default()
        }

        fn key(&mut self, key: &str) {
            push_string(&mut self.metadata, key);
            self.metadata_count += 1;
        }

        fn metadata_str(mut self, key: &str, value: &str) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&8u32.to_le_bytes());
            push_string(&mut self.metadata, value);
            self
        }

        fn metadata_u32(mut self, key: &str, value: u32) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&4u32.to_le_bytes());
            self.metadata.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn metadata_f32(mut self, key: &str, value: f32) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&6u32.to_le_bytes());
            self.metadata.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn metadata_bool(mut self, key: &str, value: bool) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&7u32.to_le_bytes());
            self.metadata.push(u8::from(value));
            self
        }

        fn metadata_u32_array(mut self, key: &str, values: &[u32]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&4u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for &value in values {
                self.metadata.extend_from_slice(&value.to_le_bytes());
            }
            self
        }

        fn metadata_string_array(mut self, key: &str, values: &[&str]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&8u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for &value in values {
                push_string(&mut self.metadata, value);
            }
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> Self {
            self.tensors
                .push((name.to_string(), dims.to_vec(), ggml_type, data));
            self
        }

        fn build(self) -> Vec<u8> {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&self.metadata_count.to_le_bytes());
            header.extend_from_slice(&self.metadata);

            let mut payload = Vec::new();
            let mut offsets = Vec::with_capacity(self.tensors.len());
            for (_, _, _, data) in &self.tensors {
                offsets.push(payload.len() as u64);
                payload.extend_from_slice(data);
            }
            for ((name, dims, ggml_type, _), offset) in self.tensors.iter().zip(offsets) {
                push_string(&mut header, name);
                header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &dim in dims {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                header.extend_from_slice(&ggml_type.to_le_bytes());
                header.extend_from_slice(&offset.to_le_bytes());
            }
            let data_offset = header.len().div_ceil(32) * 32;
            header.resize(data_offset, 0);
            header.extend_from_slice(&payload);
            header
        }
    }

    fn demo_model_builder() -> GgufBuilder {
        GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_str("general.name", "Demo Model")
            .metadata_u32("general.file_type", 2)
            .metadata_u32("demo.embedding_length", 64)
            .metadata_u32("demo.block_count", 4)
            .metadata_u32("demo.nextn_predict_layers", 1)
            .metadata_u32("demo.context_length", 512)
            .metadata_u32("demo.attention.head_count", 8)
            .metadata_u32_array("demo.attention.head_count_kv", &[0, 0, 2, 2])
            .metadata_u32("demo.attention.key_length", 8)
            .metadata_u32("demo.attention.value_length", 8)
            .metadata_u32("demo.rope.dimension_count", 8)
            .metadata_f32("demo.rope.freq_base", 10000.0)
            .metadata_u32("demo.feed_forward_length", 128)
            .metadata_u32("demo.expert_count", 4)
            .metadata_u32("demo.expert_used_count", 2)
            .metadata_u32("demo.expert_feed_forward_length", 32)
            .metadata_u32("demo.expert_shared_feed_forward_length", 32)
            .metadata_u32("demo.full_attention_interval", 4)
            .metadata_f32("demo.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_string_array("tokenizer.ggml.tokens", &["<unk>", "a", "b"])
            .tensor(
                "token_embd.weight",
                &[4, 2],
                0,
                f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            )
            .tensor("blk.0.q.weight", &[32, 2], 8, q8_payload())
    }

    #[test]
    fn loads_gguf_metadata_and_indexes_tensors_by_name() {
        let dir = TempDir::new("main");
        let path = dir.write("demo.gguf", &demo_model_builder().build());
        let model = Model::open(ModelConfig::new(&path)).unwrap();

        assert_eq!(model.role(), ModelRole::Model);
        assert_eq!(model.name(), Some("Demo Model"));
        assert_eq!(model.config().path, path);
        assert_eq!(model.shards().len(), 1);
        assert_eq!(model.shards()[0].index, 1);
        assert!(model.shards()[0].selected);
        assert_eq!(model.shards()[0].tensor_count, 2);
        assert_eq!(model.tensor_count(), 2);
        assert_eq!(model.total_payload_bytes(), 100);
        assert_eq!(model.total_loaded_bytes(), 100);
        assert!(model.projector().is_none());

        let arch = model.architecture();
        assert_eq!(arch.architecture, "demo");
        assert_eq!(arch.embedding_length, Some(64));
        assert_eq!(arch.block_count, Some(4));
        assert_eq!(arch.nextn_predict_layers, Some(1));
        assert_eq!(arch.trunk_layers(), Some(3));
        assert_eq!(arch.context_length, Some(512));
        assert_eq!(arch.head_count, Some(8));
        assert_eq!(arch.head_count_kv, Some(2));
        assert_eq!(arch.key_length, Some(8));
        assert_eq!(arch.value_length, Some(8));
        assert_eq!(arch.rope_dimension_count, Some(8));
        assert_eq!(arch.rope_freq_base, Some(10000.0));
        assert_eq!(arch.feed_forward_length, Some(128));
        assert_eq!(arch.expert_count, Some(4));
        assert_eq!(arch.expert_used_count, Some(2));
        assert_eq!(arch.expert_feed_forward_length, Some(32));
        assert_eq!(arch.expert_shared_feed_forward_length, Some(32));
        assert_eq!(arch.full_attention_interval, Some(4));
        assert_eq!(arch.vocab_size, Some(3));
        assert_eq!(arch.rms_eps, Some(1e-5f32 as f64));
        assert_eq!(arch.projector_type, None);
        assert_eq!(arch.has_vision_encoder, None);
        assert_eq!(arch.file_type, Some(2));

        assert_eq!(
            model.tensor_names().collect::<Vec<_>>(),
            vec!["blk.0.q.weight", "token_embd.weight"]
        );
        let embedding = model.tensor("token_embd.weight").unwrap();
        assert_eq!(embedding.dtype(), DType::F32);
        assert_eq!(embedding.shape(), &[2, 4]);
        assert_eq!(
            embedding.dequantize_to_f32().unwrap().as_slice(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        let entry = model.tensor_entry("token_embd.weight").unwrap();
        assert_eq!(entry.name, "token_embd.weight");
        assert_eq!(entry.shard, 1);
        assert!(entry.file_offset >= model.header().data_offset);
        assert_eq!(entry.byte_len(), 32);

        let quantized = model.require_tensor("blk.0.q.weight").unwrap();
        assert_eq!(quantized.dtype(), DType::Q8_0);
        assert_eq!(quantized.shape(), &[2, 32]);
        assert_eq!(quantized.data().len(), 68);
        assert_eq!(
            model.require_tensor("missing").unwrap_err(),
            ModelError::MissingTensor {
                name: "missing".to_string(),
            }
        );

        assert_eq!(
            Model::open(ModelConfig::new(&path).with_max_memory_bytes(99)).unwrap_err(),
            ModelError::MemoryBudgetExceeded {
                required: 100,
                limit: 99,
            }
        );
        let exact = Model::open(ModelConfig::new(&path).with_max_memory_bytes(100)).unwrap();
        assert_eq!(exact.total_payload_bytes(), 100);
    }

    #[test]
    fn max_model_bytes_env_parsing_defaults_and_overrides() {
        assert_eq!(
            parse_max_model_bytes(None).unwrap(),
            DEFAULT_MAX_MEMORY_BYTES
        );
        assert_eq!(parse_max_model_bytes(Some("0")).unwrap(), 0);
        assert_eq!(parse_max_model_bytes(Some("1073741824")).unwrap(), 1 << 30);
        assert_eq!(
            parse_max_model_bytes(Some(" 107374182400\n")).unwrap(),
            100 * (1u64 << 30)
        );
    }

    #[test]
    fn max_model_bytes_env_rejects_bad_and_overflow_values() {
        for value in [
            "",
            "   ",
            "not-a-number",
            "-1",
            "1.5",
            "10GiB",
            "18446744073709551616",
        ] {
            let error = parse_max_model_bytes(Some(value)).unwrap_err();
            match error {
                ModelError::InvalidMemoryBudget { value: got, reason } => {
                    assert_eq!(got, value);
                    assert!(!reason.is_empty());
                }
                other => panic!("unexpected error for {value:?}: {other:?}"),
            }
        }
        let overflow = parse_max_model_bytes(Some("18446744073709551616")).unwrap_err();
        let overflow_message = overflow.to_string();
        assert!(overflow_message.contains("too large"));
        assert!(overflow_message.contains(MAX_MODEL_BYTES_ENV));
    }

    #[test]
    fn model_config_from_env_value_preserves_other_defaults() {
        let path = PathBuf::from("model.gguf");
        let default = ModelConfig::from_env_value(&path, None).unwrap();
        assert_eq!(default.path, path);
        assert_eq!(default.shard_selection, ShardSelection::All);
        assert_eq!(default.mmproj, MmprojSelection::None);
        assert_eq!(default.max_memory_bytes, DEFAULT_MAX_MEMORY_BYTES);

        let configured = ModelConfig::from_env_value(&path, Some("107374182400")).unwrap();
        assert_eq!(configured.path, path);
        assert_eq!(configured.shard_selection, ShardSelection::All);
        assert_eq!(configured.mmproj, MmprojSelection::None);
        assert_eq!(configured.max_memory_bytes, 100 * (1u64 << 30));
    }

    #[test]
    fn model_config_from_env_value_controls_model_open_budget() {
        let dir = TempDir::new("env-budget");
        let path = dir.write("demo.gguf", &demo_model_builder().build());

        let small = ModelConfig::from_env_value(&path, Some("99")).unwrap();
        let error = Model::open(small).unwrap_err();
        assert_eq!(
            error,
            ModelError::MemoryBudgetExceeded {
                required: 100,
                limit: 99,
            }
        );
        let message = error.to_string();
        assert!(message.contains("100 bytes"));
        assert!(message.contains("99-byte memory budget"));
        assert!(message.contains(MAX_MODEL_BYTES_ENV));

        let large = ModelConfig::from_env_value(&path, Some("107374182400")).unwrap();
        let model = Model::open(large).unwrap();
        assert_eq!(model.total_payload_bytes(), 100);
        assert_eq!(model.config().max_memory_bytes, 100 * (1u64 << 30));
    }

    #[test]
    fn resolves_split_shards_and_selects_all_or_one() {
        let dir = TempDir::new("shards");
        let shard1 = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 8)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 2)
            .tensor("a", &[2], 0, f32_bytes(&[1.0, 2.0]));
        let shard2 = GgufBuilder::new().tensor("b", &[4], 0, f32_bytes(&[3.0, 4.0, 5.0, 6.0]));
        let first = dir.write("demo-00001-of-00002.gguf", &shard1.build());
        let second = dir.write("demo-00002-of-00002.gguf", &shard2.build());

        assert_eq!(
            resolve_gguf_shards(&second).unwrap(),
            vec![first.clone(), second.clone()]
        );
        let single_name = dir.path().join("plain.gguf");
        assert_eq!(
            resolve_gguf_shards(&single_name).unwrap(),
            vec![single_name]
        );

        let all = Model::open(ModelConfig::new(&second)).unwrap();
        assert_eq!(all.shards().len(), 2);
        assert!(all.shards().iter().all(|shard| shard.selected));
        assert_eq!(all.tensor_count(), 2);
        assert_eq!(all.total_payload_bytes(), 24);
        assert!(all.tensor("a").is_some());
        assert!(all.tensor("b").is_some());

        let only = Model::open(ModelConfig::new(&first).with_shard(2)).unwrap();
        assert_eq!(only.architecture().embedding_length, Some(8));
        assert_eq!(only.tensor_count(), 1);
        assert!(only.tensor("a").is_none());
        assert!(only.tensor("b").is_some());
        assert_eq!(only.total_payload_bytes(), 16);
        assert!(!only.shards()[0].selected);
        assert!(only.shards()[1].selected);
        assert_eq!(only.tensor_entry("b").unwrap().shard, 2);
        assert_eq!(
            Model::open(ModelConfig::new(&first).with_shard(3)).unwrap_err(),
            ModelError::InvalidShardSelection {
                requested: 3,
                available: 2,
            }
        );

        let duplicates = TempDir::new("duplicates");
        let duplicate1 = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 1)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 1)
            .tensor("dup", &[1], 0, f32_bytes(&[1.0]));
        let duplicate2 = GgufBuilder::new().tensor("dup", &[1], 0, f32_bytes(&[2.0]));
        duplicates.write("dup-00001-of-00002.gguf", &duplicate1.build());
        let duplicate_second = duplicates.write("dup-00002-of-00002.gguf", &duplicate2.build());
        assert_eq!(
            Model::open(ModelConfig::new(&duplicate_second)).unwrap_err(),
            ModelError::DuplicateTensor {
                name: "dup".to_string(),
                first_shard: 1,
                second_shard: 2,
            }
        );
        std::fs::remove_file(&duplicate_second).unwrap();
        assert_eq!(
            Model::open(ModelConfig::new(
                duplicates.path().join("dup-00001-of-00002.gguf")
            ))
            .unwrap_err(),
            ModelError::MissingShard {
                path: duplicate_second,
                shard: 2,
                total: 2,
            }
        );
    }

    fn projector_builder() -> GgufBuilder {
        GgufBuilder::new()
            .metadata_str("general.architecture", "clip")
            .metadata_str("clip.projector_type", "mlp")
            .metadata_bool("clip.has_vision_encoder", true)
            .tensor(
                "v.blk.0.weight",
                &[2, 2],
                0,
                f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
            )
    }

    #[test]
    fn selects_mmproj_auto_or_explicit_and_bounds_combined_memory() {
        let dir = TempDir::new("mmproj");
        let main_path = dir.write("demo.gguf", &demo_model_builder().build());
        let projector_path = dir.write("mmproj-demo.gguf", &projector_builder().build());

        let model = Model::open(ModelConfig::new(&main_path).with_auto_mmproj()).unwrap();
        let projector = model.projector().unwrap();
        assert_eq!(projector.role(), ModelRole::Projector);
        assert_eq!(projector.architecture().architecture, "clip");
        assert_eq!(
            projector.architecture().projector_type.as_deref(),
            Some("mlp")
        );
        assert_eq!(projector.architecture().has_vision_encoder, Some(true));
        assert_eq!(projector.architecture().embedding_length, None);
        assert_eq!(projector.tensor_count(), 1);
        assert_eq!(projector.total_payload_bytes(), 16);
        assert_eq!(model.total_payload_bytes(), 100);
        assert_eq!(model.total_loaded_bytes(), 116);
        assert_eq!(projector.config().path, projector_path);

        let explicit =
            Model::open(ModelConfig::new(&main_path).with_mmproj_path(&projector_path)).unwrap();
        assert_eq!(explicit.total_loaded_bytes(), 116);
        assert_eq!(explicit.projector().unwrap().total_payload_bytes(), 16);

        assert_eq!(
            Model::open(
                ModelConfig::new(&main_path)
                    .with_auto_mmproj()
                    .with_max_memory_bytes(115)
            )
            .unwrap_err(),
            ModelError::MemoryBudgetExceeded {
                required: 116,
                limit: 115,
            }
        );

        let other = dir.write("mmproj-other.gguf", &projector_builder().build());
        let error = Model::open(ModelConfig::new(&main_path).with_auto_mmproj()).unwrap_err();
        match error {
            ModelError::AmbiguousMmproj {
                directory,
                candidates,
            } => {
                assert_eq!(directory, dir.path().to_path_buf());
                assert_eq!(candidates, vec![projector_path.clone(), other]);
            }
            other => panic!("unexpected error: {other}"),
        }
        let selected =
            Model::open(ModelConfig::new(&main_path).with_mmproj_path(&projector_path)).unwrap();
        assert!(selected.projector().is_some());
    }

    #[test]
    fn missing_corrupt_and_invalid_inputs_return_typed_errors() {
        let dir = TempDir::new("errors");
        let missing = dir.path().join("none.gguf");
        assert!(matches!(
            Model::open(ModelConfig::new(&missing)),
            Err(ModelError::Gguf {
                path,
                source: GgufError::Io(_)
            }) if path == missing
        ));

        let corrupt = dir.write("corrupt.gguf", b"not a gguf");
        assert!(matches!(
            Model::open(ModelConfig::new(&corrupt)),
            Err(ModelError::Gguf {
                path,
                source: GgufError::NotGguf { .. }
            }) if path == corrupt
        ));

        let image = demo_model_builder().build();
        let truncated = dir.write("truncated.gguf", &image[..image.len() - 1]);
        assert!(matches!(
            Model::open(ModelConfig::new(&truncated)),
            Err(ModelError::TensorLoad {
                path,
                source: TensorError::GgufPayloadOutOfBounds { .. }
            }) if path == truncated
        ));

        let no_arch = dir.write("no_arch.gguf", &GgufBuilder::new().build());
        assert_eq!(
            Model::open(ModelConfig::new(&no_arch)).unwrap_err(),
            ModelError::MissingMetadata {
                key: "general.architecture".to_string(),
            }
        );

        let missing_dims = dir.write(
            "missing_dims.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .build(),
        );
        assert_eq!(
            Model::open(ModelConfig::new(&missing_dims)).unwrap_err(),
            ModelError::MissingMetadata {
                key: "demo.embedding_length".to_string(),
            }
        );

        let invalid_dims = dir.write(
            "invalid_dims.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_str("demo.embedding_length", "64")
                .build(),
        );
        assert_eq!(
            Model::open(ModelConfig::new(&invalid_dims)).unwrap_err(),
            ModelError::InvalidMetadata {
                key: "demo.embedding_length".to_string(),
                message: "expected a non-negative integer".to_string(),
            }
        );

        let bad_heads = dir.write(
            "bad_heads.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_u32("demo.embedding_length", 8)
                .metadata_u32("demo.block_count", 4)
                .metadata_u32_array("demo.attention.head_count", &[2, 2])
                .build(),
        );
        let error = Model::open(ModelConfig::new(&bad_heads)).unwrap_err();
        assert!(matches!(
            error,
            ModelError::InvalidMetadata { key, .. } if key == "demo.attention.head_count"
        ));

        let bad_dtype = dir.write(
            "bad_dtype.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_u32("demo.embedding_length", 1)
                .metadata_u32("demo.block_count", 1)
                .metadata_u32("demo.attention.head_count", 1)
                .tensor("bad", &[1], 99, Vec::new())
                .build(),
        );
        assert!(matches!(
            Model::open(ModelConfig::new(&bad_dtype)),
            Err(ModelError::TensorMetadata {
                path,
                tensor,
                source: TensorError::UnknownGgmlType(99)
            }) if path == bad_dtype && tensor == "bad"
        ));
    }

    fn write_bitinf_section(
        image: &mut [u8],
        table_offset: usize,
        index: usize,
        offset: u64,
        length: u64,
        flags: u32,
    ) {
        let base = table_offset + index * 64;
        image[base..base + 8].copy_from_slice(&offset.to_le_bytes());
        image[base + 8..base + 16].copy_from_slice(&length.to_le_bytes());
        image[base + 48..base + 52].copy_from_slice(&(index as u32).to_le_bytes());
        image[base + 52..base + 56].copy_from_slice(&flags.to_le_bytes());
    }

    fn bitinf_4k_image(data: &[u8]) -> Vec<u8> {
        let mut image = vec![0u8; 4096 + data.len()];
        image[..8].copy_from_slice(&BITINF_MAGIC);
        image[8..12].copy_from_slice(&1u32.to_le_bytes());
        image[12..14].copy_from_slice(&0u16.to_le_bytes());
        image[14..16].copy_from_slice(&6u16.to_le_bytes());
        for index in 0..BITINF_NUM_SECTIONS {
            write_bitinf_section(&mut image, 0x10, index, 0, 0, 0);
        }
        write_bitinf_section(&mut image, 0x10, 0, 4096, data.len() as u64, 0);
        image[0x190..0x1b0].copy_from_slice(&[0x5a; 32]);
        image[4096..].copy_from_slice(data);
        image
    }

    fn bitinf_16k_image(data: &[u8]) -> Vec<u8> {
        let mut image = vec![0u8; 16384 + data.len()];
        image[..8].copy_from_slice(&BITINF_MAGIC);
        image[8..12].copy_from_slice(&1u32.to_le_bytes());
        image[12..14].copy_from_slice(&0u16.to_le_bytes());
        image[14..16].copy_from_slice(&6u16.to_le_bytes());
        for index in 0..BITINF_NUM_SECTIONS {
            write_bitinf_section(&mut image, 0x20, index, 0, 0, 0);
        }
        write_bitinf_section(&mut image, 0x20, 0, 16384, data.len() as u64, 0);
        image[0x10..0x12].copy_from_slice(&7u16.to_le_bytes());
        image[0x1a0..0x1c0].copy_from_slice(&[0x77; 32]);
        image[16384..].copy_from_slice(data);
        image
    }

    #[test]
    fn bitinf_reader_validates_both_layouts_and_reads_bounded_sections() {
        let dir = TempDir::new("bitinf-reader");
        let data: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();

        let image4 = bitinf_4k_image(&data);
        let path4 = dir.write("model-4k.bitinf", &image4);
        let file4 = BitInfFile::open(&path4).unwrap();
        assert_eq!(file4.header().layout, BitInfLayout::Page4K);
        assert_eq!(file4.header().page_size, 4096);
        assert_eq!(file4.header().section_table_offset, 0x10);
        assert_eq!(file4.header().tile_layout_id, 0);
        assert_eq!(file4.header().profile, BitInfProfile::Tiered);
        assert_eq!(file4.header().format_minor, 1);
        assert_eq!(file4.header().num_sections, 6);
        assert_eq!(file4.header().engram_shard_sha256, [0x5a; 32]);
        assert_eq!(file4.header().sections[0].file_offset, 4096);
        assert_eq!(file4.header().sections[0].byte_length, 4096);
        assert_eq!(file4.read_section(0).unwrap(), data);
        assert!(file4.read_section(1).unwrap().is_empty());
        assert_eq!(
            file4.read_section(6).unwrap_err(),
            ModelError::InvalidBitInfSection {
                path: path4.clone(),
                section: 6,
            }
        );
        assert_eq!(file4.read_at(4096, 4).unwrap(), data[..4]);
        assert!(matches!(
            file4.read_at(u64::MAX, 2),
            Err(ModelError::BitInfRangeOutOfBounds { .. })
        ));

        let path16 = dir.write("model-16k.bitinf", &bitinf_16k_image(&data));
        let file16 = BitInfFile::open(&path16).unwrap();
        assert_eq!(file16.header().layout, BitInfLayout::Page16K);
        assert_eq!(file16.header().page_size, 16384);
        assert_eq!(file16.header().section_table_offset, 0x20);
        assert_eq!(file16.header().tile_layout_id, 7);
        assert_eq!(file16.header().engram_shard_sha256, [0x77; 32]);
        assert_eq!(file16.header().sections[0].file_offset, 16384);
        assert_eq!(file16.read_section(0).unwrap(), data);

        let mut out_of_file = image4.clone();
        out_of_file[0x18..0x20].copy_from_slice(&8192u64.to_le_bytes());
        let truncated_path = dir.write("truncated-section.bitinf", &out_of_file);
        let truncated = BitInfFile::open(&truncated_path).unwrap();
        assert!(matches!(
            truncated.read_section(0),
            Err(ModelError::BitInfSectionOutOfBounds { .. })
        ));

        let mut bad_magic = image4.clone();
        bad_magic[0] = b'X';
        let magic_path = dir.write("bad-magic.bitinf", &bad_magic);
        assert!(matches!(
            BitInfFile::open(&magic_path),
            Err(ModelError::InvalidBitInfHeader { message, .. }) if message.contains("magic")
        ));

        let mut bad_sections = image4.clone();
        bad_sections[14..16].copy_from_slice(&5u16.to_le_bytes());
        let sections_path = dir.write("bad-sections.bitinf", &bad_sections);
        assert!(matches!(
            BitInfFile::open(&sections_path),
            Err(ModelError::InvalidBitInfHeader { message, .. })
                if message.contains("num_sections")
        ));

        let short_path = dir.write("short.bitinf", &[0u8; 128]);
        assert!(matches!(
            BitInfFile::open(&short_path),
            Err(ModelError::InvalidBitInfHeader { message, .. }) if message.contains("short")
        ));
    }

    fn hex_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
            .collect()
    }

    fn zstd_stored_frame(payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame.push(0xA0);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let header = 1u32 | ((payload.len() as u32) << 3);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(payload);
        frame
    }

    fn build_bitinf_container(layout16: bool, sections: &[(usize, Vec<u8>, u32)]) -> Vec<u8> {
        let page = if layout16 { 16384usize } else { 4096usize };
        let table_offset = if layout16 { 0x20usize } else { 0x10usize };
        let mut image = vec![0u8; page];
        image[..8].copy_from_slice(&BITINF_MAGIC);
        image[8..12].copy_from_slice(&1u32.to_le_bytes());
        image[12..14].copy_from_slice(&0u16.to_le_bytes());
        image[14..16].copy_from_slice(&6u16.to_le_bytes());
        if layout16 {
            image[0x10..0x12].copy_from_slice(&7u16.to_le_bytes());
        }
        for index in 0..BITINF_NUM_SECTIONS {
            write_bitinf_section(&mut image, table_offset, index, 0, 0, 0);
        }
        let mut offset = page;
        for (section_id, data, flags) in sections {
            if data.is_empty() {
                continue;
            }
            let padded = data.len().div_ceil(page) * page;
            image.resize(offset + padded, 0);
            image[offset..offset + data.len()].copy_from_slice(data);
            write_bitinf_section(
                &mut image,
                table_offset,
                *section_id,
                offset as u64,
                data.len() as u64,
                *flags,
            );
            offset += padded;
        }
        image
    }

    fn put_bitinf_tensor(
        payload: &mut Vec<u8>,
        entries: &mut Vec<Value>,
        name: &str,
        format: &str,
        shape: &[usize],
        data: &[u8],
    ) {
        let padding = (64 - payload.len() % 64) % 64;
        payload.resize(payload.len() + padding, 0);
        let offset = payload.len();
        payload.extend_from_slice(data);
        entries.push(serde_json::json!({
            "name": name,
            "format": format,
            "shape": shape,
            "offset": offset,
            "bytes": data.len(),
        }));
    }

    fn bitinf_sk_block(format: &str, payload: &[u8]) -> Vec<u8> {
        let size = bitinf_sk_format(format).unwrap();
        let mut block = vec![0u8; size];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..6].fill(255);
        block[6..].copy_from_slice(payload);
        assert_eq!(block.len(), size);
        block
    }

    #[test]
    fn gguf_extended_attention_moe_ple_metadata_and_aliases() {
        let dir = TempDir::new("extended-gguf");
        let image = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 16)
            .metadata_u32("demo.block_count", 4)
            .metadata_u32("demo.nextn_predict_layers", 1)
            .metadata_u32("demo.attention.head_count", 4)
            .metadata_u32("demo.attention.head_count_kv", 2)
            .metadata_u32("demo.attention.key_length", 4)
            .metadata_u32("demo.attention.value_length", 4)
            .metadata_u32("demo.rope.dimension_count", 4)
            .metadata_f32("demo.rope.freq_base", 10000.0)
            .metadata_f32("demo.rope.freq_scale", 0.5)
            .metadata_str("demo.rope.scaling.type", "yarn")
            .metadata_f32("demo.rope.scaling.factor", 2.0)
            .metadata_bool("demo.attention_bias", false)
            .metadata_u32("demo.attention.sliding_window", 128)
            .metadata_f32("demo.attention.scale", 0.25)
            .metadata_u32_array("demo.attention.compress_ratios", &[0, 0, 4])
            .metadata_u32("demo.attention.indexer.head_count", 2)
            .metadata_u32("demo.attention.indexer.key_length", 4)
            .metadata_u32("demo.attention.indexer.top_k", 32)
            .metadata_u32("demo.expert_count", 4)
            .metadata_u32("demo.expert_used_count", 2)
            .metadata_u32("demo.expert_feed_forward_length", 32)
            .metadata_u32("demo.expert_shared_feed_forward_length", 32)
            .metadata_u32("demo.expert_shared_count", 2)
            .metadata_u32("demo.expert_gating_func", 1)
            .metadata_f32("demo.expert_weights_scale", 1.5)
            .metadata_bool("demo.expert_weights_norm", true)
            .metadata_u32("demo.expert_latent_length", 8)
            .metadata_u32("demo.full_attention_interval", 4)
            .metadata_u32("demo.embedding_length_per_layer_input", 8)
            .metadata_u32("demo.ple.ngram_size", 3)
            .metadata_u32("demo.ple.heads_per_ngram", 2)
            .metadata_u32_array("demo.ple.layers", &[0, 2])
            .metadata_u32_array("demo.ple.head_offsets", &[0; 8])
            .metadata_u32_array("demo.ple.head_vocab_sizes", &[100; 8])
            .metadata_u32_array("demo.ple.layer_multipliers", &[1; 6])
            .metadata_f32("demo.attention.layer_norm_rms_epsilon", 1e-5)
            .tensor("token_embd.weight", &[2, 2], 0, f32_bytes(&[1.0; 4]))
            .tensor("blk.0.attn_q.weight", &[2, 2], 0, f32_bytes(&[2.0; 4]))
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[2, 2],
                0,
                f32_bytes(&[3.0; 4]),
            )
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                &[2, 2],
                0,
                f32_bytes(&[4.0; 4]),
            )
            .tensor(
                "blk.0.ffn_gate_shexp.weight",
                &[2, 2],
                0,
                f32_bytes(&[5.0; 4]),
            )
            .build();
        let path = dir.write("extended.gguf", &image);
        let model = Model::open(ModelConfig::new(&path)).unwrap();
        let arch = model.architecture();
        assert_eq!(arch.attention_bias, Some(false));
        assert_eq!(arch.attention_sliding_window, Some(128));
        assert_eq!(arch.attention_scale, Some(0.25));
        assert_eq!(arch.attention_compress_ratios, Some(vec![0, 0, 4]));
        assert_eq!(arch.attention_indexer_head_count, Some(2));
        assert_eq!(arch.attention_indexer_key_length, Some(4));
        assert_eq!(arch.attention_indexer_top_k, Some(32));
        assert_eq!(arch.rope_freq_scale, Some(0.5));
        assert_eq!(arch.rope_scaling_type.as_deref(), Some("yarn"));
        assert_eq!(arch.rope_scaling_factor, Some(2.0));
        assert_eq!(arch.expert_shared_count, Some(2));
        assert_eq!(arch.expert_gating_func, Some(1));
        assert_eq!(arch.expert_weights_scale, Some(1.5));
        assert_eq!(arch.expert_weights_norm, Some(true));
        assert_eq!(arch.expert_latent_length, Some(8));
        assert_eq!(arch.ple_embedding_length, Some(8));
        assert_eq!(arch.ple_ngram_size, Some(3));
        assert_eq!(arch.ple_heads_per_ngram, Some(2));
        assert_eq!(arch.ple_layers, Some(vec![0, 2]));

        assert_eq!(
            canonical_tensor_name("model.layers.0.self_attn.q_proj.weight"),
            "blk.0.attn_q.weight"
        );
        assert_eq!(
            canonical_tensor_name("model.embed_tokens.weight"),
            "token_embd.weight"
        );
        assert_eq!(
            canonical_tensor_name("model.layers.0.mlp.experts.gate_proj.weight"),
            "blk.0.ffn_gate_exps.weight"
        );
        assert_eq!(
            model.tensor("model.embed_tokens.weight"),
            model.tensor("token_embd.weight")
        );
        assert_eq!(
            model.tensor("model.layers.0.self_attn.q_proj.weight"),
            model.tensor("blk.0.attn_q.weight")
        );
        assert_eq!(
            model.tensor("model.layers.0.mlp.experts.gate_proj.weight"),
            model.tensor("blk.0.ffn_gate_exps.weight")
        );
        assert_eq!(
            model.tensor("model.layers.0.mlp.gate.weight"),
            model.tensor("blk.0.ffn_gate_inp.weight")
        );
        assert_eq!(
            model.tensor("model.layers.0.mlp.shared_expert.gate_proj.weight"),
            model.tensor("blk.0.ffn_gate_shexp.weight")
        );
        assert!(model
            .tensor("model.layers.0.mlp.experts.0.gate_proj.weight")
            .is_none());

        let hf_image = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 4)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 1)
            .tensor("model.embed_tokens.weight", &[4], 0, f32_bytes(&[9.0; 4]))
            .build();
        let hf_path = dir.write("hf-names.gguf", &hf_image);
        let hf_model = Model::open(ModelConfig::new(&hf_path)).unwrap();
        assert_eq!(
            hf_model.tensor("token_embd.weight"),
            hf_model.tensor("model.embed_tokens.weight")
        );
        assert_eq!(hf_model.tensor("token_embd.weight").unwrap().shape(), &[4]);

        let bad_ratios = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 4)
            .metadata_u32("demo.block_count", 4)
            .metadata_u32("demo.attention.head_count", 2)
            .metadata_u32_array("demo.attention.compress_ratios", &[0, 1])
            .build();
        let bad_ratios_path = dir.write("bad-ratios.gguf", &bad_ratios);
        assert!(matches!(
            Model::open(ModelConfig::new(&bad_ratios_path)).unwrap_err(),
            ModelError::InvalidMetadata { key, .. } if key == "demo.attention.compress_ratios"
        ));

        let bad_ple = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 4)
            .metadata_u32("demo.block_count", 4)
            .metadata_u32("demo.attention.head_count", 2)
            .metadata_u32("demo.ple.ngram_size", 3)
            .metadata_u32("demo.ple.heads_per_ngram", 2)
            .metadata_u32_array("demo.ple.layers", &[0])
            .metadata_u32_array("demo.ple.head_offsets", &[0, 0])
            .build();
        let bad_ple_path = dir.write("bad-ple.gguf", &bad_ple);
        assert!(matches!(
            Model::open(ModelConfig::new(&bad_ple_path)).unwrap_err(),
            ModelError::InvalidMetadata { key, .. } if key == "demo.ple.head_offsets"
        ));

        let bad_ple_layer = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 4)
            .metadata_u32("demo.block_count", 2)
            .metadata_u32("demo.attention.head_count", 2)
            .metadata_u32_array("demo.ple.layers", &[2])
            .build();
        let bad_ple_layer_path = dir.write("bad-ple-layer.gguf", &bad_ple_layer);
        assert!(matches!(
            Model::open(ModelConfig::new(&bad_ple_layer_path)).unwrap_err(),
            ModelError::InvalidMetadata { key, .. } if key == "demo.ple.layers"
        ));

        let odd_rope = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 4)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 1)
            .metadata_u32("demo.rope.dimension_count", 3)
            .build();
        let odd_rope_path = dir.write("odd-rope.gguf", &odd_rope);
        assert!(matches!(
            Model::open(ModelConfig::new(&odd_rope_path)).unwrap_err(),
            ModelError::InvalidMetadata { key, .. } if key == "demo.rope.dimension_count"
        ));
    }

    #[test]
    fn bitinf_zstd_manifest_and_tensor_decoding_in_both_layouts() {
        let dir = TempDir::new("bitinf-tensors");
        let mut payload = Vec::new();
        let mut entries: Vec<Value> = Vec::new();
        put_bitinf_tensor(
            &mut payload,
            &mut entries,
            "model.embed_tokens.weight",
            "F32",
            &[2, 2],
            &f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        );
        put_bitinf_tensor(
            &mut payload,
            &mut entries,
            "bf16.weight",
            "BF16",
            &[2],
            &[0x80, 0x3f, 0x00, 0xc0],
        );
        let mut s8 = vec![0u8; 262];
        s8[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        s8[2..6].fill(255);
        s8[6] = 1;
        s8[6 + 64] = (-2i8) as u8;
        s8[6 + 255] = 127;
        put_bitinf_tensor(&mut payload, &mut entries, "s8.weight", "S8_K", &[256], &s8);
        let mut s2 = vec![0u8; 70];
        s2[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        s2[2..6].fill(255);
        s2[6] = 0xe4;
        put_bitinf_tensor(&mut payload, &mut entries, "s2.weight", "S2_K", &[256], &s2);
        let mut s15 = vec![0u8; 58];
        s15[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        s15[2..6].fill(255);
        s15[6] = 196;
        put_bitinf_tensor(
            &mut payload,
            &mut entries,
            "s15.weight",
            "S1.5",
            &[256],
            &s15,
        );
        let mut e8p_table = vec![0u8; 2048];
        e8p_table[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        put_bitinf_tensor(
            &mut payload,
            &mut entries,
            "sq.e8p_tables",
            "U8",
            &[256, 8],
            &e8p_table,
        );
        let mut e8p = vec![0u8; 70];
        e8p[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        e8p[2..6].fill(255);
        e8p[7] = 0x01;
        put_bitinf_tensor(
            &mut payload,
            &mut entries,
            "e8p.weight",
            "S2_E8P",
            &[256],
            &e8p,
        );

        let manifest = serde_json::json!({
            "format": "container-v1.1",
            "arch": "qwen4_moe",
            "model_name": "Synthetic BitInf",
            "config": {
                "text_config": {
                    "hidden_size": 16,
                    "moe_intermediate_size": 16,
                    "num_hidden_layers": 1,
                    "num_experts": 1
                }
            },
            "num_physical_layers": 1,
            "num_experts_per_layer": 1,
            "trunk_tensors": entries,
        });
        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        let manifest_zstd = zstd_stored_frame(&manifest_json);

        for layout16 in [false, true] {
            let image = build_bitinf_container(
                layout16,
                &[(1, payload.clone(), 0), (0, manifest_zstd.clone(), 0)],
            );
            let name = if layout16 {
                "tensors-16k.bitinf"
            } else {
                "tensors-4k.bitinf"
            };
            let path = dir.write(name, &image);
            let file = BitInfFile::open(&path).unwrap();
            assert_eq!(
                file.header().layout,
                if layout16 {
                    BitInfLayout::Page16K
                } else {
                    BitInfLayout::Page4K
                }
            );
            let parsed = file.manifest().unwrap();
            assert!(std::ptr::eq(parsed, file.manifest().unwrap()));
            assert_eq!(parsed.arch.as_deref(), Some("qwen4_moe"));
            assert_eq!(parsed.model_name.as_deref(), Some("Synthetic BitInf"));
            assert_eq!(parsed.hidden_size, Some(16));
            assert_eq!(parsed.intermediate_size, Some(16));
            assert_eq!(parsed.num_layers, Some(1));
            assert_eq!(parsed.num_physical_layers, Some(1));
            assert_eq!(parsed.experts_per_layer, Some(1));
            assert_eq!(parsed.trunk_tensors.len(), 7);
            let mut window = [0u8; 4];
            file.read_at_into(file.header().sections[1].file_offset, &mut window)
                .unwrap();
            assert_eq!(window, 1.0f32.to_le_bytes());

            let embedding = file.load_tensor("model.embed_tokens.weight").unwrap();
            assert_eq!(embedding.dtype(), DType::F32);
            assert_eq!(embedding.shape(), &[2, 2]);
            assert_eq!(
                embedding.dequantize_to_f32().unwrap().as_slice(),
                &[1.0, 2.0, 3.0, 4.0]
            );
            assert_eq!(file.load_tensor("token_embd.weight").unwrap(), embedding);

            let bf16 = file.load_tensor("bf16.weight").unwrap();
            assert_eq!(bf16.dtype(), DType::BF16);
            assert_eq!(bf16.dequantize_to_f32().unwrap().as_slice(), &[1.0, -2.0]);
            let s8 = file.load_tensor("s8.weight").unwrap();
            assert_eq!(s8.dtype(), DType::F32);
            assert_eq!(s8.shape(), &[256]);
            let s8_values = s8.dequantize_to_f32().unwrap();
            assert_eq!(s8_values[0], 0.5);
            assert_eq!(s8_values[64], -1.0);
            assert_eq!(s8_values[255], 63.5);
            let s2 = file.load_tensor("s2.weight").unwrap();
            let s2_values = s2.dequantize_to_f32().unwrap();
            assert_eq!(&s2_values.as_slice()[..4], &[-0.75, -0.25, 0.25, 0.75]);
            let s15 = file.load_tensor("s15.weight").unwrap();
            let s15_values = s15.dequantize_to_f32().unwrap();
            assert_eq!(&s15_values.as_slice()[..5], &[0.0, 0.5, -0.5, 0.0, 0.5]);
            assert_eq!(s15_values[255], -0.5);
            let e8p = file.load_tensor("e8p.weight").unwrap();
            let e8p_values = e8p.dequantize_to_f32().unwrap();
            assert_eq!(
                &e8p_values.as_slice()[..8],
                &[-0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
            );
            assert!(matches!(
                file.load_tensor("sq.e8p_tables"),
                Err(ModelError::BitInfUnsupportedFormat { format, .. }) if format == "U8"
            ));
            let codebook = file.tensor_info("sq.e8p_tables").unwrap();
            assert_eq!(file.read_tensor_raw(codebook).unwrap(), e8p_table);
            let all = file.load_tensors().unwrap();
            assert_eq!(all.len(), 6);
            assert_eq!(all[0].name, "model.embed_tokens.weight");
        }

        let plain_image =
            build_bitinf_container(false, &[(1, payload, 0), (0, manifest_json.clone(), 0)]);
        let plain_path = dir.write("plain-manifest.bitinf", &plain_image);
        let plain = BitInfFile::open(&plain_path).unwrap();
        assert_eq!(plain.manifest().unwrap().arch.as_deref(), Some("qwen4_moe"));
        assert_eq!(
            plain.load_tensor("token_embd.weight").unwrap().dtype(),
            DType::F32
        );
    }

    #[test]
    fn bitinf_sk_s3_to_s6_codecs_decode_reference_values() {
        let mut payload = vec![0u8; 96];
        payload[64] = 0x0f;
        let block = bitinf_sk_block("S3_K", &payload);
        let values = decode_bitinf_sk(&block, "S3_K", &[256], None).unwrap();
        assert_eq!(&values[..5], &[0.25, 0.25, 0.25, 0.25, -1.75]);

        let mut payload = vec![0u8; 128];
        payload[0] = 0x7f;
        let block = bitinf_sk_block("S4_K", &payload);
        let values = decode_bitinf_sk(&block, "S4_K", &[256], None).unwrap();
        assert_eq!(&values[..3], &[3.75, -0.25, -3.75]);

        let mut payload = vec![0u8; 160];
        payload[128] = 0x03;
        let block = bitinf_sk_block("S5_K", &payload);
        let values = decode_bitinf_sk(&block, "S5_K", &[256], None).unwrap();
        assert_eq!(&values[..3], &[0.25, 0.25, -7.75]);

        let mut payload = vec![0u8; 192];
        payload[128] = 0x03;
        let block = bitinf_sk_block("S6_K", &payload);
        let values = decode_bitinf_sk(&block, "S6_K", &[256], None).unwrap();
        assert_eq!(&values[..4], &[8.25, -15.75, -15.75, -15.75]);
    }

    #[test]
    fn bitinf_expert_slab_decodes_into_typed_tensors() {
        let dir = TempDir::new("bitinf-expert");
        let manifest = serde_json::json!({
            "format": "container-v1.11",
            "arch": "qwen4_moe",
            "config": {
                "text_config": {
                    "hidden_size": 16,
                    "moe_intermediate_size": 16,
                    "num_hidden_layers": 1,
                    "num_experts": 1
                }
            },
            "num_physical_layers": 1,
            "num_experts_per_layer": 1,
            "trunk_tensors": []
        });
        let manifest_zstd = zstd_stored_frame(&serde_json::to_vec(&manifest).unwrap());

        let mut directory = vec![0u8; 32];
        directory[0..2].copy_from_slice(&0u16.to_le_bytes());
        directory[2] = 2;
        directory[3] = 4;
        directory[8..16].copy_from_slice(&0u64.to_le_bytes());
        directory[16..20].copy_from_slice(&16384u32.to_le_bytes());
        directory[20..24].copy_from_slice(&172u32.to_le_bytes());

        let mut body = vec![0u8; 16384];
        for index in 0..16 {
            body[index * 2..index * 2 + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        let first_gu = bitinf_sk_block("S2_K", &[0u8; 64]);
        body[32..32 + 70].copy_from_slice(&first_gu);
        let second_gu = bitinf_sk_block("S2_K", &[0xffu8; 64]);
        body[32 + 70..32 + 140].copy_from_slice(&second_gu);
        let down = bitinf_sk_block("S4_K", &[0u8; 128]);
        body[172..172 + 134].copy_from_slice(&down);

        let image = build_bitinf_container(
            true,
            &[(3, directory, 0), (4, body, 0), (0, manifest_zstd, 0)],
        );
        let path = dir.write("expert.bitinf", &image);
        let file = BitInfFile::open(&path).unwrap();
        let entries = file.expert_entries().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].gu_code_id, 2);
        assert_eq!(entries[0].dn_code_id, 4);
        assert_eq!(entries[0].body_bytes, 16384);
        assert_eq!(entries[0].dn_offset, 172);

        let expert = file.load_expert(0).unwrap();
        assert_eq!(expert.directory_index, 0);
        assert_eq!(expert.layer, Some(0));
        assert_eq!(expert.scales.dtype(), DType::F16);
        assert_eq!(expert.scales.shape(), &[16]);
        assert_eq!(
            expert.scales.dequantize_to_f32().unwrap().as_slice(),
            &[0.5; 16]
        );
        assert_eq!(expert.gate_up.dtype(), DType::F32);
        assert_eq!(expert.gate_up.shape(), &[32, 16]);
        let gate_up = expert.gate_up.dequantize_to_f32().unwrap();
        assert_eq!(gate_up[0], -0.75);
        assert_eq!(gate_up[256], 0.75);
        assert_eq!(expert.down.dtype(), DType::F32);
        assert_eq!(expert.down.shape(), &[16, 16]);
        let down_values = expert.down.dequantize_to_f32().unwrap();
        assert_eq!(down_values[0], -3.75);
        assert_eq!(down_values[255], -3.75);
        assert!(matches!(
            file.load_expert(1),
            Err(ModelError::BitInfExpertOutOfBounds {
                directory_index: 1,
                count: 1,
                ..
            })
        ));
    }

    #[test]
    fn compressed_zstd_bitinf_manifest_and_manifest_errors() {
        let dir = TempDir::new("bitinf-zstd");
        let compressed = hex_bytes(concat!(
            "28b52ffd6484071d0300d204121980c53a84c5318480bbb233847da126111a19fcf98a9e28a54fc29c4fcdeec6188817",
            "e8cb4640abedc54df70d5ad91edc2ed19385385637df5e4c0fd427d8e336008faea8982e030800cce32f00862d7441f0",
            "239782a1000e605418d0080505be21d48c",
        ));
        let path = dir.write(
            "compressed.bitinf",
            &build_bitinf_container(true, &[(0, compressed, 0)]),
        );
        let file = BitInfFile::open(&path).unwrap();
        if zstd_runtime::available() {
            let manifest = file.manifest().unwrap();
            assert_eq!(manifest.arch.as_deref(), Some("qwen4exp_q4_lite"));
        } else {
            assert!(matches!(
                file.manifest(),
                Err(ModelError::InvalidBitInfManifest { message, .. })
                    if message.contains("libzstd")
            ));
        }

        let invalid_frame = dir.write(
            "invalid-frame.bitinf",
            &build_bitinf_container(false, &[(0, b"notzstd".to_vec(), 0)]),
        );
        let invalid = BitInfFile::open(&invalid_frame).unwrap();
        assert!(matches!(
            invalid.manifest(),
            Err(ModelError::InvalidBitInfManifest { message, .. })
                if message.contains("not a zstd frame")
        ));

        let bad_json = dir.write(
            "bad-json.bitinf",
            &build_bitinf_container(false, &[(0, zstd_stored_frame(b"not json"), 0)]),
        );
        let bad_json_file = BitInfFile::open(&bad_json).unwrap();
        assert!(matches!(
            bad_json_file.manifest(),
            Err(ModelError::InvalidBitInfManifest { message, .. })
                if message.contains("manifest JSON")
        ));
    }

    fn push_metadata_u32(metadata: &mut Vec<u8>, key: &str, value: u32) {
        push_string(metadata, key);
        metadata.extend_from_slice(&4u32.to_le_bytes());
        metadata.extend_from_slice(&value.to_le_bytes());
    }

    fn push_metadata_string(metadata: &mut Vec<u8>, key: &str, value: &str) {
        push_string(metadata, key);
        metadata.extend_from_slice(&8u32.to_le_bytes());
        push_string(metadata, value);
    }

    /// Minimal GGUF header with explicit tensor-directory offsets and no payload.
    fn sparse_gguf_header(tensors: &[(&str, &[u64], u32, u64)]) -> (Vec<u8>, u64) {
        let mut metadata = Vec::new();
        push_metadata_string(&mut metadata, "general.architecture", "demo");
        push_metadata_u32(&mut metadata, "demo.embedding_length", 8);
        push_metadata_u32(&mut metadata, "demo.block_count", 1);
        push_metadata_u32(&mut metadata, "demo.attention.head_count", 2);
        let metadata_count = 4u64;
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&metadata_count.to_le_bytes());
        header.extend_from_slice(&metadata);
        for &(name, dims, ggml_type, offset) in tensors {
            push_string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
        }
        let data_offset = header.len().div_ceil(32) as u64 * 32;
        header.resize(data_offset as usize, 0);
        (header, data_offset)
    }

    #[test]
    fn metadata_only_model_exposes_split_tensor_metadata_and_lazy_windows() {
        let dir = TempDir::new("lazy-split");
        let f16_bytes = vec![0x00, 0x3c, 0x00, 0x38, 0x00, 0x40, 0x00, 0x42];
        let shard1 = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 8)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 2)
            .tensor("a", &[2], 0, f32_bytes(&[1.0, 2.0]))
            .tensor("q", &[32, 2], 8, q8_payload());
        let shard2 = GgufBuilder::new().tensor("token_embd.weight", &[4], 1, f16_bytes.clone());
        let first = dir.write("lazy-00001-of-00002.gguf", &shard1.build());
        let second = dir.write("lazy-00002-of-00002.gguf", &shard2.build());

        let model = Model::open_metadata(
            ModelConfig::new(&first)
                .with_shard(2)
                .with_max_memory_bytes(0),
        )
        .unwrap();
        assert_eq!(model.role(), ModelRole::Model);
        assert!(model.is_metadata_only());
        assert_eq!(model.total_payload_bytes(), 0);
        assert_eq!(model.total_loaded_bytes(), 0);
        assert_eq!(model.architecture().embedding_length, Some(8));
        assert_eq!(model.tensor_count(), 3);
        assert_eq!(
            model.tensor_names().collect::<Vec<_>>(),
            vec!["a", "q", "token_embd.weight"]
        );
        assert_eq!(model.shards().len(), 2);
        assert!(model.shards().iter().all(|shard| !shard.selected));
        assert_eq!(model.shards()[0].tensor_count, 2);
        assert_eq!(model.shards()[1].tensor_count, 1);
        assert!(model.tensor("a").is_none());
        assert!(model.tensor_entry("a").is_none());

        let a = model.tensor_metadata("a").unwrap();
        assert_eq!(a.dtype, DType::F32);
        assert_eq!(a.shape, vec![2]);
        assert_eq!(a.numel(), 2);
        assert_eq!(a.byte_len, 8);
        assert_eq!(a.shard, 1);
        assert_eq!(a.shard_path, first);
        assert_eq!(a.ggml_type, 0);
        assert_eq!(a.row_len, 2);
        assert_eq!(a.row_count, 1);
        assert_eq!(a.row_bytes, 8);
        assert!(a.file_offset >= model.header().data_offset);
        let q = model.tensor_metadata("q").unwrap();
        assert_eq!(q.dtype, DType::Q8_0);
        assert_eq!(q.shape, vec![2, 32]);
        assert_eq!(q.numel(), 64);
        assert_eq!(q.byte_len, q8_payload().len() as u64);
        assert_eq!(q.shard, 1);
        assert_eq!(q.shard_path, first);
        assert_eq!(q.ggml_type, 8);
        assert_eq!(q.row_len, 32);
        assert_eq!(q.row_count, 2);
        assert_eq!(q.row_bytes, 34);
        let embedding = model.tensor_metadata("token_embd.weight").unwrap();
        assert_eq!(embedding.dtype, DType::F16);
        assert_eq!(embedding.shape, vec![4]);
        assert_eq!(embedding.byte_len, 8);
        assert_eq!(embedding.shard, 2);
        assert_eq!(embedding.shard_path, second);
        assert_eq!(embedding.ggml_type, 1);
        assert_eq!(embedding.row_len, 4);
        assert_eq!(embedding.row_count, 1);
        assert_eq!(embedding.row_bytes, 8);
        assert!(model.tensor_metadata("missing").is_none());

        let lazy = model.lazy_gguf().unwrap();
        assert_eq!(lazy.shards().len(), 2);
        assert_eq!(lazy.tensor_count(), 3);
        assert_eq!(lazy.total_payload_bytes(), 84);
        assert_eq!(
            lazy.primary_header().get_str("general.architecture"),
            Some("demo")
        );
        assert_eq!(lazy.shards()[1].path, second);

        let mut window = [0u8; 4];
        model.read_gguf_raw_range("a", 4, &mut window).unwrap();
        assert_eq!(window.to_vec(), f32_bytes(&[2.0]));
        assert_eq!(model.read_gguf_raw("a").unwrap(), f32_bytes(&[1.0, 2.0]));
        let payload = q8_payload();
        let mut q_window = [0u8; 5];
        model.read_gguf_raw_range("q", 3, &mut q_window).unwrap();
        assert_eq!(q_window, payload[3..8]);
        assert_eq!(model.read_gguf_raw("q").unwrap(), payload);
        assert_eq!(model.read_gguf_raw("token_embd.weight").unwrap(), f16_bytes);
        // Alias lookup goes through the same lazy index and shard.
        assert_eq!(
            model.read_gguf_raw("model.embed_tokens.weight").unwrap(),
            f16_bytes
        );
        assert!(matches!(
            model.read_gguf_raw_range("a", 6, &mut window),
            Err(ModelError::GgufLazy {
                source: GgufLazyError::RangeOutOfBounds { .. }
            })
        ));
        assert!(matches!(
            model.read_gguf_raw("missing"),
            Err(ModelError::MissingTensor { .. })
        ));

        // Direct set API works without a Model wrapper.
        let set = GgufLazySet::open(&[first.clone(), second.clone()]).unwrap();
        assert_eq!(set.tensor_count(), 3);
        assert_eq!(set.tensor("q").unwrap().dtype, DType::Q8_0);

        // Eager metadata/raw range compatibility remains available.
        let eager = Model::open(ModelConfig::new(&first)).unwrap();
        assert_eq!(eager.tensor_metadata("q").unwrap(), q);
        assert_eq!(
            eager.read_gguf_raw_range("q", 3, &mut q_window).unwrap(),
            ()
        );
        assert_eq!(q_window, payload[3..8]);
        assert!(matches!(
            eager.read_gguf_raw_range("q", payload.len() as u64 - 1, &mut window),
            Err(ModelError::GgufRangeOutOfBounds { .. })
        ));

        // A metadata-only projector can be discovered for multimodal config checks.
        let projector = dir.write("mmproj.gguf", &projector_builder().build());
        let main_model = GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 8)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 2)
            .tensor("a", &[2], 0, f32_bytes(&[1.0, 2.0]))
            .build();
        let main_path = dir.write("main.gguf", &main_model);
        let with_projector =
            Model::open_metadata(ModelConfig::new(&main_path).with_mmproj_path(&projector))
                .unwrap();
        let projector_model = with_projector.projector().unwrap();
        assert_eq!(projector_model.role(), ModelRole::Projector);
        assert!(projector_model.is_metadata_only());
        assert_eq!(
            projector_model.architecture().projector_type.as_deref(),
            Some("mlp")
        );
        assert!(projector_model.tensor_metadata("v.blk.0.weight").is_some());
        assert!(projector_model.tensor("v.blk.0.weight").is_none());
    }

    #[test]
    fn lazy_gguf_sparse_file_reads_positionally_and_rejects_truncation() {
        let dir = TempDir::new("lazy-sparse");
        let relative_offset = 16u64 * 1024 * 1024;
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let (header, data_offset) =
            sparse_gguf_header(&[("lazy.weight", &[4], 0, relative_offset)]);
        let path = dir.path().join("sparse.gguf");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        let absolute = data_offset + relative_offset;
        file.set_len(absolute + payload.len() as u64).unwrap();
        file.seek(SeekFrom::Start(absolute)).unwrap();
        file.write_all(&payload).unwrap();
        file.sync_data().unwrap();
        drop(file);

        let model = Model::open_metadata(ModelConfig::new(&path).with_max_memory_bytes(0)).unwrap();
        let metadata = model.tensor_metadata("lazy.weight").unwrap();
        assert_eq!(metadata.file_offset, absolute);
        assert_eq!(metadata.byte_len, 16);
        assert_eq!(metadata.shape, vec![4]);
        assert_eq!(metadata.dtype, DType::F32);
        let mut window = [0u8; 4];
        model
            .read_gguf_raw_range("lazy.weight", 8, &mut window)
            .unwrap();
        assert_eq!(window, [9, 10, 11, 12]);
        assert_eq!(model.read_gguf_raw("lazy.weight").unwrap(), payload);

        let missing_tail = dir.path().join("truncated.gguf");
        let mut short = std::fs::File::create(&missing_tail).unwrap();
        short.write_all(&header).unwrap();
        short.set_len(absolute + payload.len() as u64 - 8).unwrap();
        short.sync_data().unwrap();
        drop(short);
        let error = Model::open_metadata(ModelConfig::new(&missing_tail)).unwrap_err();
        assert!(matches!(
            error,
            ModelError::GgufLazy {
                source: GgufLazyError::TruncatedTensor {
                    tensor,
                    file_offset,
                    byte_len: 16,
                    ..
                }
            } if tensor == "lazy.weight" && file_offset == absolute
        ));

        let bad_rows = dir.write(
            "badrows.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_u32("demo.embedding_length", 8)
                .metadata_u32("demo.block_count", 1)
                .metadata_u32("demo.attention.head_count", 2)
                .tensor("bad.q", &[33, 2], 8, vec![0u8; 68])
                .build(),
        );
        assert!(matches!(
            Model::open_metadata(ModelConfig::new(&bad_rows)),
            Err(ModelError::GgufLazy {
                source: GgufLazyError::TensorMetadata {
                    source: TensorError::RowBlockMismatch { .. },
                    ..
                }
            })
        ));

        let unknown_path = dir.write(
            "unknown.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_u32("demo.embedding_length", 8)
                .metadata_u32("demo.block_count", 1)
                .metadata_u32("demo.attention.head_count", 2)
                .tensor("bad.weight", &[4], 250, Vec::new())
                .build(),
        );
        assert!(matches!(
            Model::open_metadata(ModelConfig::new(&unknown_path)),
            Err(ModelError::GgufLazy {
                source: GgufLazyError::TensorMetadata { .. }
            })
        ));
    }

    #[test]
    fn lazy_row_reads_dequantize_requested_rows_and_huge_sparse_single_row() {
        let dir = TempDir::new("lazy-rows");
        let q8 = q8_payload();
        let small_path = dir.write(
            "rows.gguf",
            &GgufBuilder::new()
                .metadata_str("general.architecture", "demo")
                .metadata_u32("demo.embedding_length", 8)
                .metadata_u32("demo.block_count", 1)
                .metadata_u32("demo.attention.head_count", 2)
                .tensor("q", &[32, 2], 8, q8.clone())
                .build(),
        );
        let model =
            Model::open_metadata(ModelConfig::new(&small_path).with_max_memory_bytes(0)).unwrap();
        let metadata = model.tensor_metadata("q").unwrap();
        assert_eq!(metadata.row_len, 32);
        assert_eq!(metadata.row_count, 2);
        assert_eq!(metadata.row_bytes, 34);
        assert_eq!(metadata.shard_path, small_path);
        assert_eq!(metadata.shard, 1);
        assert_eq!(metadata.file_offset, model.header().data_offset);
        let full = Tensor::new(DType::Q8_0, [2, 32], q8)
            .unwrap()
            .dequantize_to_f32()
            .unwrap()
            .into_vec();
        assert_eq!(model.read_tensor_rows_range("q", 0, 2).unwrap(), full);
        assert_eq!(
            model.read_tensor_rows_range("q", 1, 1).unwrap(),
            full[32..64]
        );
        assert!(model.read_tensor_rows_range("q", 2, 0).unwrap().is_empty());
        assert!(matches!(
            model.read_tensor_rows_range("q", 2, 1),
            Err(ModelError::GgufRowRangeOutOfBounds {
                row_start: 2,
                row_count: 1,
                total_rows: 2,
                ..
            })
        ));
        let set = GgufLazySet::open(&[small_path]).unwrap();
        assert_eq!(set.read_tensor_rows_range("q", 1, 1).unwrap(), full[32..64]);
        assert!(matches!(
            set.read_tensor_rows_range("q", 3, 1),
            Err(GgufLazyError::RowRangeOutOfBounds { .. })
        ));

        // A huge sparse tensor: only the last row is backed by concrete bytes in the
        // sparse file. Reading that single row must touch 34 bytes, not the ~2 GiB
        // tensor payload (and must not attempt full-tensor dequantization).
        let huge_rows = 64_000_000usize;
        let row_bytes = 34u64;
        let relative_offset = 16u64 * 1024 * 1024;
        let dims = [32u64, huge_rows as u64];
        let (header, data_offset) = sparse_gguf_header(&[("huge", &dims, 8, relative_offset)]);
        let huge_path = dir.path().join("huge.gguf");
        let mut file = std::fs::File::create(&huge_path).unwrap();
        file.write_all(&header).unwrap();
        let tensor_base = data_offset + relative_offset;
        let raw_len = huge_rows as u64 * row_bytes;
        let last_row_file_offset = tensor_base + (huge_rows as u64 - 1) * row_bytes;
        file.set_len(tensor_base + raw_len).unwrap();
        file.seek(SeekFrom::Start(last_row_file_offset)).unwrap();
        let last_block = q8_payload()[..34].to_vec();
        file.write_all(&last_block).unwrap();
        drop(file);

        let huge_model =
            Model::open_metadata(ModelConfig::new(&huge_path).with_max_memory_bytes(0)).unwrap();
        let huge = huge_model.tensor_metadata("huge").unwrap();
        assert_eq!(huge.shape, vec![huge_rows, 32]);
        assert_eq!(huge.row_len, 32);
        assert_eq!(huge.row_count, huge_rows);
        assert_eq!(huge.row_bytes, row_bytes);
        assert_eq!(huge.byte_len, raw_len);
        assert_eq!(huge.file_offset, tensor_base);
        assert_eq!(huge.shard_path, huge_path);
        assert_eq!(huge_model.total_payload_bytes(), 0);
        assert_eq!(
            huge_model.lazy_gguf().unwrap().total_payload_bytes(),
            raw_len
        );
        let expected_row = Tensor::new(DType::Q8_0, [1, 32], last_block)
            .unwrap()
            .dequantize_to_f32()
            .unwrap()
            .into_vec();
        let row = huge_model
            .read_tensor_rows_range("huge", huge_rows - 1, 1)
            .unwrap();
        assert_eq!(row.len(), 32);
        assert_eq!(row, expected_row);
        assert!(matches!(
            huge_model.read_tensor_rows_range("huge", huge_rows, 1),
            Err(ModelError::GgufRowRangeOutOfBounds { .. })
        ));
    }
}
