//! Lazy GGUF metadata and positional payload access.
//!
//! A [`GgufLazySet`] opens all resolved GGUF shards, parses only each shard's
//! header/metadata/tensor directory (through the bounded header parser in
//! `bitinf_control::gguf`), validates tensor dtype/shape/byte geometry against the
//! actual shard length, and keeps the files open for positional reads. No tensor
//! payload is loaded while opening the set.
//!
//! Tensor metadata is indexed across all shards and exposed through
//! [`LazyGgufTensor`]: exact name, one-based shard index, shard path, absolute file
//! offset, payload byte length, dtype, row-major shape, raw GGML type id and raw
//! GGUF dimensions. Quantized types use the same dtype geometry as the eager
//! loader, so raw positional windows work for F32/F16/BF16 and all supported
//! quantized dtypes without dequantizing.
//!
//! Reads use [`GgufLazySet::read_tensor_range`] for bounded windows,
//! [`GgufLazySet::read_tensor_rows_range`] to read and dequantize only selected
//! contiguous rows, and [`GgufLazySet::read_tensor`] for a convenience full-tensor
//! copy. A window is checked against the tensor's byte length and the file is
//! seeked to the tensor's absolute offset plus the requested delta under a
//! short-lived mutex. Split shards are resolved by the caller (see
//! `crate::model::resolve_gguf_shards`) and each tensor is read from the shard
//! whose directory entry declared it.
//!
//! [`LazyGgufTensor`] exposes file-backed row geometry alongside dtype/GGML type,
//! shape and absolute file offset: `row_len` (contiguous elements per row),
//! `row_count` (product of the outer dimensions) and `row_bytes` (packed byte
//! stride per row). Quantized row geometry uses `DType::row_size`, so rows are
//! whole-block aligned and validated when the set is opened. Row-range reads
//! convert only the requested byte span through a transient `Tensor` and never
//! touch other rows.
//!
//! Qwen4 integration: use a metadata-only `Model` (constructed by
//! `Model::open_metadata`) for architecture/metadata/tensor-metadata checks and
//! call `Model::read_gguf_raw_range` for lazy raw windows, or hold a
//! [`GgufLazySet`] directly. The shallow model keeps correct tensor names, shapes
//! and dtypes without allocating payload tensors; it is intended for configuration
//! discovery and preflight before deciding which payload ranges to read.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bitinf_control::gguf::{GgufError, GgufFile};

use crate::model::tensor_alias_candidates;
use crate::tensors::{expected_bytes, shape_from_gguf_dims, DType, Tensor, TensorError};

/// One tensor directory entry resolved to a shard and absolute file offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyGgufTensor {
    pub name: String,
    /// One-based shard index.
    pub shard: usize,
    pub shard_path: PathBuf,
    /// Absolute byte offset in the shard file.
    pub file_offset: u64,
    /// Packed payload length in bytes.
    pub byte_len: u64,
    pub dtype: DType,
    /// Logical row-major shape (reverse of the GGUF dimension tuple).
    pub shape: Vec<usize>,
    /// Raw `ggml_type` id from the directory.
    pub ggml_type: u32,
    /// Raw GGUF dimensions in on-disk order.
    pub dims: Vec<u64>,
    /// Contiguous logical elements per row (the last shape dimension).
    pub row_len: usize,
    /// Number of contiguous rows (product of all outer dimensions).
    pub row_count: usize,
    /// Packed byte stride of one contiguous row.
    pub row_bytes: u64,
}

impl LazyGgufTensor {
    /// Number of logical elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One opened shard with its parsed header and file length.
#[derive(Debug, Clone, PartialEq)]
pub struct LazyGgufShard {
    /// One-based shard index.
    pub index: usize,
    pub path: PathBuf,
    pub file_size: u64,
    pub header: GgufFile,
}

/// Typed lazy-GGUF errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufLazyError {
    NoShards,
    Io {
        path: PathBuf,
        message: String,
    },
    Gguf {
        path: PathBuf,
        source: GgufError,
    },
    TensorMetadata {
        path: PathBuf,
        tensor: String,
        source: TensorError,
    },
    TruncatedTensor {
        path: PathBuf,
        shard: usize,
        tensor: String,
        file_offset: u64,
        byte_len: u64,
        file_size: u64,
    },
    DuplicateTensor {
        name: String,
        first_shard: usize,
        second_shard: usize,
    },
    MissingTensor {
        name: String,
    },
    RangeOutOfBounds {
        name: String,
        offset: u64,
        length: u64,
        available: u64,
    },
    RowRangeOutOfBounds {
        name: String,
        row_start: usize,
        row_count: usize,
        total_rows: usize,
    },
    Dequantize {
        name: String,
        source: TensorError,
    },
    SizeOverflow {
        path: PathBuf,
    },
}

impl fmt::Display for GgufLazyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoShards => write!(f, "no GGUF shards were supplied"),
            Self::Io { path, message } => write!(f, "lazy GGUF I/O error at {}: {message}", path.display()),
            Self::Gguf { path, source } => {
                write!(f, "failed to parse GGUF header {}: {source}", path.display())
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
            Self::TruncatedTensor {
                path,
                shard,
                tensor,
                file_offset,
                byte_len,
                file_size,
            } => write!(
                f,
                "tensor {tensor:?} in shard {shard} ({}) needs bytes [{file_offset}, +{byte_len}) but file size is {file_size}",
                path.display()
            ),
            Self::DuplicateTensor {
                name,
                first_shard,
                second_shard,
            } => write!(
                f,
                "tensor {name:?} occurs in shard {first_shard} and again in shard {second_shard}"
            ),
            Self::MissingTensor { name } => write!(f, "lazy GGUF tensor not found: {name}"),
            Self::RangeOutOfBounds {
                name,
                offset,
                length,
                available,
            } => write!(
                f,
                "lazy GGUF read for {name} out of bounds: offset {offset} length {length} available {available}"
            ),
            Self::RowRangeOutOfBounds {
                name,
                row_start,
                row_count,
                total_rows,
            } => write!(
                f,
                "lazy GGUF row range for {name} is out of bounds: row_start {row_start} row_count {row_count} total rows {total_rows}"
            ),
            Self::Dequantize { name, source } => {
                write!(f, "lazy GGUF row dequantization failed for {name}: {source}")
            }
            Self::SizeOverflow { path } => {
                write!(f, "lazy GGUF byte arithmetic overflow for {}", path.display())
            }
        }
    }
}

impl std::error::Error for GgufLazyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf { source, .. } => Some(source),
            Self::TensorMetadata { source, .. } | Self::Dequantize { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Lazily opened, fully indexed GGUF shard set.
#[derive(Debug)]
pub struct GgufLazySet {
    shards: Vec<LazyGgufShard>,
    files: Vec<Mutex<File>>,
    tensors: BTreeMap<String, LazyGgufTensor>,
    total_payload_bytes: u64,
}

impl PartialEq for GgufLazySet {
    fn eq(&self, other: &Self) -> bool {
        self.shards == other.shards
            && self.tensors == other.tensors
            && self.total_payload_bytes == other.total_payload_bytes
    }
}

impl GgufLazySet {
    /// Open every resolved shard in order, parse only headers/directories, and
    /// validate tensor geometry against actual file lengths.
    pub fn open<S: AsRef<Path>>(paths: &[S]) -> Result<Self, GgufLazyError> {
        if paths.is_empty() {
            return Err(GgufLazyError::NoShards);
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut tensors: BTreeMap<String, LazyGgufTensor> = BTreeMap::new();
        let mut total_payload_bytes = 0u64;
        for (index, path_ref) in paths.iter().enumerate() {
            let path = path_ref.as_ref().to_path_buf();
            let file = File::open(&path).map_err(|error| GgufLazyError::Io {
                path: path.clone(),
                message: error.to_string(),
            })?;
            let metadata = file.metadata().map_err(|error| GgufLazyError::Io {
                path: path.clone(),
                message: error.to_string(),
            })?;
            if !metadata.is_file() {
                return Err(GgufLazyError::Io {
                    path,
                    message: "GGUF shard is not a regular file".to_string(),
                });
            }
            let file_size = metadata.len();
            let header_file = file.try_clone().map_err(|error| GgufLazyError::Io {
                path: path.clone(),
                message: error.to_string(),
            })?;
            let header = GgufFile::from_reader(BufReader::new(header_file)).map_err(|source| {
                GgufLazyError::Gguf {
                    path: path.clone(),
                    source,
                }
            })?;
            let shard = index + 1;
            for info in &header.tensors {
                let dtype = DType::from_ggml_type(info.ggml_type).map_err(|source| {
                    GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source,
                    }
                })?;
                let shape = shape_from_gguf_dims(&info.dims).map_err(|source| {
                    GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source,
                    }
                })?;
                let byte_len_usize = expected_bytes(dtype, &shape).map_err(|source| {
                    GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source,
                    }
                })?;
                let row_len = *shape.last().ok_or_else(|| GgufLazyError::TensorMetadata {
                    path: path.clone(),
                    tensor: info.name.clone(),
                    source: TensorError::EmptyShape,
                })?;
                let row_bytes_usize =
                    dtype
                        .row_size(row_len)
                        .map_err(|source| GgufLazyError::TensorMetadata {
                            path: path.clone(),
                            tensor: info.name.clone(),
                            source,
                        })?;
                let row_count = shape[..shape.len() - 1]
                    .iter()
                    .try_fold(1usize, |total, &dim| total.checked_mul(dim))
                    .ok_or_else(|| GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source: TensorError::ShapeOverflow,
                    })?;
                let row_total_bytes = row_bytes_usize.checked_mul(row_count).ok_or_else(|| {
                    GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source: TensorError::ShapeOverflow,
                    }
                })?;
                if row_total_bytes != byte_len_usize {
                    return Err(GgufLazyError::TensorMetadata {
                        path: path.clone(),
                        tensor: info.name.clone(),
                        source: TensorError::DataLengthMismatch {
                            expected: byte_len_usize,
                            actual: row_total_bytes,
                        },
                    });
                }
                let row_bytes = u64::try_from(row_bytes_usize)
                    .map_err(|_| GgufLazyError::SizeOverflow { path: path.clone() })?;
                let byte_len = u64::try_from(byte_len_usize)
                    .map_err(|_| GgufLazyError::SizeOverflow { path: path.clone() })?;
                let file_offset = header
                    .data_offset
                    .checked_add(info.offset)
                    .ok_or_else(|| GgufLazyError::SizeOverflow { path: path.clone() })?;
                let end = file_offset
                    .checked_add(byte_len)
                    .ok_or_else(|| GgufLazyError::SizeOverflow { path: path.clone() })?;
                if end > file_size {
                    return Err(GgufLazyError::TruncatedTensor {
                        path,
                        shard,
                        tensor: info.name.clone(),
                        file_offset,
                        byte_len,
                        file_size,
                    });
                }
                if let Some(existing) = tensors.get(&info.name) {
                    return Err(GgufLazyError::DuplicateTensor {
                        name: info.name.clone(),
                        first_shard: existing.shard,
                        second_shard: shard,
                    });
                }
                total_payload_bytes = total_payload_bytes
                    .checked_add(byte_len)
                    .ok_or_else(|| GgufLazyError::SizeOverflow { path: path.clone() })?;
                tensors.insert(
                    info.name.clone(),
                    LazyGgufTensor {
                        name: info.name.clone(),
                        shard,
                        shard_path: path.clone(),
                        file_offset,
                        byte_len,
                        dtype,
                        shape,
                        ggml_type: info.ggml_type,
                        dims: info.dims.clone(),
                        row_len,
                        row_count,
                        row_bytes,
                    },
                );
            }
            shards.push(LazyGgufShard {
                index: shard,
                path,
                file_size,
                header,
            });
            files.push(Mutex::new(file));
        }
        Ok(Self {
            shards,
            files,
            tensors,
            total_payload_bytes,
        })
    }

    /// Primary shard header (shard 1).
    pub fn primary_header(&self) -> &GgufFile {
        &self.shards[0].header
    }

    /// All opened shards with their parsed headers.
    pub fn shards(&self) -> &[LazyGgufShard] {
        &self.shards
    }

    /// Tensor metadata for an exact name.
    pub fn tensor_exact(&self, name: &str) -> Option<&LazyGgufTensor> {
        self.tensors.get(name)
    }

    /// Tensor metadata for an exact name or a common Qwen/Llama alias.
    pub fn tensor(&self, name: &str) -> Option<&LazyGgufTensor> {
        for candidate in tensor_alias_candidates(name) {
            if let Some(tensor) = self.tensors.get(&candidate) {
                return Some(tensor);
            }
        }
        None
    }

    /// Tensor metadata in exact-name order.
    pub fn tensors(&self) -> impl Iterator<Item = &LazyGgufTensor> {
        self.tensors.values()
    }

    /// Exact tensor names in order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }

    /// Read a bounded raw byte window from the shard that owns `name`.
    pub fn read_tensor_range(
        &self,
        name: &str,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), GgufLazyError> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| GgufLazyError::MissingTensor {
                name: name.to_string(),
            })?;
        let length = out.len() as u64;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| GgufLazyError::SizeOverflow {
                path: tensor.shard_path.clone(),
            })?;
        if end > tensor.byte_len {
            return Err(GgufLazyError::RangeOutOfBounds {
                name: tensor.name.clone(),
                offset,
                length,
                available: tensor.byte_len,
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        let file = &self.files[tensor.shard - 1];
        let mut file = file.lock().map_err(|_| GgufLazyError::Io {
            path: tensor.shard_path.clone(),
            message: "lazy shard mutex is poisoned".to_string(),
        })?;
        let absolute =
            tensor
                .file_offset
                .checked_add(offset)
                .ok_or_else(|| GgufLazyError::SizeOverflow {
                    path: tensor.shard_path.clone(),
                })?;
        file.seek(SeekFrom::Start(absolute))
            .map_err(|error| GgufLazyError::Io {
                path: tensor.shard_path.clone(),
                message: error.to_string(),
            })?;
        file.read_exact(out).map_err(|error| GgufLazyError::Io {
            path: tensor.shard_path.clone(),
            message: error.to_string(),
        })
    }

    /// Read and dequantize only the requested contiguous rows of a tensor.
    ///
    /// `row_start` and `row_count` are in units of whole contiguous rows. For
    /// quantized dtypes the row geometry was validated at open time with
    /// [`DType::row_size`], so the byte offset of every requested row is aligned to
    /// the dtype's row byte stride. Only `row_count * row_bytes` bytes are read from
    /// the owning shard; the returned F32 values are in row-major order with
    /// `row_count * row_len` elements.
    pub fn read_tensor_rows_range(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<Vec<f32>, GgufLazyError> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| GgufLazyError::MissingTensor {
                name: name.to_string(),
            })?;
        let end_row =
            row_start
                .checked_add(row_count)
                .ok_or_else(|| GgufLazyError::SizeOverflow {
                    path: tensor.shard_path.clone(),
                })?;
        if end_row > tensor.row_count {
            return Err(GgufLazyError::RowRangeOutOfBounds {
                name: tensor.name.clone(),
                row_start,
                row_count,
                total_rows: tensor.row_count,
            });
        }
        if row_count == 0 {
            return Ok(Vec::new());
        }
        let row_start_u64 = u64::try_from(row_start).map_err(|_| GgufLazyError::SizeOverflow {
            path: tensor.shard_path.clone(),
        })?;
        let row_count_u64 = u64::try_from(row_count).map_err(|_| GgufLazyError::SizeOverflow {
            path: tensor.shard_path.clone(),
        })?;
        let byte_offset = row_start_u64.checked_mul(tensor.row_bytes).ok_or_else(|| {
            GgufLazyError::SizeOverflow {
                path: tensor.shard_path.clone(),
            }
        })?;
        let byte_length = row_count_u64.checked_mul(tensor.row_bytes).ok_or_else(|| {
            GgufLazyError::SizeOverflow {
                path: tensor.shard_path.clone(),
            }
        })?;
        let byte_length_usize =
            usize::try_from(byte_length).map_err(|_| GgufLazyError::SizeOverflow {
                path: tensor.shard_path.clone(),
            })?;
        let mut raw = vec![0u8; byte_length_usize];
        self.read_tensor_range(name, byte_offset, &mut raw)?;
        let row_tensor =
            Tensor::new(tensor.dtype, [row_count, tensor.row_len], raw).map_err(|source| {
                GgufLazyError::Dequantize {
                    name: tensor.name.clone(),
                    source,
                }
            })?;
        let values = row_tensor
            .dequantize_to_f32()
            .map_err(|source| GgufLazyError::Dequantize {
                name: tensor.name.clone(),
                source,
            })?
            .into_vec();
        Ok(values)
    }

    /// Read the complete raw payload of one tensor (convenience; prefer
    /// [`Self::read_tensor_range`] for large tensors).
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>, GgufLazyError> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| GgufLazyError::MissingTensor {
                name: name.to_string(),
            })?;
        let length = usize::try_from(tensor.byte_len).map_err(|_| GgufLazyError::SizeOverflow {
            path: tensor.shard_path.clone(),
        })?;
        let mut bytes = vec![0u8; length];
        self.read_tensor_range(name, 0, &mut bytes)?;
        Ok(bytes)
    }
}
