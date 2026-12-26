//! Bounded GGUF header and metadata parsing.
//!
//! Ported from the header-only behavior in Upstream's
//! `terminal/tools/gguf_reader.py`, `terminal/control/gguf_preflight.py`,
//! and `terminal/control/model_scan.py` (baseline `4f07a6b18`).
//! Only the header, the metadata key/value table, and the tensor directory are
//! parsed. Tensor payloads are never parsed, validated, or exposed.
//!
//! The reference readers differ on two points:
//!
//! * `gguf_preflight.inspect_metadata` and `GGUFFile` accept only GGUF v3,
//!   while `model_scan._read_gguf` accepts v2 and v3. This module accepts
//!   v2 and v3 and exposes [`GgufFile::version`]; a caller that needs the
//!   preflight's v3-only rule can require version 3.
//! * `GGUFFile` decodes strings with replacement characters while the
//!   preflight rejects invalid UTF-8. This module rejects invalid UTF-8,
//!   which keeps every parsed string valid for typed metadata helpers.
//!
//! Reads are bounded like [`gguf_preflight`]: at most
//! [`MAX_HEADER_BYTES`] header bytes, [`MAX_METADATA_KEYS`] metadata entries,
//! [`MAX_TENSORS`] tensor entries, [`MAX_STRING_BYTES`] per string,
//! [`MAX_ARRAY_ITEMS`] per array, and 1..=[`MAX_DIMS`] dimensions per tensor.
//! Metadata keys and tensor names are limited to [`MAX_NAME_BYTES`]. Nested
//! arrays are rejected, as they are by both reference readers.
//!
//! [`gguf_preflight`]: https://github.com/Niko1221/Upstream

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use serde_json::{Number, Value};

/// GGUF file magic (`"GGUF"` in little-endian order).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Lowest GGUF version accepted by this reader.
pub const MIN_SUPPORTED_VERSION: u32 = 2;
/// Highest GGUF version accepted by this reader.
pub const MAX_SUPPORTED_VERSION: u32 = 3;
/// GGUF's default tensor-data alignment.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Largest `general.alignment` value accepted (reference preflight bound).
pub const MAX_ALIGNMENT: u64 = 4096;
/// Most header bytes consumed from one file (`MAX_HEADER_BYTES`).
pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Most metadata entries accepted (`MAX_METADATA_KEYS`).
pub const MAX_METADATA_KEYS: u64 = 4096;
/// Most tensor entries accepted (`MAX_TENSORS`).
pub const MAX_TENSORS: u64 = 100_000;
/// Longest single GGUF string accepted (`MAX_STRING_BYTES`).
pub const MAX_STRING_BYTES: u64 = 1024 * 1024;
/// Most elements accepted in one metadata array (`MAX_ARRAY_ITEMS`).
pub const MAX_ARRAY_ITEMS: u64 = 500_000;
/// Most dimensions accepted in one tensor entry.
pub const MAX_DIMS: u32 = 8;
/// Longest metadata key or tensor name accepted, in bytes.
pub const MAX_NAME_BYTES: usize = 256;

/// Metadata value type ids defined by GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    /// The wire id of this type.
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// The name used by the GGUF format and its reference readers.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Uint8 => "u8",
            Self::Int8 => "i8",
            Self::Uint16 => "u16",
            Self::Int16 => "i16",
            Self::Uint32 => "u32",
            Self::Int32 => "i32",
            Self::Float32 => "f32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Array => "array",
            Self::Uint64 => "u64",
            Self::Int64 => "i64",
            Self::Float64 => "f64",
        }
    }
}

impl TryFrom<u32> for GgufValueType {
    type Error = u32;

    fn try_from(id: u32) -> Result<Self, Self::Error> {
        match id {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(other),
        }
    }
}

impl From<GgufValueType> for u32 {
    fn from(value: GgufValueType) -> Self {
        value.id()
    }
}

/// One homogeneous, non-nested GGUF metadata array.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufArray {
    Uint8(Vec<u8>),
    Int8(Vec<i8>),
    Uint16(Vec<u16>),
    Int16(Vec<i16>),
    Uint32(Vec<u32>),
    Int32(Vec<i32>),
    Float32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    Uint64(Vec<u64>),
    Int64(Vec<i64>),
    Float64(Vec<f64>),
}

impl GgufArray {
    /// The type of every element in this array.
    pub fn element_type(&self) -> GgufValueType {
        match self {
            Self::Uint8(_) => GgufValueType::Uint8,
            Self::Int8(_) => GgufValueType::Int8,
            Self::Uint16(_) => GgufValueType::Uint16,
            Self::Int16(_) => GgufValueType::Int16,
            Self::Uint32(_) => GgufValueType::Uint32,
            Self::Int32(_) => GgufValueType::Int32,
            Self::Float32(_) => GgufValueType::Float32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Uint64(_) => GgufValueType::Uint64,
            Self::Int64(_) => GgufValueType::Int64,
            Self::Float64(_) => GgufValueType::Float64,
        }
    }

    /// Number of elements in this array.
    pub fn len(&self) -> usize {
        match self {
            Self::Uint8(values) => values.len(),
            Self::Int8(values) => values.len(),
            Self::Uint16(values) => values.len(),
            Self::Int16(values) => values.len(),
            Self::Uint32(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Float32(values) => values.len(),
            Self::Bool(values) => values.len(),
            Self::String(values) => values.len(),
            Self::Uint64(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float64(values) => values.len(),
        }
    }

    /// Whether this array has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The elements when this is a string array, as used by tokenizer metadata.
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::String(values) => Some(values),
            _ => None,
        }
    }

    /// The elements as signed 64-bit integers for any GGUF integer array
    /// element type. Returns `None` for non-integer arrays or an unsigned
    /// value that does not fit in `i64`.
    pub fn as_i64s(&self) -> Option<Vec<i64>> {
        let values = match self {
            Self::Uint8(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Int8(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Uint16(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Int16(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Uint32(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Int32(values) => values.iter().map(|value| i64::from(*value)).collect(),
            Self::Uint64(values) => values
                .iter()
                .map(|value| i64::try_from(*value).ok())
                .collect::<Option<Vec<_>>>()?,
            Self::Int64(values) => values.clone(),
            _ => return None,
        };
        Some(values)
    }

    /// Convert this array to a JSON array. Non-finite floats become JSON null,
    /// as `serde_json` has no representation for them.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Uint8(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Int8(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Uint16(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Int16(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Uint32(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Int32(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Float32(values) => Value::Array(
                values
                    .iter()
                    .map(|value| float_json(f64::from(*value)))
                    .collect(),
            ),
            Self::Bool(values) => Value::Array(values.iter().copied().map(Value::Bool).collect()),
            Self::String(values) => {
                Value::Array(values.iter().cloned().map(Value::String).collect())
            }
            Self::Uint64(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Int64(values) => Value::Array(values.iter().copied().map(Value::from).collect()),
            Self::Float64(values) => {
                Value::Array(values.iter().map(|value| float_json(*value)).collect())
            }
        }
    }
}

/// One GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    /// The wire type of this value.
    pub fn value_type(&self) -> GgufValueType {
        match self {
            Self::Uint8(_) => GgufValueType::Uint8,
            Self::Int8(_) => GgufValueType::Int8,
            Self::Uint16(_) => GgufValueType::Uint16,
            Self::Int16(_) => GgufValueType::Int16,
            Self::Uint32(_) => GgufValueType::Uint32,
            Self::Int32(_) => GgufValueType::Int32,
            Self::Float32(_) => GgufValueType::Float32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array(_) => GgufValueType::Array,
            Self::Uint64(_) => GgufValueType::Uint64,
            Self::Int64(_) => GgufValueType::Int64,
            Self::Float64(_) => GgufValueType::Float64,
        }
    }

    /// The value as an unsigned integer, for any unsigned width or a
    /// non-negative signed value.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(value) => Some(u64::from(*value)),
            Self::Int8(value) => u64::try_from(*value).ok(),
            Self::Uint16(value) => Some(u64::from(*value)),
            Self::Int16(value) => u64::try_from(*value).ok(),
            Self::Uint32(value) => Some(u64::from(*value)),
            Self::Int32(value) => u64::try_from(*value).ok(),
            Self::Uint64(value) => Some(*value),
            Self::Int64(value) => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    /// The value as a signed integer, for any signed width or an unsigned
    /// value that fits in an `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Uint8(value) => Some(i64::from(*value)),
            Self::Int8(value) => Some(i64::from(*value)),
            Self::Uint16(value) => Some(i64::from(*value)),
            Self::Int16(value) => Some(i64::from(*value)),
            Self::Uint32(value) => Some(i64::from(*value)),
            Self::Int32(value) => Some(i64::from(*value)),
            Self::Uint64(value) => i64::try_from(*value).ok(),
            Self::Int64(value) => Some(*value),
            _ => None,
        }
    }

    /// The value as an `f64` when it is a float.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float32(value) => Some(f64::from(*value)),
            Self::Float64(value) => Some(*value),
            _ => None,
        }
    }

    /// The value as a boolean when it is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The value as a string slice when it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// The value as an array when it is an array.
    pub fn as_array(&self) -> Option<&GgufArray> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    /// Convert this value to JSON. Non-finite floats become JSON null.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Uint8(value) => Value::from(*value),
            Self::Int8(value) => Value::from(*value),
            Self::Uint16(value) => Value::from(*value),
            Self::Int16(value) => Value::from(*value),
            Self::Uint32(value) => Value::from(*value),
            Self::Int32(value) => Value::from(*value),
            Self::Float32(value) => float_json(f64::from(*value)),
            Self::Bool(value) => Value::Bool(*value),
            Self::String(value) => Value::String(value.clone()),
            Self::Array(value) => value.to_json(),
            Self::Uint64(value) => Value::from(*value),
            Self::Int64(value) => Value::from(*value),
            Self::Float64(value) => float_json(*value),
        }
    }
}

fn float_json(value: f64) -> Value {
    Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// A GGUF metadata table. The reference readers store metadata in a map with
/// the last occurrence of a duplicate key winning.
pub type MetadataMap = BTreeMap<String, GgufValue>;

/// The fixed-size GGUF header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    /// Tensor count reported by the header. Successful parsing produces this
    /// many [`TensorInfo`] entries.
    pub tensor_count: u64,
    /// Metadata entry count reported by the header. Duplicate keys collapse in
    /// [`GgufFile::metadata`], so the map may hold fewer entries.
    pub metadata_count: u64,
}

/// One GGUF tensor directory entry. No tensor payload bytes are represented.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    /// The raw `ggml_type` id. Unknown ids are preserved.
    pub ggml_type: u32,
    /// Offset of the tensor payload from [`GgufFile::data_offset`].
    pub offset: u64,
}

impl TensorInfo {
    /// The reference name for this `ggml_type`, or `None` for an id newer than
    /// the reference table.
    pub fn ggml_type_name(&self) -> Option<&'static str> {
        ggml_type_name(self.ggml_type)
    }

    /// The reference type name, falling back to `type{id}` like `GGUFFile`.
    pub fn ggml_type_label(&self) -> Cow<'static, str> {
        match self.ggml_type_name() {
            Some(name) => Cow::Borrowed(name),
            None => Cow::Owned(format!("type{}", self.ggml_type)),
        }
    }

    /// Product of the tensor dimensions, or `None` if it overflows `u64`.
    pub fn elements(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |total, dim| total.checked_mul(*dim))
    }
}

/// The `ggml_type` names known to the reference reader. Ids 143..=149 are the
/// Agention fork's trellis types; 42 is `Q2_0`.
pub fn ggml_type_name(id: u32) -> Option<&'static str> {
    Some(match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        4 => "Q4_2",
        5 => "Q4_3",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        31 => "Q4_0_4_4",
        32 => "Q4_0_4_8",
        33 => "Q4_0_8_8",
        34 => "TQ1_0",
        35 => "TQ2_0",
        36 => "IQ4_NL_4_4",
        37 => "IQ4_NL_4_8",
        38 => "IQ4_NL_8_8",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q4_0_8_8",
        42 => "Q2_0",
        43 => "F8_E4M3",
        143 => "PTQ1_0",
        144 => "TQ2_T",
        145 => "TQK6",
        146 => "TQK7",
        147 => "TQP5",
        148 => "TQP6",
        149 => "TQP7",
        _ => return None,
    })
}

/// A parsed GGUF header, metadata table, and tensor directory.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub header: GgufHeader,
    pub metadata: MetadataMap,
    pub tensors: Vec<TensorInfo>,
    /// Tensor-data alignment from `general.alignment`, or 32 when absent.
    pub alignment: u64,
    /// Header bytes consumed through the last tensor-directory entry.
    pub header_bytes: u64,
    /// Aligned start of the tensor-data section.
    pub data_offset: u64,
}

impl GgufFile {
    /// Parse a complete in-memory GGUF image, reading only its header region.
    pub fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        Self::from_reader(bytes)
    }

    /// Alias for [`GgufFile::parse`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GgufError> {
        Self::parse(bytes)
    }

    /// Parse only the header region from a reader. The reader is buffered
    /// (which may read ahead into the payload), and parsing stops after the
    /// tensor directory.
    pub fn from_reader<R: Read>(reader: R) -> Result<Self, GgufError> {
        let mut reader = HeaderReader::new(BufReader::new(reader));
        Self::read(&mut reader)
    }

    /// Open a GGUF file and parse its header region without reading payloads.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let file =
            File::open(path).map_err(|err| GgufError::Io(format!("{}: {err}", path.display())))?;
        Self::from_reader(file)
    }

    fn read<R: Read>(reader: &mut HeaderReader<R>) -> Result<Self, GgufError> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::NotGguf { found: magic });
        }

        let version = reader.read_u32()?;
        let tensor_count = reader.read_u64()?;
        let metadata_count = reader.read_u64()?;
        if !(MIN_SUPPORTED_VERSION..=MAX_SUPPORTED_VERSION).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        if metadata_count > MAX_METADATA_KEYS {
            return Err(GgufError::TooManyMetadataEntries(metadata_count));
        }
        if tensor_count > MAX_TENSORS {
            return Err(GgufError::TooManyTensors(tensor_count));
        }

        let mut metadata = MetadataMap::new();
        for _ in 0..metadata_count {
            let key = reader.read_metadata_key()?;
            let kind_id = reader.read_u32()?;
            let kind = GgufValueType::try_from(kind_id)
                .map_err(|_| GgufError::UnsupportedValueType(kind_id))?;
            let value = reader.read_value(kind)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = reader.read_tensor_name()?;
            let dims_count = reader.read_u32()?;
            if dims_count == 0 || dims_count > MAX_DIMS {
                return Err(GgufError::InvalidTensorDimensions(dims_count));
            }
            let mut dims = Vec::with_capacity(dims_count as usize);
            for _ in 0..dims_count {
                dims.push(reader.read_u64()?);
            }
            let ggml_type = reader.read_u32()?;
            let offset = reader.read_u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(GgufValue::Uint32(value)) => u64::from(*value),
            Some(GgufValue::Uint64(value)) => *value,
            Some(_) => return Err(GgufError::InvalidAlignment),
        };
        if alignment == 0 || alignment > MAX_ALIGNMENT || !alignment.is_power_of_two() {
            return Err(GgufError::InvalidAlignment);
        }

        let header_bytes = reader.offset;
        let data_offset = header_bytes
            .checked_add(alignment - 1)
            .map(|value| value / alignment * alignment)
            .ok_or(GgufError::HeaderTooLarge)?;

        Ok(Self {
            header: GgufHeader {
                version,
                tensor_count,
                metadata_count,
            },
            metadata,
            tensors,
            alignment,
            header_bytes,
            data_offset,
        })
    }

    /// The parsed GGUF version (2 or 3).
    pub fn version(&self) -> u32 {
        self.header.version
    }

    /// Tensor count reported by the header.
    pub fn tensor_count(&self) -> u64 {
        self.header.tensor_count
    }

    /// Metadata entry count reported by the header.
    pub fn metadata_count(&self) -> u64 {
        self.header.metadata_count
    }

    /// Look up one raw metadata value.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Look up a string metadata value.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// Look up an unsigned integer metadata value.
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    /// Look up a signed integer metadata value.
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.get(key)?.as_i64()
    }

    /// Look up a floating-point metadata value.
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    /// Look up a boolean metadata value.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// Look up an array metadata value.
    pub fn get_array(&self, key: &str) -> Option<&GgufArray> {
        self.get(key)?.as_array()
    }

    /// Look up a string-array metadata value, such as a tokenizer vocabulary.
    pub fn get_strings(&self, key: &str) -> Option<&[String]> {
        self.get_array(key)?.as_strings()
    }

    /// `general.architecture`, the model architecture identifier.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// The model display name: non-empty `general.name`, then
    /// `general.basename` (the reference `model_scan` fallback).
    pub fn name(&self) -> Option<&str> {
        self.get_str("general.name")
            .filter(|name| !name.is_empty())
            .or_else(|| {
                self.get_str("general.basename")
                    .filter(|name| !name.is_empty())
            })
    }

    /// `general.basename` without the display-name fallback.
    pub fn basename(&self) -> Option<&str> {
        self.get_str("general.basename")
    }

    /// `tokenizer.ggml.model`, for example `"gpt2"` for byte-level BPE.
    pub fn tokenizer_model(&self) -> Option<&str> {
        self.get_str("tokenizer.ggml.model")
    }

    /// `tokenizer.ggml.pre`, the pre-tokenizer rule name.
    pub fn tokenizer_pre(&self) -> Option<&str> {
        self.get_str("tokenizer.ggml.pre")
    }

    /// `tokenizer.ggml.tokens`, the token strings indexed by token id.
    pub fn tokens(&self) -> Option<&[String]> {
        self.get_strings("tokenizer.ggml.tokens")
    }

    /// Alias for [`GgufFile::tokens`] used in tokenizer terminology.
    pub fn vocab(&self) -> Option<&[String]> {
        self.tokens()
    }

    /// `tokenizer.ggml.merges`, the BPE merge rules in order.
    pub fn merges(&self) -> Option<&[String]> {
        self.get_strings("tokenizer.ggml.merges")
    }

    /// `tokenizer.ggml.token_type`, integer token types in id order.
    ///
    /// `None` means the key is absent or is not an integer array; callers
    /// that need to distinguish a malformed value can inspect
    /// [`GgufFile::get_array`] directly.
    pub fn token_types(&self) -> Option<Vec<i64>> {
        self.get_array("tokenizer.ggml.token_type")?.as_i64s()
    }

    /// `tokenizer.chat_template`, the model's Jinja chat template, when it
    /// carries one. An empty template string is treated as absent, matching
    /// Upstream's GGUF tokenizer extraction.
    pub fn chat_template(&self) -> Option<&str> {
        self.get_str("tokenizer.chat_template")
            .filter(|template| !template.is_empty())
    }

    /// `clip.projector_type` for a multimodal projector file.
    pub fn projector_type(&self) -> Option<&str> {
        self.get_str("clip.projector_type")
    }

    /// `general.file_type`, the quantization/file-type selector.
    pub fn file_type(&self) -> Option<u64> {
        self.get_u64("general.file_type")
    }

    /// All metadata as JSON, preserving wire values. Non-finite floats become
    /// JSON null.
    pub fn metadata_json(&self) -> Value {
        Value::Object(
            self.metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.to_json()))
                .collect(),
        )
    }
}

/// A safe, typed failure while reading the GGUF header region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    /// An operating-system read or open failed.
    Io(String),
    /// The first four bytes are not the GGUF magic.
    NotGguf { found: [u8; 4] },
    /// The header version is not 2 or 3.
    UnsupportedVersion(u32),
    /// A required header read ended before its declared byte count.
    Truncated { offset: u64, needed: u64 },
    /// The header region would consume more than [`MAX_HEADER_BYTES`].
    HeaderTooLarge,
    /// The header's tensor count exceeds [`MAX_TENSORS`].
    TooManyTensors(u64),
    /// The header's metadata count exceeds [`MAX_METADATA_KEYS`].
    TooManyMetadataEntries(u64),
    /// A metadata string's declared length exceeds [`MAX_STRING_BYTES`].
    StringTooLarge(u64),
    /// A metadata array's declared element count exceeds [`MAX_ARRAY_ITEMS`].
    ArrayTooLarge(u64),
    /// A key, tensor name, or metadata string is not valid UTF-8.
    InvalidUtf8 { offset: u64 },
    /// A metadata value type id is not one of GGUF's 0..=12.
    UnsupportedValueType(u32),
    /// An array element type is unknown or is itself an array.
    UnsupportedArrayType(u32),
    /// A tensor entry's dimension count is zero or greater than [`MAX_DIMS`].
    InvalidTensorDimensions(u32),
    /// A metadata key or tensor name exceeds [`MAX_NAME_BYTES`].
    NameTooLong { what: &'static str, length: usize },
    /// A tensor entry has an empty name.
    EmptyTensorName,
    /// `general.alignment` is not an unsigned power of two in 1..=4096.
    InvalidAlignment,
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(f, "GGUF I/O error: {message}"),
            Self::NotGguf { found } => {
                write!(f, "file does not begin with a GGUF header: {found:02x?}")
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                "unsupported GGUF version {version}; supported versions are {MIN_SUPPORTED_VERSION} and {MAX_SUPPORTED_VERSION}"
            ),
            Self::Truncated { offset, needed } => write!(
                f,
                "GGUF metadata is truncated at offset {offset}: {needed} more bytes needed"
            ),
            Self::HeaderTooLarge => {
                f.write_str("GGUF metadata exceeds the bounded inspection limit")
            }
            Self::TooManyTensors(count) => write!(
                f,
                "GGUF tensor count {count} exceeds the inspection limit of {MAX_TENSORS}"
            ),
            Self::TooManyMetadataEntries(count) => write!(
                f,
                "GGUF metadata count {count} exceeds the inspection limit of {MAX_METADATA_KEYS}"
            ),
            Self::StringTooLarge(length) => write!(
                f,
                "GGUF metadata string is too large to inspect ({length} bytes; limit {MAX_STRING_BYTES})"
            ),
            Self::ArrayTooLarge(count) => write!(
                f,
                "GGUF metadata array exceeds the inspection limit ({count} items; limit {MAX_ARRAY_ITEMS})"
            ),
            Self::InvalidUtf8 { offset } => {
                write!(f, "GGUF metadata has invalid UTF-8 at offset {offset}")
            }
            Self::UnsupportedValueType(kind) => {
                write!(f, "GGUF metadata has an unsupported value type {kind}")
            }
            Self::UnsupportedArrayType(kind) => {
                write!(f, "GGUF metadata has an unsupported array type {kind}")
            }
            Self::InvalidTensorDimensions(count) => write!(
                f,
                "GGUF tensor dimension count {count} is invalid (expected 1..={MAX_DIMS})"
            ),
            Self::NameTooLong { what, length } => write!(
                f,
                "GGUF {what} is too long ({length} bytes; limit {MAX_NAME_BYTES})"
            ),
            Self::EmptyTensorName => f.write_str("GGUF tensor name is empty"),
            Self::InvalidAlignment => f.write_str(
                "GGUF tensor alignment is invalid (general.alignment must be a power of two in 1..=4096)",
            ),
        }
    }
}

impl std::error::Error for GgufError {}

struct HeaderReader<R> {
    inner: R,
    offset: u64,
}

impl<R: Read> HeaderReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, offset: 0 }
    }

    fn checked_end(&self, length: u64) -> Result<u64, GgufError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or(GgufError::HeaderTooLarge)?;
        if end > MAX_HEADER_BYTES {
            return Err(GgufError::HeaderTooLarge);
        }
        Ok(end)
    }

    fn read_exact(&mut self, bytes: &mut [u8]) -> Result<(), GgufError> {
        let length = bytes.len() as u64;
        let end = self.checked_end(length)?;
        self.inner.read_exact(bytes).map_err(|err| {
            if err.kind() == io::ErrorKind::UnexpectedEof {
                GgufError::Truncated {
                    offset: self.offset,
                    needed: length,
                }
            } else {
                GgufError::Io(err.to_string())
            }
        })?;
        self.offset = end;
        Ok(())
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut bytes = [0u8; N];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let length = self.read_u64()?;
        if length > MAX_STRING_BYTES {
            return Err(GgufError::StringTooLarge(length));
        }
        let length = usize::try_from(length).map_err(|_| GgufError::StringTooLarge(length))?;
        let content_offset = self.offset;
        let mut bytes = vec![0u8; length];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 {
            offset: content_offset,
        })
    }

    fn read_metadata_key(&mut self) -> Result<String, GgufError> {
        let key = self.read_string()?;
        if key.len() > MAX_NAME_BYTES {
            return Err(GgufError::NameTooLong {
                what: "metadata key",
                length: key.len(),
            });
        }
        Ok(key)
    }

    fn read_tensor_name(&mut self) -> Result<String, GgufError> {
        let name = self.read_string()?;
        if name.is_empty() {
            return Err(GgufError::EmptyTensorName);
        }
        if name.len() > MAX_NAME_BYTES {
            return Err(GgufError::NameTooLong {
                what: "tensor name",
                length: name.len(),
            });
        }
        Ok(name)
    }

    fn read_value(&mut self, kind: GgufValueType) -> Result<GgufValue, GgufError> {
        match kind {
            GgufValueType::Uint8 => Ok(GgufValue::Uint8(self.read_u8()?)),
            GgufValueType::Int8 => Ok(GgufValue::Int8(self.read_u8()? as i8)),
            GgufValueType::Uint16 => Ok(GgufValue::Uint16(self.read_u16()?)),
            GgufValueType::Int16 => Ok(GgufValue::Int16(self.read_u16()? as i16)),
            GgufValueType::Uint32 => Ok(GgufValue::Uint32(self.read_u32()?)),
            GgufValueType::Int32 => Ok(GgufValue::Int32(self.read_u32()? as i32)),
            GgufValueType::Float32 => Ok(GgufValue::Float32(f32::from_le_bytes(
                self.read_bytes::<4>()?,
            ))),
            GgufValueType::Bool => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            GgufValueType::String => Ok(GgufValue::String(self.read_string()?)),
            GgufValueType::Array => Ok(GgufValue::Array(self.read_array()?)),
            GgufValueType::Uint64 => Ok(GgufValue::Uint64(self.read_u64()?)),
            GgufValueType::Int64 => Ok(GgufValue::Int64(self.read_u64()? as i64)),
            GgufValueType::Float64 => Ok(GgufValue::Float64(f64::from_le_bytes(
                self.read_bytes::<8>()?,
            ))),
        }
    }

    fn read_array(&mut self) -> Result<GgufArray, GgufError> {
        let element_type_id = self.read_u32()?;
        let element_type = GgufValueType::try_from(element_type_id)
            .map_err(|_| GgufError::UnsupportedArrayType(element_type_id))?;
        if element_type == GgufValueType::Array {
            return Err(GgufError::UnsupportedArrayType(element_type_id));
        }
        let count = self.read_u64()?;
        if count > MAX_ARRAY_ITEMS {
            return Err(GgufError::ArrayTooLarge(count));
        }
        let count = usize::try_from(count).map_err(|_| GgufError::ArrayTooLarge(count))?;

        match element_type {
            GgufValueType::Uint8 => Ok(GgufArray::Uint8(
                self.read_fixed_array(count, |bytes: [u8; 1]| bytes[0])?,
            )),
            GgufValueType::Int8 => Ok(GgufArray::Int8(
                self.read_fixed_array(count, |bytes: [u8; 1]| bytes[0] as i8)?,
            )),
            GgufValueType::Uint16 => Ok(GgufArray::Uint16(
                self.read_fixed_array(count, u16::from_le_bytes)?,
            )),
            GgufValueType::Int16 => Ok(GgufArray::Int16(
                self.read_fixed_array(count, |bytes: [u8; 2]| i16::from_le_bytes(bytes))?,
            )),
            GgufValueType::Uint32 => Ok(GgufArray::Uint32(
                self.read_fixed_array(count, u32::from_le_bytes)?,
            )),
            GgufValueType::Int32 => Ok(GgufArray::Int32(
                self.read_fixed_array(count, |bytes: [u8; 4]| i32::from_le_bytes(bytes))?,
            )),
            GgufValueType::Float32 => Ok(GgufArray::Float32(
                self.read_fixed_array(count, f32::from_le_bytes)?,
            )),
            GgufValueType::Bool => Ok(GgufArray::Bool(
                self.read_fixed_array(count, |bytes: [u8; 1]| bytes[0] != 0)?,
            )),
            GgufValueType::String => {
                let mut values = Vec::with_capacity(count);
                for _ in 0..count {
                    values.push(self.read_string()?);
                }
                Ok(GgufArray::String(values))
            }
            GgufValueType::Uint64 => Ok(GgufArray::Uint64(
                self.read_fixed_array(count, u64::from_le_bytes)?,
            )),
            GgufValueType::Int64 => Ok(GgufArray::Int64(
                self.read_fixed_array(count, |bytes: [u8; 8]| i64::from_le_bytes(bytes))?,
            )),
            GgufValueType::Float64 => Ok(GgufArray::Float64(
                self.read_fixed_array(count, f64::from_le_bytes)?,
            )),
            GgufValueType::Array => Err(GgufError::UnsupportedArrayType(element_type_id)),
        }
    }

    fn read_fixed_array<T, const N: usize>(
        &mut self,
        count: usize,
        decode: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<T>, GgufError> {
        let byte_count = count.checked_mul(N).ok_or(GgufError::HeaderTooLarge)?;
        let byte_count_u64 = u64::try_from(byte_count).map_err(|_| GgufError::HeaderTooLarge)?;
        self.checked_end(byte_count_u64)?;
        let mut bytes = vec![0u8; byte_count];
        self.read_exact(&mut bytes)?;
        let mut values = Vec::with_capacity(count);
        let (chunks, _) = bytes.as_chunks::<N>();
        for item in chunks {
            values.push(decode(*item));
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Independent test-side GGUF encoder. Type ids are written literally here
    /// rather than derived from the parser's enum, so the fixtures exercise the
    /// wire format.
    enum Val<'a> {
        U8(u8),
        I8(i8),
        U16(u16),
        I16(i16),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(&'a str),
        U64(u64),
        I64(i64),
        F64(f64),
        ArrU8(&'a [u8]),
        ArrI8(&'a [i8]),
        ArrU16(&'a [u16]),
        ArrI16(&'a [i16]),
        ArrU32(&'a [u32]),
        ArrI32(&'a [i32]),
        ArrF32(&'a [f32]),
        ArrBool(&'a [bool]),
        ArrStr(&'a [&'a str]),
        ArrU64(&'a [u64]),
        ArrI64(&'a [i64]),
        ArrF64(&'a [f64]),
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_array_header(bytes: &mut Vec<u8>, element_type: u32, count: usize) {
        bytes.extend_from_slice(&element_type.to_le_bytes());
        bytes.extend_from_slice(&(count as u64).to_le_bytes());
    }

    impl Val<'_> {
        fn write(&self, bytes: &mut Vec<u8>) {
            match self {
                Self::U8(value) => {
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    bytes.push(*value);
                }
                Self::I8(value) => {
                    bytes.extend_from_slice(&1u32.to_le_bytes());
                    bytes.push(*value as u8);
                }
                Self::U16(value) => {
                    bytes.extend_from_slice(&2u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::I16(value) => {
                    bytes.extend_from_slice(&3u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::U32(value) => {
                    bytes.extend_from_slice(&4u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::I32(value) => {
                    bytes.extend_from_slice(&5u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::F32(value) => {
                    bytes.extend_from_slice(&6u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::Bool(value) => {
                    bytes.extend_from_slice(&7u32.to_le_bytes());
                    bytes.push(u8::from(*value));
                }
                Self::Str(value) => {
                    bytes.extend_from_slice(&8u32.to_le_bytes());
                    push_string(bytes, value);
                }
                Self::U64(value) => {
                    bytes.extend_from_slice(&10u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::I64(value) => {
                    bytes.extend_from_slice(&11u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::F64(value) => {
                    bytes.extend_from_slice(&12u32.to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::ArrU8(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 0, values.len());
                    bytes.extend_from_slice(values);
                }
                Self::ArrI8(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 1, values.len());
                    bytes.extend(values.iter().map(|value| *value as u8));
                }
                Self::ArrU16(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 2, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrI16(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 3, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrU32(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 4, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrI32(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 5, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrF32(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 6, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrBool(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 7, values.len());
                    bytes.extend(values.iter().map(|value| u8::from(*value)));
                }
                Self::ArrStr(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 8, values.len());
                    for value in values.iter() {
                        push_string(bytes, value);
                    }
                }
                Self::ArrU64(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 10, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrI64(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 11, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Self::ArrF64(values) => {
                    bytes.extend_from_slice(&9u32.to_le_bytes());
                    push_array_header(bytes, 12, values.len());
                    for value in values.iter() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
    }

    struct Builder {
        bytes: Vec<u8>,
        metadata_count: u64,
        tensor_count: u64,
    }

    impl Builder {
        fn new(version: u32) -> Self {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&version.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            Self {
                bytes,
                metadata_count: 0,
                tensor_count: 0,
            }
        }

        fn meta(&mut self, key: &str, value: Val<'_>) -> &mut Self {
            push_string(&mut self.bytes, key);
            value.write(&mut self.bytes);
            self.metadata_count += 1;
            self
        }

        fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, offset: u64) -> &mut Self {
            push_string(&mut self.bytes, name);
            self.bytes
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                self.bytes.extend_from_slice(&dim.to_le_bytes());
            }
            self.bytes.extend_from_slice(&ggml_type.to_le_bytes());
            self.bytes.extend_from_slice(&offset.to_le_bytes());
            self.tensor_count += 1;
            self
        }

        fn finish(mut self) -> Vec<u8> {
            self.bytes[8..16].copy_from_slice(&self.tensor_count.to_le_bytes());
            self.bytes[16..24].copy_from_slice(&self.metadata_count.to_le_bytes());
            self.bytes
        }
    }

    fn tokenizer_fixture() -> Vec<u8> {
        let mut builder = Builder::new(3);
        builder
            .meta("general.architecture", Val::Str("qwen3moe"))
            .meta("general.name", Val::Str("Test Model"))
            .meta("tokenizer.ggml.model", Val::Str("gpt2"))
            .meta("tokenizer.ggml.pre", Val::Str("qwen35"))
            .meta(
                "tokenizer.ggml.tokens",
                Val::ArrStr(&["<unk>", "hello", "Ġworld"]),
            )
            .meta("tokenizer.ggml.merges", Val::ArrStr(&["h e", "l l", "Ġ w"]))
            .meta("tokenizer.ggml.token_type", Val::ArrI32(&[2, 1, 1]))
            .meta("general.file_type", Val::U32(15))
            .meta("general.alignment", Val::U32(64))
            .tensor("blk.0.attn_q.weight", &[64, 32], 42, 0)
            .tensor("output_norm.weight", &[64], 0, 64 * 32);
        builder.finish()
    }

    #[test]
    fn parses_header_metadata_and_tensors() {
        let bytes = tokenizer_fixture();
        let file = GgufFile::parse(&bytes).expect("tokenizer fixture parses");

        assert_eq!(file.version(), 3);
        assert_eq!(file.tensor_count(), 2);
        assert_eq!(file.metadata_count(), 9);
        assert_eq!(file.alignment, 64);
        assert_eq!(file.header_bytes as usize, bytes.len());
        assert_eq!(file.data_offset, 640);
        assert_eq!(file.metadata.len(), 9);

        assert_eq!(file.architecture(), Some("qwen3moe"));
        assert_eq!(file.name(), Some("Test Model"));
        assert_eq!(file.tokenizer_model(), Some("gpt2"));
        assert_eq!(file.tokenizer_pre(), Some("qwen35"));
        assert_eq!(
            file.vocab().expect("tokens present"),
            ["<unk>", "hello", "Ġworld"]
        );
        assert_eq!(file.tokens(), file.vocab());
        assert_eq!(
            file.merges().expect("merges present"),
            ["h e", "l l", "Ġ w"]
        );
        assert_eq!(file.file_type(), Some(15));
        assert_eq!(
            file.get_array("tokenizer.ggml.token_type"),
            Some(&GgufArray::Int32(vec![2, 1, 1]))
        );

        assert_eq!(
            file.tensors[0],
            TensorInfo {
                name: "blk.0.attn_q.weight".to_owned(),
                dims: vec![64, 32],
                ggml_type: 42,
                offset: 0,
            }
        );
        assert_eq!(file.tensors[0].ggml_type_name(), Some("Q2_0"));
        assert_eq!(file.tensors[0].ggml_type_label(), "Q2_0");
        assert_eq!(file.tensors[0].elements(), Some(2048));
        assert_eq!(file.tensors[1].name, "output_norm.weight");
        assert_eq!(file.tensors[1].dims, vec![64]);
        assert_eq!(file.tensors[1].ggml_type_name(), Some("F32"));
        assert_eq!(file.tensors[1].offset, 2048);

        assert_eq!(file.get_str("general.name"), Some("Test Model"));
        assert_eq!(file.get_u64("general.file_type"), Some(15));
        assert_eq!(file.get_i64("general.file_type"), Some(15));
        assert_eq!(file.get("missing"), None);
        assert_eq!(
            file.get_strings("tokenizer.ggml.merges")
                .map(<[String]>::len),
            Some(3)
        );
    }

    #[test]
    fn parses_every_scalar_metadata_type() {
        let mut builder = Builder::new(3);
        builder
            .meta("u8", Val::U8(255))
            .meta("i8", Val::I8(-8))
            .meta("u16", Val::U16(65_535))
            .meta("i16", Val::I16(-1_234))
            .meta("u32", Val::U32(4_000_000_000))
            .meta("i32", Val::I32(-123_456_789))
            .meta("f32", Val::F32(1.5))
            .meta("bool", Val::Bool(true))
            .meta("string", Val::Str("hello"))
            .meta("u64", Val::U64(18_000_000_000_000_000_000))
            .meta("i64", Val::I64(-9_000_000_000_000_000_000))
            .meta("f64", Val::F64(2.25));
        let file = GgufFile::parse(&builder.finish()).expect("scalar metadata parses");

        assert_eq!(file.get("u8"), Some(&GgufValue::Uint8(255)));
        assert_eq!(file.get("i8"), Some(&GgufValue::Int8(-8)));
        assert_eq!(file.get("u16"), Some(&GgufValue::Uint16(65_535)));
        assert_eq!(file.get("i16"), Some(&GgufValue::Int16(-1_234)));
        assert_eq!(file.get("u32"), Some(&GgufValue::Uint32(4_000_000_000)));
        assert_eq!(file.get("i32"), Some(&GgufValue::Int32(-123_456_789)));
        assert_eq!(file.get("f32"), Some(&GgufValue::Float32(1.5)));
        assert_eq!(file.get("bool"), Some(&GgufValue::Bool(true)));
        assert_eq!(
            file.get("string"),
            Some(&GgufValue::String("hello".to_owned()))
        );
        assert_eq!(
            file.get("u64"),
            Some(&GgufValue::Uint64(18_000_000_000_000_000_000))
        );
        assert_eq!(
            file.get("i64"),
            Some(&GgufValue::Int64(-9_000_000_000_000_000_000))
        );
        assert_eq!(file.get("f64"), Some(&GgufValue::Float64(2.25)));

        assert_eq!(file.get_u64("u8"), Some(255));
        assert_eq!(file.get_u64("i8"), None);
        assert_eq!(file.get_i64("u64"), None);
        assert_eq!(file.get_i64("i64"), Some(-9_000_000_000_000_000_000));
        assert_eq!(file.get_f64("f32"), Some(1.5));
        assert_eq!(file.get_bool("bool"), Some(true));

        assert_eq!(file.metadata_json()["string"], json!("hello"));
        assert_eq!(file.metadata_json()["f32"], json!(1.5));
        assert_eq!(file.metadata_json()["bool"], json!(true));
    }

    #[test]
    fn parses_every_array_element_type() {
        let mut builder = Builder::new(3);
        builder
            .meta("au8", Val::ArrU8(&[0, 255]))
            .meta("ai8", Val::ArrI8(&[-128, 127]))
            .meta("au16", Val::ArrU16(&[0, 65_535]))
            .meta("ai16", Val::ArrI16(&[-32_768, 32_767]))
            .meta("au32", Val::ArrU32(&[0, 4_000_000_000]))
            .meta("ai32", Val::ArrI32(&[-2_147_483_648, 2_147_483_647]))
            .meta("af32", Val::ArrF32(&[-1.5, 2.5]))
            .meta("abool", Val::ArrBool(&[false, true]))
            .meta("astr", Val::ArrStr(&["a", "Ġb"]))
            .meta("au64", Val::ArrU64(&[0, 18_000_000_000_000_000_000]))
            .meta("ai64", Val::ArrI64(&[-9_000_000_000_000_000_000, 1]))
            .meta("af64", Val::ArrF64(&[-0.25, 3.75]));
        let file = GgufFile::parse(&builder.finish()).expect("array metadata parses");

        assert_eq!(
            file.get("au8"),
            Some(&GgufValue::Array(GgufArray::Uint8(vec![0, 255])))
        );
        assert_eq!(
            file.get("ai8"),
            Some(&GgufValue::Array(GgufArray::Int8(vec![-128, 127])))
        );
        assert_eq!(
            file.get("au16"),
            Some(&GgufValue::Array(GgufArray::Uint16(vec![0, 65_535])))
        );
        assert_eq!(
            file.get("ai16"),
            Some(&GgufValue::Array(GgufArray::Int16(vec![-32_768, 32_767])))
        );
        assert_eq!(
            file.get("au32"),
            Some(&GgufValue::Array(GgufArray::Uint32(vec![0, 4_000_000_000])))
        );
        assert_eq!(
            file.get("ai32"),
            Some(&GgufValue::Array(GgufArray::Int32(vec![
                -2_147_483_648,
                2_147_483_647
            ])))
        );
        assert_eq!(
            file.get("af32"),
            Some(&GgufValue::Array(GgufArray::Float32(vec![-1.5, 2.5])))
        );
        assert_eq!(
            file.get("abool"),
            Some(&GgufValue::Array(GgufArray::Bool(vec![false, true])))
        );
        assert_eq!(
            file.get("astr"),
            Some(&GgufValue::Array(GgufArray::String(vec![
                "a".to_owned(),
                "Ġb".to_owned()
            ])))
        );
        assert_eq!(
            file.get("au64"),
            Some(&GgufValue::Array(GgufArray::Uint64(vec![
                0,
                18_000_000_000_000_000_000
            ])))
        );
        assert_eq!(
            file.get("ai64"),
            Some(&GgufValue::Array(GgufArray::Int64(vec![
                -9_000_000_000_000_000_000,
                1
            ])))
        );
        assert_eq!(
            file.get("af64"),
            Some(&GgufValue::Array(GgufArray::Float64(vec![-0.25, 3.75])))
        );

        let strings = file.get_strings("astr").expect("string array");
        assert_eq!(strings, ["a", "Ġb"]);
        let array = file.get_array("astr").expect("array");
        assert_eq!(array.element_type(), GgufValueType::String);
        assert_eq!(array.len(), 2);
        assert!(!array.is_empty());
        assert_eq!(array.as_strings(), Some(strings));
        assert_eq!(array.to_json(), json!(["a", "Ġb"]));
        assert_eq!(file.get_u64("astr"), None);
    }

    #[test]
    fn name_falls_back_to_basename() {
        let mut builder = Builder::new(3);
        builder
            .meta("general.basename", Val::Str("Base Name"))
            .meta("general.name", Val::Str(""));
        let file = GgufFile::parse(&builder.finish()).expect("fixture parses");

        assert_eq!(file.name(), Some("Base Name"));
        assert_eq!(file.basename(), Some("Base Name"));
        assert_eq!(file.architecture(), None);
        assert_eq!(file.tokenizer_model(), None);
        assert_eq!(file.vocab(), None);
        assert_eq!(file.merges(), None);
    }

    #[test]
    fn accepts_v2_headers_and_zero_counts() {
        let mut builder = Builder::new(2);
        builder.meta("general.architecture", Val::Str("llama"));
        let file = GgufFile::parse(&builder.finish()).expect("v2 fixture parses");

        assert_eq!(file.version(), 2);
        assert_eq!(file.tensor_count(), 0);
        assert_eq!(file.metadata_count(), 1);
        assert_eq!(file.alignment, DEFAULT_ALIGNMENT);
        assert!(file.tensors.is_empty());
        assert!(file.architecture() == Some("llama"));
    }

    #[test]
    fn rejects_non_gguf_magic() {
        let err = GgufFile::parse(b"NOPE\x03\x00\x00\x00").unwrap_err();
        assert_eq!(err, GgufError::NotGguf { found: *b"NOPE" });
    }

    #[test]
    fn rejects_unsupported_versions() {
        for version in [0, 1, 4, u32::MAX] {
            let mut bytes = Builder::new(version).finish();
            let err = GgufFile::parse(&bytes).unwrap_err();
            assert_eq!(err, GgufError::UnsupportedVersion(version));
            bytes.extend_from_slice(b"ignored");
        }
    }

    #[test]
    fn every_truncated_prefix_is_reported_as_truncated() {
        let bytes = tokenizer_fixture();
        for end in 0..bytes.len() {
            let err = GgufFile::parse(&bytes[..end]).unwrap_err();
            assert!(
                matches!(err, GgufError::Truncated { .. }),
                "prefix of {end} bytes gave {err:?}"
            );
        }
        assert!(GgufFile::parse(&bytes).is_ok());
    }

    #[test]
    fn rejects_invalid_utf8_in_keys_and_values() {
        let mut bytes = Builder::new(3).finish();
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0xfe]);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(GgufError::InvalidUtf8 { .. })
        ));

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "valid");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0xfe]);
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(GgufError::InvalidUtf8 { .. })
        ));
    }

    #[test]
    fn rejects_unknown_and_nested_metadata_types() {
        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "x");
        bytes.extend_from_slice(&99u32.to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::UnsupportedValueType(99))
        );

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "x");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&77u32.to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::UnsupportedArrayType(77))
        );

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "x");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::UnsupportedArrayType(9))
        );
    }

    #[test]
    fn rejects_invalid_tensor_entries() {
        for dims_count in [0u32, 9, u32::MAX] {
            let mut bytes = Builder::new(3).finish();
            push_string(&mut bytes, "tensor");
            bytes.extend_from_slice(&dims_count.to_le_bytes());
            bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
            assert_eq!(
                GgufFile::parse(&bytes),
                Err(GgufError::InvalidTensorDimensions(dims_count))
            );
        }

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(GgufFile::parse(&bytes), Err(GgufError::EmptyTensorName));
    }

    #[test]
    fn rejects_overlong_keys_and_tensor_names() {
        let key = "k".repeat(MAX_NAME_BYTES + 1);
        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, &key);
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::NameTooLong {
                what: "metadata key",
                length: MAX_NAME_BYTES + 1
            })
        );

        let name = "t".repeat(MAX_NAME_BYTES + 1);
        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, &name);
        bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::NameTooLong {
                what: "tensor name",
                length: MAX_NAME_BYTES + 1
            })
        );
    }

    #[test]
    fn alignment_rounds_data_offset_up() {
        let mut builder = Builder::new(3);
        builder.meta("general.alignment", Val::U32(64));
        let file = GgufFile::parse(&builder.finish()).expect("fixture parses");

        assert_eq!(file.alignment, 64);
        assert_eq!(file.header_bytes, 57);
        assert_eq!(file.data_offset, 64);
    }

    #[test]
    fn rejects_alignment_outside_the_reference_rules() {
        for alignment in [Val::U32(0), Val::U32(24), Val::U64(8192), Val::Str("32")] {
            let mut builder = Builder::new(3);
            builder.meta("general.alignment", alignment);
            assert_eq!(
                GgufFile::parse(&builder.finish()),
                Err(GgufError::InvalidAlignment)
            );
        }
    }

    #[test]
    fn rejects_counts_strings_and_arrays_over_the_bounds() {
        let mut bytes = Builder::new(3).finish();
        bytes[16..24].copy_from_slice(&(MAX_METADATA_KEYS + 1).to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::TooManyMetadataEntries(MAX_METADATA_KEYS + 1))
        );

        let mut bytes = Builder::new(3).finish();
        bytes[8..16].copy_from_slice(&(MAX_TENSORS + 1).to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::TooManyTensors(MAX_TENSORS + 1))
        );

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "s");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(MAX_STRING_BYTES + 1).to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::StringTooLarge(MAX_STRING_BYTES + 1))
        );

        let mut bytes = Builder::new(3).finish();
        push_string(&mut bytes, "a");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(MAX_ARRAY_ITEMS + 1).to_le_bytes());
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            GgufFile::parse(&bytes),
            Err(GgufError::ArrayTooLarge(MAX_ARRAY_ITEMS + 1))
        );
    }

    #[test]
    fn rejects_header_region_over_limit() {
        let array_count = MAX_ARRAY_ITEMS;
        let entries = MAX_HEADER_BYTES / array_count + 1;
        let entry_bytes = 8 + 1 + 4 + 4 + 8 + MAX_ARRAY_ITEMS;
        let zeros = vec![0u8; MAX_ARRAY_ITEMS as usize];
        let mut bytes = Vec::with_capacity(24 + (entries * entry_bytes) as usize);
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&entries.to_le_bytes());
        for _ in 0..entries {
            push_string(&mut bytes, "a");
            bytes.extend_from_slice(&9u32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&array_count.to_le_bytes());
            bytes.extend_from_slice(&zeros);
        }

        assert!(bytes.len() as u64 > MAX_HEADER_BYTES);
        assert_eq!(GgufFile::parse(&bytes), Err(GgufError::HeaderTooLarge));
    }

    #[test]
    fn reads_from_reader_and_path_without_payload_bytes() {
        let bytes = tokenizer_fixture();
        let parsed = GgufFile::from_bytes(&bytes).expect("bytes parse");
        assert_eq!(parsed, GgufFile::parse(&bytes).expect("parse alias"));

        let path = std::env::temp_dir().join(format!(
            "bitinf-gguf-test-{}-{}.gguf",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("thread")
                .replace(':', "_")
        ));
        std::fs::write(&path, &bytes).expect("write fixture");
        let from_path = GgufFile::from_path(&path).expect("path parses");
        std::fs::remove_file(&path).expect("remove fixture");
        assert_eq!(from_path, parsed);
    }

    #[test]
    fn ggml_type_table_matches_reference_highlights() {
        assert_eq!(ggml_type_name(0), Some("F32"));
        assert_eq!(ggml_type_name(30), Some("BF16"));
        assert_eq!(ggml_type_name(42), Some("Q2_0"));
        assert_eq!(ggml_type_name(43), Some("F8_E4M3"));
        assert_eq!(ggml_type_name(149), Some("TQP7"));
        assert_eq!(ggml_type_name(150), None);

        let tensor = TensorInfo {
            name: "t".to_owned(),
            dims: vec![u64::MAX, 2],
            ggml_type: 150,
            offset: 0,
        };
        assert_eq!(tensor.ggml_type_name(), None);
        assert_eq!(tensor.ggml_type_label(), "type150");
        assert_eq!(tensor.elements(), None);
    }

    #[test]
    fn json_conversion_covers_arrays_and_non_finite_floats() {
        let mut builder = Builder::new(3);
        builder
            .meta("bool_array", Val::ArrBool(&[true, false]))
            .meta("int_array", Val::ArrI32(&[-1, 2]))
            .meta("float_array", Val::ArrF64(&[1.5, f64::NAN]));
        let file = GgufFile::parse(&builder.finish()).expect("fixture parses");
        let json = file.metadata_json();

        assert_eq!(json["bool_array"], json!([true, false]));
        assert_eq!(json["int_array"], json!([-1, 2]));
        assert_eq!(json["float_array"], json!([1.5, null]));
    }

    #[test]
    fn token_types_and_chat_template_helpers_match_metadata() {
        let mut builder = Builder::new(3);
        builder
            .meta("tokenizer.ggml.token_type", Val::ArrI32(&[2, 3, 4]))
            .meta("tokenizer.chat_template", Val::Str("{{ messages }}"))
            .meta("tokenizer.chat_template_empty", Val::Str(""));
        let file = GgufFile::parse(&builder.finish()).expect("fixture parses");
        assert_eq!(file.token_types(), Some(vec![2, 3, 4]));
        assert_eq!(file.chat_template(), Some("{{ messages }}"));

        let mut builder = Builder::new(3);
        builder.meta("tokenizer.ggml.token_type", Val::ArrU8(&[1, 4]));
        let file = GgufFile::parse(&builder.finish()).expect("fixture parses");
        assert_eq!(file.token_types(), Some(vec![1, 4]));

        assert_eq!(GgufArray::Int8(vec![-1, 2]).as_i64s(), Some(vec![-1, 2]));
        assert_eq!(
            GgufArray::Uint64(vec![1, u64::MAX]).as_i64s(),
            None,
            "unsigned values outside i64 cannot be token types"
        );
        assert_eq!(GgufArray::String(vec!["1".to_owned()]).as_i64s(), None);
    }

    #[test]
    fn error_display_names_the_problem() {
        let err = GgufError::Truncated {
            offset: 12,
            needed: 4,
        };
        assert_eq!(
            err.to_string(),
            "GGUF metadata is truncated at offset 12: 4 more bytes needed"
        );
        assert_eq!(
            GgufError::UnsupportedVersion(4).to_string(),
            "unsupported GGUF version 4; supported versions are 2 and 3"
        );
    }
}
