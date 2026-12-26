//! First CPU tensor slice for the Rust engine: dtype/block metadata, checked shapes,
//! raw tensor storage, GGML dequantization to F32, and reference F32 linear algebra.
//!
//! Reference behavior was taken from baseline `4f07a6b18`:
//! the reference `artifact/dequant.hpp` (scalar block decoders),
//! `engine/src/artifact/dequant.cpp` (block sizes/checks), `engine/src/quant/dequant.cpp`
//! and the reference `quant/quant-common.h` (extended GGML blocks and
//! IQ codebooks), and the GGML type ids in `bitinf-control/src/gguf.rs`
//! (`ggml_type_name`).
//!
//! # Scope
//!
//! * Supported GGML tensor types: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//!   `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
//!   `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, and `Q2_0`.
//! * [`Tensor`] stores tightly packed little-endian bytes. Shapes are logical row-major
//!   shapes: the last dimension is contiguous. GGUF writes the fastest-varying dimension
//!   first, so use [`shape_from_gguf_dims`] when moving a `TensorInfo::dims` vector into
//!   this module.
//! * Quantized types use GGML rows of whole blocks along the contiguous dimension. The
//!   last shape dimension must be a multiple of the dtype's block element count, and the
//!   payload must contain exactly the resulting number of block bytes.
//! * [`matvec_f32`] and [`matmul_f32`] are single-threaded scalar references with fixed
//!   accumulation order. [`matvec`]/[`gemv`] accept any supported dtype by decoding one
//!   row to F32; [`gemm`] accepts any supported dtype pair for an F32-accumulated GEMM,
//!   and [`matmul_f16`] checks F16 inputs while still returning F32 output.
//! * [`gguf_tensor_from_bytes`], [`load_gguf_tensor`], and [`load_gguf_tensors`] use the
//!   header reader in `bitinf-control::gguf::GgufFile` and read checked tensor payloads
//!   from an in-memory GGUF image or file.
//!
//! # Gaps (not part of this slice)
//!
//! GPU/CUDA/Q4-lite kernels, SIMD kernels, fused quantized GEMV/GEMM, MXFP4/NVFP4,
//! Q8_1/Q8_K, obsolete Q4_2/Q4_3, TQ/PTQ/TQP trellis types, integer/F8/F64 compute,
//! quantization/encoding, memory mapping, and F16 output storage are outside this
//! reference slice. F32 results are scalar IEEE-754 references, not performance-parity
//! kernels.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::{Deref, Index};
use std::path::Path;
use std::sync::OnceLock;

use bitinf_control::gguf::{GgufError, GgufFile, TensorInfo};

/// A typed tensor/compute error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// A shape must have at least one dimension.
    EmptyShape,
    /// Element or byte-size arithmetic overflowed `usize`.
    ShapeOverflow,
    /// The GGUF type id is not handled by this slice.
    UnknownGgmlType(u32),
    /// The contiguous row length cannot hold whole blocks of this dtype.
    RowBlockMismatch {
        dtype: DType,
        row_len: usize,
        block: usize,
    },
    /// Raw tensor bytes do not match the exact size required by dtype and shape.
    DataLengthMismatch { expected: usize, actual: usize },
    /// A caller-provided slice is shorter than the bytes/elements required.
    BufferTooSmall { needed: usize, actual: usize },
    /// A flat or row index is outside the available range.
    IndexOutOfBounds { index: usize, len: usize },
    /// An operation requires a tensor of a different rank.
    WrongRank {
        operation: &'static str,
        expected: usize,
        actual: usize,
    },
    /// An operation requires a tensor of a different dtype.
    WrongDtype {
        operation: &'static str,
        expected: DType,
        actual: DType,
    },
    /// Two dimensions or buffer lengths do not compose for an operation.
    DimensionMismatch {
        operation: &'static str,
        left: usize,
        right: usize,
    },
    /// A typed buffer has the wrong element count for the requested tensor shape.
    BufferLengthMismatch {
        operation: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Allocating a result buffer failed.
    AllocationFailed { elements: usize },
    /// Parsing a GGUF header through `bitinf-control` failed.
    Gguf(GgufError),
    /// A GGUF payload file or stream operation failed.
    Io(String),
    /// The GGUF tensor directory has no entry with this name.
    TensorNotFound { name: String },
    /// A GGUF tensor payload extends beyond the end of the image or file.
    GgufPayloadOutOfBounds {
        tensor: String,
        start: u64,
        length: u64,
        file_len: u64,
    },
    /// Allocating a raw byte payload failed.
    AllocationFailedBytes { bytes: usize },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(f, "shape must have at least one dimension"),
            Self::ShapeOverflow => write!(f, "shape or byte-size computation overflowed usize"),
            Self::UnknownGgmlType(id) => write!(f, "unsupported GGML type id {id}"),
            Self::RowBlockMismatch {
                dtype,
                row_len,
                block,
            } => write!(
                f,
                "{} requires a contiguous row length divisible by block size {block}, got {row_len}",
                dtype.name()
            ),
            Self::DataLengthMismatch { expected, actual } => {
                write!(f, "tensor data length mismatch: expected {expected}, got {actual} bytes")
            }
            Self::BufferTooSmall { needed, actual } => {
                write!(f, "buffer too small: need at least {needed}, got {actual}")
            }
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} is out of bounds for length {len}")
            }
            Self::WrongRank {
                operation,
                expected,
                actual,
            } => write!(
                f,
                "{operation} requires rank {expected}, got rank {actual}"
            ),
            Self::WrongDtype {
                operation,
                expected,
                actual,
            } => write!(
                f,
                "{operation} requires dtype {}, got {}",
                expected.name(),
                actual.name()
            ),
            Self::DimensionMismatch {
                operation,
                left,
                right,
            } => write!(f, "{operation} dimension mismatch: {left} vs {right}"),
            Self::BufferLengthMismatch {
                operation,
                expected,
                actual,
            } => write!(
                f,
                "{operation} buffer length mismatch: expected {expected}, got {actual}"
            ),
            Self::AllocationFailed { elements } => {
                write!(f, "failed to allocate {elements} f32 elements")
            }
            Self::Gguf(error) => write!(f, "GGUF header error: {error}"),
            Self::Io(message) => write!(f, "GGUF payload I/O error: {message}"),
            Self::TensorNotFound { name } => {
                write!(f, "GGUF tensor {name:?} was not found")
            }
            Self::GgufPayloadOutOfBounds {
                tensor,
                start,
                length,
                file_len,
            } => write!(
                f,
                "GGUF tensor {tensor:?} payload [{start}, +{length}) exceeds image length {file_len}"
            ),
            Self::AllocationFailedBytes { bytes } => {
                write!(f, "failed to allocate {bytes} payload bytes")
            }
        }
    }
}

impl std::error::Error for TensorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf(error) => Some(error),
            _ => None,
        }
    }
}

/// A supported GGML storage dtype.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
    Q2_0,
}

impl DType {
    /// The reference GGML name (`bitinf-control/src/gguf.rs::ggml_type_name`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ1_S => "IQ1_S",
            Self::IQ1_M => "IQ1_M",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ2_S => "IQ2_S",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ3_S => "IQ3_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ4_XS => "IQ4_XS",
            Self::Q2_0 => "Q2_0",
        }
    }

    /// The GGUF wire type id.
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ2_XXS => 16,
            Self::IQ2_XS => 17,
            Self::IQ3_XXS => 18,
            Self::IQ1_S => 19,
            Self::IQ4_NL => 20,
            Self::IQ3_S => 21,
            Self::IQ2_S => 22,
            Self::IQ4_XS => 23,
            Self::IQ1_M => 29,
            Self::BF16 => 30,
            Self::Q2_0 => 42,
        }
    }

    /// Resolve a GGUF wire type id to a dtype handled by this slice.
    pub fn from_ggml_type(id: u32) -> Result<Self, TensorError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            42 => Ok(Self::Q2_0),
            other => Err(TensorError::UnknownGgmlType(other)),
        }
    }

    /// Number of logical elements in one storage block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_0 => 64,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ1_S
            | Self::IQ1_M
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ2_S
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ4_XS => 256,
        }
    }

    /// Number of packed bytes in one storage block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ1_S => 50,
            Self::IQ1_M => 56,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ2_S => 82,
            Self::IQ3_XXS => 98,
            Self::IQ3_S => 110,
            Self::IQ4_NL => 18,
            Self::IQ4_XS => 136,
            Self::Q2_0 => 18,
        }
    }

    /// Byte size of a contiguous row with `row_len` elements.
    ///
    /// Quantized rows must contain whole blocks; the error carries the offending row
    /// length and block size.
    pub fn row_size(self, row_len: usize) -> Result<usize, TensorError> {
        let block = self.block_elements();
        if !row_len.is_multiple_of(block) {
            return Err(TensorError::RowBlockMismatch {
                dtype: self,
                row_len,
                block,
            });
        }
        (row_len / block)
            .checked_mul(self.block_bytes())
            .ok_or(TensorError::ShapeOverflow)
    }
}

/// A scalar value tagged with its storage dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    F32(f32),
    F16(u16),
    BF16(u16),
}

impl Scalar {
    /// The scalar's dtype tag.
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
        }
    }

    /// Convert to F32; F16/BF16 bits use [`f16_to_f32`] / [`bf16_to_f32`].
    pub fn to_f32(self) -> f32 {
        match self {
            Self::F32(value) => value,
            Self::F16(bits) => f16_to_f32(bits),
            Self::BF16(bits) => bf16_to_f32(bits),
        }
    }
}

impl From<f32> for Scalar {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}

/// IEEE binary16 to binary32 conversion matching the reference scalar dequantizer:
/// exact for finite values, preserving signed zero, subnormals, infinities, and
/// shifting a NaN payload left by 13 bits.
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exp5 = ((half >> 10) & 0x1f) as u32;
    let mantissa = (half & 0x03ff) as u32;
    if exp5 == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    }
    if exp5 == 0 {
        // man * 2^-24, with the same power-of-two scale the reference uses.
        let magnitude = (mantissa as f32) * f32::from_bits(0x3380_0000);
        return if sign != 0 { -magnitude } else { magnitude };
    }
    f32::from_bits(sign | ((exp5 + 112) << 23) | (mantissa << 13))
}

/// bfloat16 to binary32: the 16 bits become the high half of the float, matching
/// the reference `bf16_to_fp32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// A dense owned F32 buffer with checked accessors.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct F32Buffer {
    values: Vec<f32>,
}

impl F32Buffer {
    /// An empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// A zero-initialized buffer of `len` elements.
    pub fn zeros(len: usize) -> Result<Self, TensorError> {
        Ok(Self {
            values: alloc_zeroed_f32(len)?,
        })
    }

    /// Take ownership of an existing vector.
    pub fn from_vec(values: Vec<f32>) -> Self {
        Self { values }
    }

    /// Copy a slice into a new buffer.
    pub fn from_slice(values: &[f32]) -> Self {
        Self {
            values: values.to_vec(),
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the buffer has no elements.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Borrowed element slice.
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    /// Mutably borrowed element slice.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Unwrap the owned vector.
    pub fn into_vec(self) -> Vec<f32> {
        self.values
    }

    /// Read one element with a typed bounds error.
    pub fn get(&self, index: usize) -> Result<f32, TensorError> {
        self.values
            .get(index)
            .copied()
            .ok_or(TensorError::IndexOutOfBounds {
                index,
                len: self.values.len(),
            })
    }

    /// Write one element with a typed bounds error.
    pub fn set(&mut self, index: usize, value: f32) -> Result<(), TensorError> {
        let len = self.values.len();
        let slot = self
            .values
            .get_mut(index)
            .ok_or(TensorError::IndexOutOfBounds { index, len })?;
        *slot = value;
        Ok(())
    }
}

impl Deref for F32Buffer {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl AsRef<[f32]> for F32Buffer {
    fn as_ref(&self) -> &[f32] {
        &self.values
    }
}

impl AsMut<[f32]> for F32Buffer {
    fn as_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
}

impl Index<usize> for F32Buffer {
    type Output = f32;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}

fn alloc_zeroed_f32(len: usize) -> Result<Vec<f32>, TensorError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| TensorError::AllocationFailed { elements: len })?;
    values.resize(len, 0.0);
    Ok(values)
}

/// Checked element count for a logical row-major shape. Empty shapes are rejected;
/// zero-sized dimensions are allowed.
pub fn checked_numel(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.is_empty() {
        return Err(TensorError::EmptyShape);
    }
    shape
        .iter()
        .try_fold(1usize, |total, &dim| total.checked_mul(dim))
        .ok_or(TensorError::ShapeOverflow)
}

/// Row-major contiguous strides for `shape`, in elements.
pub fn contiguous_strides(shape: &[usize]) -> Result<Vec<usize>, TensorError> {
    if shape.is_empty() {
        return Err(TensorError::EmptyShape);
    }
    checked_numel(shape)?;
    let mut strides = vec![0usize; shape.len()];
    let mut stride = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        if i > 0 {
            stride = stride
                .checked_mul(shape[i])
                .ok_or(TensorError::ShapeOverflow)?;
        }
    }
    Ok(strides)
}

/// Convert GGUF wire dims (`ne0, ne1, ...`, fastest-varying first) to this module's
/// logical row-major shape (last dimension contiguous).
pub fn shape_from_gguf_dims(dims: &[u64]) -> Result<Vec<usize>, TensorError> {
    if dims.is_empty() {
        return Err(TensorError::EmptyShape);
    }
    let mut shape = Vec::with_capacity(dims.len());
    for &dim in dims.iter().rev() {
        let dim = usize::try_from(dim).map_err(|_| TensorError::ShapeOverflow)?;
        shape.push(dim);
    }
    checked_numel(&shape)?;
    Ok(shape)
}

/// Convert a logical row-major shape to GGUF wire dims (`ne0, ne1, ...`).
pub fn gguf_dims_from_shape(shape: &[usize]) -> Result<Vec<u64>, TensorError> {
    checked_numel(shape)?;
    let mut dims = Vec::with_capacity(shape.len());
    for &dim in shape.iter().rev() {
        dims.push(u64::try_from(dim).map_err(|_| TensorError::ShapeOverflow)?);
    }
    Ok(dims)
}

/// Exact packed byte count for `dtype` and logical `shape`.
///
/// The last dimension is the contiguous row; quantized dtypes require each row to
/// contain whole blocks.
pub fn expected_bytes(dtype: DType, shape: &[usize]) -> Result<usize, TensorError> {
    let numel = checked_numel(shape)?;
    let row_len = *shape.last().ok_or(TensorError::EmptyShape)?;
    let block = dtype.block_elements();
    if !row_len.is_multiple_of(block) {
        return Err(TensorError::RowBlockMismatch {
            dtype,
            row_len,
            block,
        });
    }
    (numel / block)
        .checked_mul(dtype.block_bytes())
        .ok_or(TensorError::ShapeOverflow)
}

/// An owned packed tensor. `shape` is logical row-major; `data` is little-endian
/// tightly packed storage for `dtype`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    dtype: DType,
    shape: Vec<usize>,
    numel: usize,
    data: Vec<u8>,
}

impl Tensor {
    /// Construct a tensor from raw packed bytes, validating shape and exact data size.
    pub fn new<S: AsRef<[usize]>>(
        dtype: DType,
        shape: S,
        data: Vec<u8>,
    ) -> Result<Self, TensorError> {
        let shape = shape.as_ref();
        let numel = checked_numel(shape)?;
        let expected = expected_bytes(dtype, shape)?;
        if data.len() != expected {
            return Err(TensorError::DataLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            dtype,
            shape: shape.to_vec(),
            numel,
            data,
        })
    }

    /// Alias for [`Tensor::new`] that makes the raw-byte intent explicit.
    pub fn from_raw<S: AsRef<[usize]>>(
        dtype: DType,
        shape: S,
        data: Vec<u8>,
    ) -> Result<Self, TensorError> {
        Self::new(dtype, shape, data)
    }

    /// Construct an F32 tensor from owned values in logical row-major order.
    pub fn from_f32<S: AsRef<[usize]>>(shape: S, values: Vec<f32>) -> Result<Self, TensorError> {
        let shape = shape.as_ref();
        let expected = checked_numel(shape)?;
        if values.len() != expected {
            return Err(TensorError::BufferLengthMismatch {
                operation: "Tensor::from_f32",
                expected,
                actual: values.len(),
            });
        }
        let byte_len = expected.checked_mul(4).ok_or(TensorError::ShapeOverflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(byte_len)
            .map_err(|_| TensorError::AllocationFailed { elements: expected })?;
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        Self::new(DType::F32, shape, data)
    }

    /// Construct an F32 tensor by copying a slice.
    pub fn from_f32_slice<S: AsRef<[usize]>>(
        shape: S,
        values: &[f32],
    ) -> Result<Self, TensorError> {
        Self::from_f32(shape, values.to_vec())
    }

    /// Construct a zero-filled F32 tensor.
    pub fn zeros_f32<S: AsRef<[usize]>>(shape: S) -> Result<Self, TensorError> {
        let shape = shape.as_ref();
        let numel = checked_numel(shape)?;
        let byte_len = numel.checked_mul(4).ok_or(TensorError::ShapeOverflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(byte_len)
            .map_err(|_| TensorError::AllocationFailed { elements: numel })?;
        data.resize(byte_len, 0);
        Self::new(DType::F32, shape, data)
    }

    /// Storage dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Logical row-major shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Total number of logical elements.
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Number of logical elements in one contiguous row (last dimension).
    pub fn row_len(&self) -> usize {
        *self.shape.last().expect("validated shapes are non-empty")
    }

    /// Number of contiguous rows (the product of all dimensions except the last).
    pub fn row_count(&self) -> usize {
        self.shape[..self.shape.len() - 1].iter().copied().product()
    }

    /// Byte stride between adjacent contiguous rows.
    pub fn row_stride_bytes(&self) -> usize {
        let block = self.dtype.block_elements();
        (self.row_len() / block) * self.dtype.block_bytes()
    }

    /// Row-major contiguous strides in elements.
    pub fn strides(&self) -> Result<Vec<usize>, TensorError> {
        contiguous_strides(&self.shape)
    }

    /// Raw packed little-endian storage bytes.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Consume the tensor and return its raw packed bytes.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// Change shape while preserving dtype, bytes, and total element count.
    ///
    /// The new shape still has to satisfy the dtype's row-block constraint.
    pub fn reshape<S: AsRef<[usize]>>(self, shape: S) -> Result<Self, TensorError> {
        let shape = shape.as_ref();
        let new_numel = checked_numel(shape)?;
        if new_numel != self.numel {
            return Err(TensorError::BufferLengthMismatch {
                operation: "Tensor::reshape",
                expected: self.numel,
                actual: new_numel,
            });
        }
        Self::new(self.dtype, shape, self.data)
    }

    /// Dequantize every element to F32 in row-major order.
    pub fn dequantize_to_f32(&self) -> Result<F32Buffer, TensorError> {
        let mut values = alloc_zeroed_f32(self.numel)?;
        let block_elements = self.dtype.block_elements();
        let block_bytes = self.dtype.block_bytes();
        for (block_index, block) in self.data.chunks_exact(block_bytes).enumerate() {
            let start = block_index * block_elements;
            let out = &mut values[start..start + block_elements];
            dequantize_block(self.dtype, block, out)?;
        }
        Ok(F32Buffer::from_vec(values))
    }

    /// Dequantize one logical row (index among the outer dimensions) to F32.
    pub fn dequantize_row(&self, row: usize) -> Result<F32Buffer, TensorError> {
        let rows = self.row_count();
        if row >= rows {
            return Err(TensorError::IndexOutOfBounds {
                index: row,
                len: rows,
            });
        }
        let row_len = self.row_len();
        let row_bytes = self.row_stride_bytes();
        let byte_start = row
            .checked_mul(row_bytes)
            .ok_or(TensorError::ShapeOverflow)?;
        let byte_end = byte_start
            .checked_add(row_bytes)
            .ok_or(TensorError::ShapeOverflow)?;
        let row_data = &self.data[byte_start..byte_end];
        let block_elements = self.dtype.block_elements();
        let block_bytes = self.dtype.block_bytes();
        let mut values = alloc_zeroed_f32(row_len)?;
        for (block_index, block) in row_data.chunks_exact(block_bytes).enumerate() {
            let start = block_index * block_elements;
            let out = &mut values[start..start + block_elements];
            dequantize_block(self.dtype, block, out)?;
        }
        Ok(F32Buffer::from_vec(values))
    }
}

/// A tensor and its directory name, as loaded from a GGUF image.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedTensor {
    pub name: String,
    pub tensor: Tensor,
}

struct GgufTensorLayout {
    dtype: DType,
    shape: Vec<usize>,
    start: u64,
    length: usize,
}

fn gguf_io_error(path: &Path, error: std::io::Error) -> TensorError {
    TensorError::Io(format!("{}: {error}", path.display()))
}

fn find_gguf_tensor<'a>(gguf: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, TensorError> {
    gguf.tensors
        .iter()
        .find(|info| info.name == name)
        .ok_or_else(|| TensorError::TensorNotFound {
            name: name.to_string(),
        })
}

fn gguf_tensor_layout(
    info: &TensorInfo,
    data_offset: u64,
    available: u64,
) -> Result<GgufTensorLayout, TensorError> {
    let dtype = DType::from_ggml_type(info.ggml_type)?;
    let shape = shape_from_gguf_dims(&info.dims)?;
    let length = expected_bytes(dtype, &shape)?;
    let start = data_offset
        .checked_add(info.offset)
        .ok_or(TensorError::ShapeOverflow)?;
    let length_u64 = u64::try_from(length).map_err(|_| TensorError::ShapeOverflow)?;
    let end = start
        .checked_add(length_u64)
        .ok_or(TensorError::ShapeOverflow)?;
    if end > available {
        return Err(TensorError::GgufPayloadOutOfBounds {
            tensor: info.name.clone(),
            start,
            length: length_u64,
            file_len: available,
        });
    }
    Ok(GgufTensorLayout {
        dtype,
        shape,
        start,
        length,
    })
}

fn tensor_from_gguf_image(
    info: &TensorInfo,
    data_offset: u64,
    bytes: &[u8],
) -> Result<Tensor, TensorError> {
    let available = u64::try_from(bytes.len()).map_err(|_| TensorError::ShapeOverflow)?;
    let layout = gguf_tensor_layout(info, data_offset, available)?;
    let start = usize::try_from(layout.start).map_err(|_| TensorError::ShapeOverflow)?;
    let end = start
        .checked_add(layout.length)
        .ok_or(TensorError::ShapeOverflow)?;
    let payload = bytes
        .get(start..end)
        .ok_or_else(|| TensorError::GgufPayloadOutOfBounds {
            tensor: info.name.clone(),
            start: layout.start,
            length: layout.length as u64,
            file_len: available,
        })?;
    Tensor::new(layout.dtype, layout.shape, payload.to_vec())
}

fn read_gguf_tensor(
    file: &mut File,
    file_len: u64,
    data_offset: u64,
    info: &TensorInfo,
    path: &Path,
) -> Result<Tensor, TensorError> {
    let layout = gguf_tensor_layout(info, data_offset, file_len)?;
    let mut data = Vec::new();
    data.try_reserve_exact(layout.length)
        .map_err(|_| TensorError::AllocationFailedBytes {
            bytes: layout.length,
        })?;
    data.resize(layout.length, 0);
    file.seek(SeekFrom::Start(layout.start))
        .map_err(|error| gguf_io_error(path, error))?;
    file.read_exact(&mut data)
        .map_err(|error| gguf_io_error(path, error))?;
    Tensor::new(layout.dtype, layout.shape, data)
}

/// Parse a complete in-memory GGUF image and load the named tensor payload.
///
/// The header and directory come from `bitinf_control::gguf::GgufFile`; the
/// payload is checked against the exact dtype/block byte count before copying.
pub fn gguf_tensor_from_bytes(bytes: &[u8], name: &str) -> Result<Tensor, TensorError> {
    let gguf = GgufFile::parse(bytes).map_err(TensorError::Gguf)?;
    let info = find_gguf_tensor(&gguf, name)?;
    tensor_from_gguf_image(info, gguf.data_offset, bytes)
}

/// Load one named tensor payload from a GGUF file.
///
/// Only the header directory and the requested tensor's payload range are read;
/// the payload is bounded by the actual file length and allocated at its exact
/// expected byte count.
pub fn load_gguf_tensor(path: impl AsRef<Path>, name: &str) -> Result<Tensor, TensorError> {
    let path = path.as_ref();
    let gguf = GgufFile::from_path(path).map_err(TensorError::Gguf)?;
    let info = find_gguf_tensor(&gguf, name)?;
    let mut file = File::open(path).map_err(|error| gguf_io_error(path, error))?;
    let file_len = file
        .metadata()
        .map_err(|error| gguf_io_error(path, error))?
        .len();
    read_gguf_tensor(&mut file, file_len, gguf.data_offset, info, path)
}

/// Load every tensor payload described by a GGUF file, preserving directory order.
pub fn load_gguf_tensors(path: impl AsRef<Path>) -> Result<Vec<NamedTensor>, TensorError> {
    let path = path.as_ref();
    let gguf = GgufFile::from_path(path).map_err(TensorError::Gguf)?;
    let mut file = File::open(path).map_err(|error| gguf_io_error(path, error))?;
    let file_len = file
        .metadata()
        .map_err(|error| gguf_io_error(path, error))?
        .len();
    let mut result = Vec::with_capacity(gguf.tensors.len());
    for info in &gguf.tensors {
        let tensor = read_gguf_tensor(&mut file, file_len, gguf.data_offset, info, path)?;
        result.push(NamedTensor {
            name: info.name.clone(),
            tensor,
        });
    }
    Ok(result)
}

/// Decode one GGML storage block into `out[..dtype.block_elements()]`.
///
/// `block` must contain at least `dtype.block_bytes()` bytes and `out` must have at
/// least `dtype.block_elements()` elements; any extra bytes/elements are ignored.
/// Operations use the scalar, left-to-right rounding order of the reference
/// dequantizers.
pub fn dequantize_block(dtype: DType, block: &[u8], out: &mut [f32]) -> Result<(), TensorError> {
    let needed_bytes = dtype.block_bytes();
    if block.len() < needed_bytes {
        return Err(TensorError::BufferTooSmall {
            needed: needed_bytes,
            actual: block.len(),
        });
    }
    let needed_elements = dtype.block_elements();
    if out.len() < needed_elements {
        return Err(TensorError::BufferTooSmall {
            needed: needed_elements,
            actual: out.len(),
        });
    }
    let block = &block[..needed_bytes];
    let out = &mut out[..needed_elements];
    match dtype {
        DType::F32 => {
            out[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        }
        DType::F16 => {
            out[0] = f16_to_f32(read_u16_le(block, 0));
        }
        DType::BF16 => {
            out[0] = bf16_to_f32(read_u16_le(block, 0));
        }
        DType::Q4_0 => dequantize_q4_0(block, out),
        DType::Q4_1 => dequantize_q4_1(block, out),
        DType::Q5_0 => dequantize_q5_0(block, out),
        DType::Q5_1 => dequantize_q5_1(block, out),
        DType::Q8_0 => dequantize_q8_0(block, out),
        DType::Q2_K => dequantize_q2_k(block, out),
        DType::Q3_K => dequantize_q3_k(block, out),
        DType::Q4_K => dequantize_q4_k(block, out),
        DType::Q5_K => dequantize_q5_k(block, out),
        DType::Q6_K => dequantize_q6_k(block, out),
        DType::IQ1_S => dequantize_iq1_s(block, out),
        DType::IQ1_M => dequantize_iq1_m(block, out),
        DType::IQ2_XXS => dequantize_iq2_xxs(block, out),
        DType::IQ2_XS => dequantize_iq2_xs(block, out),
        DType::IQ2_S => dequantize_iq2_s(block, out),
        DType::IQ3_XXS => dequantize_iq3_xxs(block, out),
        DType::IQ3_S => dequantize_iq3_s(block, out),
        DType::IQ4_NL => dequantize_iq4_nl(block, out),
        DType::IQ4_XS => dequantize_iq4_xs(block, out),
        DType::Q2_0 => dequantize_q2_0(block, out),
    }
    Ok(())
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

fn iq_grid_u8(word: u64, index: usize) -> f32 {
    ((word >> (8 * index)) & 0xff) as u8 as f32
}

fn iq_grid_i8(word: u64, index: usize) -> f32 {
    (((word >> (8 * index)) & 0xff) as u8 as i8) as f32
}

fn iq3_grid_u8(word: u32, index: usize) -> f32 {
    ((word >> (8 * index)) & 0xff) as u8 as f32
}

fn iq_sign(signs: u8, bit: usize) -> f32 {
    if signs & KMASK_IQ2XS[bit] != 0 {
        -1.0
    } else {
        1.0
    }
}

fn dequantize_q4_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for j in 0..16 {
        let byte = block[2 + j];
        out[j] = ((byte & 0x0f) as i32 - 8) as f32 * d;
        out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
    }
}

fn dequantize_q8_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for j in 0..32 {
        out[j] = (block[2 + j] as i8) as f32 * d;
    }
}

/// The six-bit scale and minimum unpacking of sub-block `j` (0..8) used by Q4_K.
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

fn dequantize_q4_k(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let dmin = f16_to_f32(read_u16_le(block, 2));
    let scales = &block[4..16];
    let qs = &block[16..144];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        for l in 0..32 {
            let byte = qs[32 * g + l];
            let lo = d0 * (byte & 15) as f32;
            let hi = d1 * (byte >> 4) as f32;
            out[64 * g + l] = lo - n0;
            out[64 * g + 32 + l] = hi - n1;
        }
    }
}

fn dequantize_q6_k(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(read_u16_le(block, 208));
    for n in 0..2 {
        for l in 0..32 {
            let h = qh[32 * n + l];
            let a = ql[64 * n + l];
            let c = ql[64 * n + 32 + l];
            let q0 = (((a & 15) | ((h & 3) << 4)) as i32) - 32;
            let q1 = (((c & 15) | (((h >> 2) & 3) << 4)) as i32) - 32;
            let q2 = (((a >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32;
            let q3 = (((c >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32;
            let s = 8 * n + (l >> 4);
            let base = 128 * n + l;
            out[base] = (d * scales[s] as i8 as f32) * q0 as f32;
            out[base + 32] = (d * scales[s + 2] as i8 as f32) * q1 as f32;
            out[base + 64] = (d * scales[s + 4] as i8 as f32) * q2 as f32;
            out[base + 96] = (d * scales[s + 6] as i8 as f32) * q3 as f32;
        }
    }
}

fn dequantize_q4_1(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let m = f16_to_f32(read_u16_le(block, 2));
    for j in 0..16 {
        let byte = block[4 + j];
        let lo = (byte & 0x0f) as f32 * d;
        let hi = (byte >> 4) as f32 * d;
        out[j] = lo + m;
        out[j + 16] = hi + m;
    }
}

fn dequantize_q5_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let qh = read_u32_le(block, 2);
    for j in 0..16 {
        let xh0 = ((qh >> j) & 1) << 4;
        let xh1 = ((qh >> (j + 16)) & 1) << 4;
        let q0 = (((block[6 + j] & 0x0f) as u32) | xh0) as i32 - 16;
        let q1 = (((block[6 + j] >> 4) as u32) | xh1) as i32 - 16;
        out[j] = q0 as f32 * d;
        out[j + 16] = q1 as f32 * d;
    }
}

fn dequantize_q5_1(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let m = f16_to_f32(read_u16_le(block, 2));
    let qh = read_u32_le(block, 4);
    for j in 0..16 {
        let xh0 = ((qh >> j) & 1) << 4;
        let xh1 = ((qh >> (j + 16)) & 1) << 4;
        let q0 = ((block[8 + j] & 0x0f) as u32) | xh0;
        let q1 = ((block[8 + j] >> 4) as u32) | xh1;
        out[j] = q0 as f32 * d + m;
        out[j + 16] = q1 as f32 * d + m;
    }
}

fn dequantize_q2_k(block: &[u8], out: &mut [f32]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(read_u16_le(block, 80));
    let dmin = f16_to_f32(read_u16_le(block, 82));
    let mut scale_index = 0usize;
    let mut out_index = 0usize;
    for chunk in 0..2 {
        let chunk_qs = &qs[32 * chunk..32 * chunk + 32];
        for j in 0..4 {
            let shift = 2 * j;
            for half in 0..2 {
                let sc = scales[scale_index];
                scale_index += 1;
                let dl = d * (sc & 0x0f) as f32;
                let ml = dmin * (sc >> 4) as f32;
                let q_offset = 16 * half;
                for l in 0..16 {
                    let q = ((chunk_qs[q_offset + l] >> shift) & 3) as f32;
                    out[out_index] = dl * q - ml;
                    out_index += 1;
                }
            }
        }
    }
}

fn dequantize_q3_k(block: &[u8], out: &mut [f32]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let scales = &block[96..108];
    let d = f16_to_f32(read_u16_le(block, 108));
    let mut unpacked = [0i32; 16];
    for t in 0..16 {
        let low4 = if t < 8 {
            scales[t] & 0x0f
        } else {
            scales[t - 8] >> 4
        };
        let high2 = (scales[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        unpacked[t] = low4 as i32 + 16 * high2 as i32;
    }
    for h in 0..2 {
        for s in 0..4 {
            for l in 0..32 {
                let element = 128 * h + 32 * s + l;
                let lo = ((qs[32 * h + l] >> (2 * s)) & 3) as i32;
                let high_bit = (hmask[l] >> (4 * h + s)) & 1;
                let q = if high_bit != 0 { lo } else { lo - 4 };
                let dl = d * (unpacked[element >> 4] - 32) as f32;
                out[element] = dl * q as f32;
            }
        }
    }
}

fn dequantize_q5_k(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let dmin = f16_to_f32(read_u16_le(block, 2));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    for g in 0..4 {
        let (sc0, m0) = get_scale_min_k4(2 * g, scales);
        let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
        let d0 = d * sc0 as f32;
        let n0 = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let n1 = dmin * m1 as f32;
        let u1 = 1u8 << (2 * g);
        let u2 = 2u8 << (2 * g);
        for l in 0..32 {
            let byte = qs[32 * g + l];
            let q0 = (byte & 0x0f) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
            let q1 = (byte >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
            let lo = d0 * q0 as f32;
            let hi = d1 * q1 as f32;
            out[64 * g + l] = lo - n0;
            out[64 * g + 32 + l] = hi - n1;
        }
    }
}

fn dequantize_iq4_nl(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for j in 0..16 {
        let byte = block[2 + j];
        out[j] = d * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
    }
}

fn dequantize_iq4_xs(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let scales_h = read_u16_le(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for ib in 0..8 {
        let ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0f) as u16
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        for j in 0..16 {
            let byte = qs[16 * ib + j];
            out[32 * ib + j] = dl * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32;
            out[32 * ib + 16 + j] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
}

fn dequantize_iq2_xxs(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for ib32 in 0..8 {
        let chunk = read_u64_le(block, 2 + 8 * ib32);
        let low = chunk as u32;
        let high = (chunk >> 32) as u32;
        let db = d * (0.5f32 + (high >> 28) as f32) * 0.25f32;
        for l in 0..4 {
            let grid_index = ((low >> (8 * l)) & 0xff) as usize;
            let signs = KSIGNS_IQ2XS[((high >> (7 * l)) & 127) as usize];
            let grid = IQ2XXS_GRID[grid_index];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = db * iq_grid_u8(grid, j) * iq_sign(signs, j);
            }
        }
    }
}

fn dequantize_iq2_xs(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for ib32 in 0..8 {
        let sc = block[66 + ib32];
        let dbs = [
            d * (0.5f32 + (sc & 0x0f) as f32) * 0.25f32,
            d * (0.5f32 + (sc >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let q = read_u16_le(block, 2 + 8 * ib32 + 2 * l);
            let grid_index = (q & 511) as usize;
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let grid = IQ2XS_GRID[grid_index];
            let db = dbs[l / 2];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = db * iq_grid_u8(grid, j) * iq_sign(signs, j);
            }
        }
    }
}

fn dequantize_iq2_s(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    for ib32 in 0..8 {
        let sc = scales[ib32];
        let dbs = [
            d * (0.5f32 + (sc & 0x0f) as f32) * 0.25f32,
            d * (0.5f32 + (sc >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let grid_index =
                (qs[4 * ib32 + l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[grid_index];
            let sign_byte = signs[4 * ib32 + l];
            let db = dbs[l / 2];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = db * iq_grid_u8(grid, j) * iq_sign(sign_byte, j);
            }
        }
    }
}

fn dequantize_iq3_xxs(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..98];
    for ib32 in 0..8 {
        let aux32 = read_u32_le(block, 66 + 4 * ib32);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
            let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
            let base = ib32 * 32 + l * 8;
            for j in 0..4 {
                out[base + j] = db * iq3_grid_u8(grid1, j) * iq_sign(signs, j);
                out[base + j + 4] = db * iq3_grid_u8(grid2, j) * iq_sign(signs, j + 4);
            }
        }
    }
}

fn dequantize_iq3_s(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    for p in 0..4 {
        let sc = scales[p];
        let db1 = d * (1 + 2 * (sc & 0x0f)) as f32;
        let db2 = d * (1 + 2 * (sc >> 4)) as f32;
        for half in 0..2 {
            let qh_byte = qh[2 * p + half] as usize;
            let base = 64 * p + 32 * half;
            let db = if half == 0 { db1 } else { db2 };
            for l in 0..4 {
                let grid1_index =
                    qs[16 * p + 8 * half + 2 * l] as usize | ((qh_byte << (8 - 2 * l)) & 256);
                let grid2_index =
                    qs[16 * p + 8 * half + 2 * l + 1] as usize | ((qh_byte << (7 - 2 * l)) & 256);
                let grid1 = IQ3S_GRID[grid1_index];
                let grid2 = IQ3S_GRID[grid2_index];
                let sign_byte = signs[8 * p + 4 * half + l];
                let out_base = base + 8 * l;
                for j in 0..4 {
                    out[out_base + j] = db * iq3_grid_u8(grid1, j) * iq_sign(sign_byte, j);
                    out[out_base + j + 4] = db * iq3_grid_u8(grid2, j) * iq_sign(sign_byte, j + 4);
                }
            }
        }
    }
}

fn fused_iq3_s_signed_table() -> &'static Vec<[f32; 4]> {
    static TABLE: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![[0.0f32; 4]; 512 * 16];
        for (grid_index, &word) in IQ3S_GRID.iter().enumerate() {
            for mask in 0..16usize {
                let mut entry = [0.0f32; 4];
                for j in 0..4 {
                    let value = ((word >> (8 * j)) & 0xff) as u8 as f32;
                    let sign = if mask & KMASK_IQ2XS[j] as usize != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    entry[j] = value * sign;
                }
                table[grid_index * 16 + mask] = entry;
            }
        }
        table
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_iq3_s_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let table = fused_iq3_s_signed_table();
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    let mut acc = _mm_setzero_ps();
    for p in 0..4 {
        let sc = scales[p];
        let db1 = d * (1 + 2 * (sc & 0x0f)) as f32;
        let db2 = d * (1 + 2 * (sc >> 4)) as f32;
        for half in 0..2 {
            let qh_byte = qh[2 * p + half] as usize;
            let base = 64 * p + 32 * half;
            let db = if half == 0 { db1 } else { db2 };
            for l in 0..4 {
                let grid1_index =
                    qs[16 * p + 8 * half + 2 * l] as usize | ((qh_byte << (8 - 2 * l)) & 256);
                let grid2_index =
                    qs[16 * p + 8 * half + 2 * l + 1] as usize | ((qh_byte << (7 - 2 * l)) & 256);
                let sign_byte = signs[8 * p + 4 * half + l];
                let first = &table[grid1_index * 16 + (sign_byte & 0x0f) as usize];
                let second = &table[grid2_index * 16 + (sign_byte >> 4) as usize];
                let out_base = base + 8 * l;
                let w = _mm_set1_ps(db);
                let a = _mm_loadu_ps(first.as_ptr());
                let b = _mm_loadu_ps(input.as_ptr().add(out_base));
                acc = _mm_fmadd_ps(_mm_mul_ps(a, b), w, acc);
                let a = _mm_loadu_ps(second.as_ptr());
                let b = _mm_loadu_ps(input.as_ptr().add(out_base + 4));
                acc = _mm_fmadd_ps(_mm_mul_ps(a, b), w, acc);
            }
        }
    }
    let mut lanes = [0.0f32; 4];
    _mm_storeu_ps(lanes.as_mut_ptr(), acc);
    Ok(lanes.iter().sum())
}

/// Fused inverse-block pseudo-dot for IQ3_S. The result is the dot product of
/// one dequantized IQ3_S block with the matching input slice; no full row is
/// materialized.
pub(crate) fn fused_iq3_s_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 110 || input.len() < 256 {
        return Err(TensorError::BufferTooSmall {
            needed: 110,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime AVX2 feature check above.
            return unsafe { fused_iq3_s_block_dot_avx2(block, input) };
        }
    }
    let table = fused_iq3_s_signed_table();
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    let mut total = 0.0f32;
    for p in 0..4 {
        let sc = scales[p];
        let db1 = d * (1 + 2 * (sc & 0x0f)) as f32;
        let db2 = d * (1 + 2 * (sc >> 4)) as f32;
        for half in 0..2 {
            let qh_byte = qh[2 * p + half] as usize;
            let base = 64 * p + 32 * half;
            let db = if half == 0 { db1 } else { db2 };
            for l in 0..4 {
                let grid1_index =
                    qs[16 * p + 8 * half + 2 * l] as usize | ((qh_byte << (8 - 2 * l)) & 256);
                let grid2_index =
                    qs[16 * p + 8 * half + 2 * l + 1] as usize | ((qh_byte << (7 - 2 * l)) & 256);
                let sign_byte = signs[8 * p + 4 * half + l];
                let first = &table[grid1_index * 16 + (sign_byte & 0x0f) as usize];
                let second = &table[grid2_index * 16 + (sign_byte >> 4) as usize];
                let out_base = base + 8 * l;
                for j in 0..4 {
                    total += db * first[j] * input[out_base + j];
                    total += db * second[j] * input[out_base + j + 4];
                }
            }
        }
    }
    Ok(total)
}

/// Fused inverse-block dot for Q2_0; avoids materializing the dequantized row.
pub(crate) fn fused_q2_0_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 18 || input.len() < 64 {
        return Err(TensorError::BufferTooSmall {
            needed: 18,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { fused_q2_0_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let mut total = 0.0f32;
    for j in 0..64 {
        let q = (block[2 + (j >> 2)] >> (2 * (j & 3))) & 3;
        let value = (q as i32 - 1) as f32 * d;
        total += value * input[j];
    }
    Ok(total)
}

/// Fused inverse-block dot for Q8_0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_q8_0_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let d = f16_to_f32(read_u16_le(block, 0));
    let mut acc = _mm256_setzero_ps();
    for group in 0..4 {
        let bytes = _mm_loadl_epi64(block.as_ptr().add(2 + group * 8) as *const __m128i);
        let ints = _mm256_cvtepi8_epi32(bytes);
        let floats = _mm256_cvtepi32_ps(ints);
        let values = _mm256_loadu_ps(input.as_ptr().add(group * 8));
        acc = _mm256_fmadd_ps(floats, values, acc);
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    Ok(lanes.iter().sum::<f32>() * d)
}

fn fused_signed_grid_table(
    cache: &'static OnceLock<Vec<[f32; 8]>>,
    grids: &[u64],
    _grid_mask: usize,
) -> &'static Vec<[f32; 8]> {
    cache.get_or_init(|| {
        let mut table = vec![[0.0f32; 8]; grids.len() * 256];
        for (grid_index, &word) in grids.iter().enumerate() {
            for signs in 0..256usize {
                let mut entry = [0.0f32; 8];
                for j in 0..8 {
                    let value = ((word >> (8 * j)) & 0xff) as u8 as f32;
                    let sign = if signs & KMASK_IQ2XS[j] as usize != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    entry[j] = value * sign;
                }
                table[grid_index * 256 + signs] = entry;
            }
        }
        table
    })
}

fn fused_iq2_s_grid_table() -> &'static Vec<[f32; 8]> {
    static TABLE: OnceLock<Vec<[f32; 8]>> = OnceLock::new();
    fused_signed_grid_table(&TABLE, &IQ2S_GRID, 1024)
}

fn fused_iq3_xxs_grid_table() -> &'static Vec<[f32; 4]> {
    static TABLE: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![[0.0f32; 4]; IQ3XXS_GRID.len() * 16];
        for (grid_index, &word) in IQ3XXS_GRID.iter().enumerate() {
            for mask in 0..16usize {
                let mut entry = [0.0f32; 4];
                for j in 0..4 {
                    let value = ((word >> (8 * j)) & 0xff) as u8 as f32;
                    let sign = if mask & KMASK_IQ2XS[j] as usize != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    entry[j] = value * sign;
                }
                table[grid_index * 16 + mask] = entry;
            }
        }
        table
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_grid8(
    acc: std::arch::x86_64::__m256,
    table: &[f32; 8],
    input: *const f32,
    scale: f32,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let w = _mm256_set1_ps(scale);
    let a = _mm256_loadu_ps(table.as_ptr());
    let b = _mm256_loadu_ps(input);
    _mm256_fmadd_ps(_mm256_mul_ps(a, b), w, acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_iq2_s_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let table = fused_iq2_s_grid_table();
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    let mut acc = _mm256_setzero_ps();
    for ib32 in 0..8 {
        let sc = scales[ib32];
        let dbs = [
            d * (0.5f32 + (sc & 0x0f) as f32) * 0.25f32,
            d * (0.5f32 + (sc >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let grid_index =
                (qs[4 * ib32 + l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let sign_byte = signs[4 * ib32 + l];
            let base = ib32 * 32 + l * 8;
            let entry = &table[grid_index * 256 + sign_byte as usize];
            acc = accumulate_grid8(acc, entry, input.as_ptr().add(base), dbs[l / 2]);
        }
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    Ok(lanes.iter().sum())
}

/// Fused inverse-block dot for IQ2_S.
pub(crate) fn fused_iq2_s_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 82 || input.len() < 256 {
        return Err(TensorError::BufferTooSmall {
            needed: 82,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { fused_iq2_s_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    let mut total = 0.0f32;
    for ib32 in 0..8 {
        let sc = scales[ib32];
        let dbs = [
            d * (0.5f32 + (sc & 0x0f) as f32) * 0.25f32,
            d * (0.5f32 + (sc >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let grid_index =
                (qs[4 * ib32 + l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[grid_index];
            let sign_byte = signs[4 * ib32 + l];
            let db = dbs[l / 2];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                total += db * iq_grid_u8(grid, j) * iq_sign(sign_byte, j) * input[base + j];
            }
        }
    }
    Ok(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_iq3_xxs_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let table = fused_iq3_xxs_grid_table();
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..98];
    let mut acc = _mm_setzero_ps();
    for ib32 in 0..8 {
        let aux32 = read_u32_le(block, 66 + 4 * ib32);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1_index = qs[8 * ib32 + 2 * l] as usize;
            let grid2_index = qs[8 * ib32 + 2 * l + 1] as usize;
            let base = ib32 * 32 + l * 8;
            let first = &table[grid1_index * 16 + (signs & 0x0f) as usize];
            let second = &table[grid2_index * 16 + (signs >> 4) as usize];
            let w = _mm_set1_ps(db);
            let a = _mm_loadu_ps(first.as_ptr());
            let b = _mm_loadu_ps(input.as_ptr().add(base));
            acc = _mm_fmadd_ps(_mm_mul_ps(a, b), w, acc);
            let a = _mm_loadu_ps(second.as_ptr());
            let b = _mm_loadu_ps(input.as_ptr().add(base + 4));
            acc = _mm_fmadd_ps(_mm_mul_ps(a, b), w, acc);
        }
    }
    let mut lanes = [0.0f32; 4];
    _mm_storeu_ps(lanes.as_mut_ptr(), acc);
    Ok(lanes.iter().sum())
}

/// Fused inverse-block dot for IQ3_XXS.
pub(crate) fn fused_iq3_xxs_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 98 || input.len() < 256 {
        return Err(TensorError::BufferTooSmall {
            needed: 98,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { fused_iq3_xxs_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..98];
    let mut total = 0.0f32;
    for ib32 in 0..8 {
        let aux32 = read_u32_le(block, 66 + 4 * ib32);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
            let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
            let base = ib32 * 32 + l * 8;
            for j in 0..4 {
                total += db * iq3_grid_u8(grid1, j) * iq_sign(signs, j) * input[base + j];
                total += db * iq3_grid_u8(grid2, j) * iq_sign(signs, j + 4) * input[base + j + 4];
            }
        }
    }
    Ok(total)
}

/// Fused inverse-block dot for IQ4_NL.
pub(crate) fn fused_iq4_nl_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 18 || input.len() < 32 {
        return Err(TensorError::BufferTooSmall {
            needed: 18,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { fused_iq4_nl_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let mut total = 0.0f32;
    for j in 0..16 {
        let byte = block[2 + j];
        total += d * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32 * input[j];
        total += d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * input[j + 16];
    }
    Ok(total)
}

/// Fused inverse-block dot for IQ4_XS.
pub(crate) fn fused_iq4_xs_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 136 || input.len() < 256 {
        return Err(TensorError::BufferTooSmall {
            needed: 136,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { fused_iq4_xs_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let scales_h = read_u16_le(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    let mut total = 0.0f32;
    for ib in 0..8 {
        let ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0f) as u16
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        for j in 0..16 {
            let byte = qs[16 * ib + j];
            total += dl * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32 * input[32 * ib + j];
            total += dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * input[32 * ib + 16 + j];
        }
    }
    Ok(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_slice_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = left.len().min(right.len());
    let mut acc = _mm256_setzero_ps();
    let mut index = 0usize;
    while index + 8 <= len {
        let a = _mm256_loadu_ps(left.as_ptr().add(index));
        let b = _mm256_loadu_ps(right.as_ptr().add(index));
        acc = _mm256_fmadd_ps(a, b, acc);
        index += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut total = 0.0f32;
    for lane in lanes {
        total += lane;
    }
    while index < len {
        total += left[index] * right[index];
        index += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_q2_0_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let d = f16_to_f32(read_u16_le(block, 0));
    static TABLE: OnceLock<Vec<[f32; 8]>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = vec![[0.0f32; 8]; 65536];
        for pair in 0..65536usize {
            let low = (pair & 0xff) as u8;
            let high = (pair >> 8) as u8;
            for j in 0..4 {
                let q = (low >> (2 * j)) & 3;
                table[pair][j] = (q as i32 - 1) as f32;
            }
            for j in 0..4 {
                let q = (high >> (2 * j)) & 3;
                table[pair][j + 4] = (q as i32 - 1) as f32;
            }
        }
        table
    });
    let mut acc = _mm256_setzero_ps();
    for pair in 0..8 {
        let index = block[2 + 2 * pair] as usize | ((block[2 + 2 * pair + 1] as usize) << 8);
        let values = _mm256_loadu_ps(table[index].as_ptr());
        let input_values = _mm256_loadu_ps(input.as_ptr().add(pair * 8));
        acc = _mm256_fmadd_ps(values, input_values, acc);
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    Ok(lanes.iter().sum::<f32>() * d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_iq4_nl_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    use std::arch::x86_64::*;
    let d = f16_to_f32(read_u16_le(block, 0));
    static TABLE: OnceLock<[f32; 16]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut values = [0.0f32; 16];
        for (index, &value) in KVALUES_IQ4NL.iter().enumerate() {
            values[index] = value as f32;
        }
        values
    });
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for chunk in 0..2usize {
        let bytes = _mm_loadl_epi64(block.as_ptr().add(2 + chunk * 8) as *const __m128i);
        let values = _mm256_cvtepu8_epi32(bytes);
        let low = _mm256_and_si256(values, _mm256_set1_epi32(0x0f));
        let high = _mm256_srli_epi32(values, 4);
        let low_values = _mm256_i32gather_ps(table.as_ptr(), low, 4);
        let high_values = _mm256_i32gather_ps(table.as_ptr(), high, 4);
        let low_input = _mm256_loadu_ps(input.as_ptr().add(chunk * 8));
        let high_input = _mm256_loadu_ps(input.as_ptr().add(16 + chunk * 8));
        acc0 = _mm256_fmadd_ps(low_values, low_input, acc0);
        acc1 = _mm256_fmadd_ps(high_values, high_input, acc1);
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc0);
    let low_sum: f32 = lanes.iter().sum();
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc1);
    let high_sum: f32 = lanes.iter().sum();
    Ok((low_sum + high_sum) * d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_iq4_xs_block_dot_avx2(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    let d = f16_to_f32(read_u16_le(block, 0));
    let scales_h = read_u16_le(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    let mut total = 0.0f32;
    let mut values = [0.0f32; 32];
    for ib in 0..8 {
        let ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0f) as u16
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        for j in 0..16 {
            let byte = qs[16 * ib + j];
            values[j] = dl * KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32;
            values[j + 16] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
        total += dot_slice_avx2(&values, &input[32 * ib..32 * ib + 32]);
    }
    Ok(total)
}

/// Fused inverse-block dot for Q8_0.
pub(crate) fn fused_q8_0_block_dot(block: &[u8], input: &[f32]) -> Result<f32, TensorError> {
    if block.len() < 34 || input.len() < 32 {
        return Err(TensorError::BufferTooSmall {
            needed: 34,
            actual: block.len().min(input.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime AVX2 feature check above.
            return unsafe { fused_q8_0_block_dot_avx2(block, input) };
        }
    }
    let d = f16_to_f32(read_u16_le(block, 0));
    let mut total = 0.0f32;
    for j in 0..32 {
        total += (block[2 + j] as i8) as f32 * d * input[j];
    }
    Ok(total)
}

const IQ1S_DELTA: f32 = 0.125;

fn dequantize_iq1_s(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    let qs = &block[2..34];
    for ib in 0..8 {
        let qh = read_u16_le(block, 34 + 2 * ib);
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let grid_index = qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
            let grid = IQ1S_GRID[grid_index];
            let base = ib * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = dl * (iq_grid_i8(grid, j) + delta);
            }
        }
    }
}

fn dequantize_iq1_m(block: &[u8], out: &mut [f32]) {
    let sc = [
        read_u16_le(block, 48),
        read_u16_le(block, 50),
        read_u16_le(block, 52),
        read_u16_le(block, 54),
    ];
    let scale_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(scale_bits);
    let qs = &block[0..32];
    let qh = &block[32..48];
    for ib in 0..8 {
        let sc_word = sc[ib / 2];
        let shift = 6 * (ib % 2);
        let dl1 = d * (2 * ((sc_word >> shift) & 0x7) + 1) as f32;
        let dl2 = d * (2 * ((sc_word >> (shift + 3)) & 0x7) + 1) as f32;
        let qh0 = qh[2 * ib] as u16;
        let qh1 = qh[2 * ib + 1] as u16;
        let indexes = [
            qs[4 * ib] as u16 | ((qh0 << 8) & 0x700),
            qs[4 * ib + 1] as u16 | ((qh0 << 4) & 0x700),
            qs[4 * ib + 2] as u16 | ((qh1 << 8) & 0x700),
            qs[4 * ib + 3] as u16 | ((qh1 << 4) & 0x700),
        ];
        let deltas = [
            if qh0 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh0 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh1 & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh1 & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[indexes[l] as usize];
            let base = ib * 32 + l * 8;
            for j in 0..8 {
                out[base + j] = dl * (iq_grid_i8(grid, j) + deltas[l]);
            }
        }
    }
}

fn dequantize_q2_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(read_u16_le(block, 0));
    for j in 0..64 {
        let q = (block[2 + (j >> 2)] >> (2 * (j & 3))) & 3;
        out[j] = (q as i32 - 1) as f32 * d;
    }
}

fn require_rank(
    tensor: &Tensor,
    expected: usize,
    operation: &'static str,
) -> Result<(), TensorError> {
    if tensor.rank() != expected {
        return Err(TensorError::WrongRank {
            operation,
            expected,
            actual: tensor.rank(),
        });
    }
    Ok(())
}

fn require_dtype(
    tensor: &Tensor,
    expected: DType,
    operation: &'static str,
) -> Result<(), TensorError> {
    if tensor.dtype() != expected {
        return Err(TensorError::WrongDtype {
            operation,
            expected,
            actual: tensor.dtype(),
        });
    }
    Ok(())
}

/// F32 matrix-vector product: `matrix` is `[rows, cols]` row-major and `vector` has
/// `cols` elements. Accumulation is single-threaded in ascending column order.
pub fn matvec_f32(matrix: &Tensor, vector: &[f32]) -> Result<F32Buffer, TensorError> {
    require_dtype(matrix, DType::F32, "matvec_f32")?;
    require_rank(matrix, 2, "matvec_f32")?;
    let rows = matrix.shape()[0];
    let cols = matrix.shape()[1];
    if vector.len() != cols {
        return Err(TensorError::DimensionMismatch {
            operation: "matvec_f32",
            left: cols,
            right: vector.len(),
        });
    }
    let values = matrix.dequantize_to_f32()?;
    let mut out = alloc_zeroed_f32(rows)?;
    for (row_index, slot) in out.iter_mut().enumerate() {
        let start = row_index * cols;
        let row = &values.as_slice()[start..start + cols];
        let mut acc = 0.0f32;
        for (&weight, &input) in row.iter().zip(vector) {
            acc += weight * input;
        }
        *slot = acc;
    }
    Ok(F32Buffer::from_vec(out))
}

/// Matrix-vector product for any dtype in this slice.
///
/// F32 delegates to [`matvec_f32`]. Quantized matrices decode one logical row at a
/// time to F32, then use the same scalar dot product; this is a correctness reference,
/// not a fused quantization kernel.
pub fn matvec(matrix: &Tensor, vector: &[f32]) -> Result<F32Buffer, TensorError> {
    if matrix.dtype() == DType::F32 {
        return matvec_f32(matrix, vector);
    }
    require_rank(matrix, 2, "matvec")?;
    let rows = matrix.shape()[0];
    let cols = matrix.shape()[1];
    if vector.len() != cols {
        return Err(TensorError::DimensionMismatch {
            operation: "matvec",
            left: cols,
            right: vector.len(),
        });
    }
    let mut out = alloc_zeroed_f32(rows)?;
    for (row_index, slot) in out.iter_mut().enumerate() {
        let row = matrix.dequantize_row(row_index)?;
        let mut acc = 0.0f32;
        for (&weight, &input) in row.as_slice().iter().zip(vector) {
            acc += weight * input;
        }
        *slot = acc;
    }
    Ok(F32Buffer::from_vec(out))
}

/// Explicit GEMV name for [`matvec`], including quantized inputs.
pub fn gemv(matrix: &Tensor, vector: &[f32]) -> Result<F32Buffer, TensorError> {
    matvec(matrix, vector)
}

fn matmul_general(
    lhs: &Tensor,
    rhs: &Tensor,
    operation: &'static str,
) -> Result<Tensor, TensorError> {
    require_rank(lhs, 2, operation)?;
    require_rank(rhs, 2, operation)?;
    let m = lhs.shape()[0];
    let k = lhs.shape()[1];
    let n = rhs.shape()[1];
    if k != rhs.shape()[0] {
        return Err(TensorError::DimensionMismatch {
            operation,
            left: k,
            right: rhs.shape()[0],
        });
    }
    let left = lhs.dequantize_to_f32()?;
    let right = rhs.dequantize_to_f32()?;
    let left = left.as_slice();
    let right = right.as_slice();
    let output_len = m.checked_mul(n).ok_or(TensorError::ShapeOverflow)?;
    let mut out = alloc_zeroed_f32(output_len)?;
    for i in 0..m {
        let left_row = &left[i * k..(i + 1) * k];
        for j in 0..n {
            let mut acc = 0.0f32;
            for (p, &left_value) in left_row.iter().enumerate() {
                acc += left_value * right[p * n + j];
            }
            out[i * n + j] = acc;
        }
    }
    Tensor::from_f32([m, n], out)
}

/// F32 matrix-matrix product for row-major `[m, k]` and `[k, n]` tensors.
///
/// The result is an F32 tensor of shape `[m, n]`. Each output element accumulates in
/// ascending `k` order, so repeated calls are bit-for-bit deterministic on one build.
pub fn matmul_f32(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    require_dtype(lhs, DType::F32, "matmul_f32")?;
    require_dtype(rhs, DType::F32, "matmul_f32")?;
    matmul_general(lhs, rhs, "matmul_f32")
}

/// Reference GEMM for any supported pair of dtypes.
///
/// Both matrices are decoded to F32 before the deterministic scalar accumulation, and
/// the result is an F32 tensor of shape `[m, n]`. Quantized weights can therefore be
/// multiplied by F32 or F16 activations, or by other quantized matrices, through one
/// reference path; this is not a fused quantized GEMM kernel.
pub fn gemm(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    matmul_general(lhs, rhs, "gemm")
}

/// F16 matrix-matrix reference with F32 accumulation and F32 output.
///
/// Both inputs must be rank-2 F16 tensors shaped `[m, k]` and `[k, n]`. F16 elements
/// are converted with [`f16_to_f32`] before multiplication; the result is an F32
/// tensor of shape `[m, n]`.
pub fn matmul_f16(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    require_dtype(lhs, DType::F16, "matmul_f16")?;
    require_dtype(rhs, DType::F16, "matmul_f16")?;
    matmul_general(lhs, rhs, "matmul_f16")
}

// Codebook from the reference quantization header (baseline 4f07a6b18).
static KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149,
    150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170,
    43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212,
    85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232,
    105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123,
    252, 125, 126, 255,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b2b08,
    0x08080808082b2b2b,
    0x0808080819080819,
    0x0808080819081908,
    0x0808080819190808,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b082b2b,
    0x080808082b2b082b,
    0x0808081908080819,
    0x0808081908081908,
    0x0808081908190808,
    0x0808081908191919,
    0x0808081919080808,
    0x080808192b081908,
    0x080808192b192b08,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b082b082b,
    0x0808082b2b08082b,
    0x0808190808080819,
    0x0808190808081908,
    0x0808190808190808,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819082b08,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x080819082b2b1908,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908082b08,
    0x08081919082b0808,
    0x080819191908192b,
    0x08081919192b2b19,
    0x080819192b080808,
    0x080819192b190819,
    0x0808192b08082b19,
    0x0808192b08190808,
    0x0808192b19080808,
    0x0808192b2b081908,
    0x0808192b2b2b1908,
    0x08082b0808080808,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808191908,
    0x08082b08082b2b08,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b081919082b,
    0x08082b082b082b08,
    0x08082b1908081908,
    0x08082b1919080808,
    0x08082b2b0808082b,
    0x08082b2b08191908,
    0x0819080808080819,
    0x0819080808081908,
    0x0819080808190808,
    0x08190808082b0819,
    0x0819080819080808,
    0x08190808192b0808,
    0x081908082b081908,
    0x081908082b190808,
    0x081908082b191919,
    0x0819081908080808,
    0x0819081908082b08,
    0x08190819082b0808,
    0x0819081919190808,
    0x0819081919192b2b,
    0x081908192b080808,
    0x0819082b082b1908,
    0x0819082b19081919,
    0x0819190808080808,
    0x0819190808082b08,
    0x08191908082b0808,
    0x08191908082b1919,
    0x0819190819082b19,
    0x081919082b080808,
    0x0819191908192b08,
    0x08191919192b082b,
    0x0819192b08080808,
    0x0819192b0819192b,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b0819080808,
    0x08192b082b080819,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b192b2b0808,
    0x08192b2b19190819,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808082b2b,
    0x082b080819081908,
    0x082b0808192b0819,
    0x082b08082b080808,
    0x082b08082b08082b,
    0x082b0819082b2b19,
    0x082b081919082b08,
    0x082b082b08080808,
    0x082b082b0808082b,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b190819080808,
    0x082b19081919192b,
    0x082b191908080808,
    0x082b191919080819,
    0x082b1919192b1908,
    0x082b192b2b190808,
    0x082b2b0808082b08,
    0x082b2b08082b0808,
    0x082b2b082b191908,
    0x082b2b2b19081908,
    0x1908080808080819,
    0x1908080808081908,
    0x1908080808190808,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x1908080819082b08,
    0x190808081919192b,
    0x19080808192b0808,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x19080819082b0808,
    0x19080819192b0819,
    0x190808192b080808,
    0x190808192b081919,
    0x1908082b08080819,
    0x1908082b08190808,
    0x1908082b19082b08,
    0x1908082b1919192b,
    0x1908082b192b2b08,
    0x1908190808080808,
    0x1908190808082b08,
    0x19081908082b0808,
    0x190819082b080808,
    0x190819082b192b19,
    0x190819190819082b,
    0x19081919082b1908,
    0x1908192b08080808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b1908080808,
    0x19082b1919192b08,
    0x19082b19192b0819,
    0x19082b192b08082b,
    0x19082b2b19081919,
    0x19082b2b2b190808,
    0x1919080808080808,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808192b19,
    0x19190808082b0808,
    0x191908082b080808,
    0x191908082b082b08,
    0x1919081908081908,
    0x191908191908082b,
    0x191908192b2b1908,
    0x1919082b2b190819,
    0x191919082b190808,
    0x191919082b19082b,
    0x1919191908082b2b,
    0x1919192b08080819,
    0x1919192b19191908,
    0x19192b0808080808,
    0x19192b0808190819,
    0x19192b0808192b19,
    0x19192b08192b1908,
    0x19192b1919080808,
    0x19192b2b08082b08,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b0808192b2b08,
    0x192b081908080808,
    0x192b081919191919,
    0x192b082b08192b08,
    0x192b082b192b0808,
    0x192b190808080808,
    0x192b190808081919,
    0x192b191908190808,
    0x192b19190819082b,
    0x192b19192b081908,
    0x192b2b081908082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808082b2b,
    0x2b08080819080819,
    0x2b0808082b08082b,
    0x2b08081908081908,
    0x2b08081908192b08,
    0x2b08081919080808,
    0x2b08082b08190819,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b08191908080808,
    0x2b0819191908192b,
    0x2b0819192b191908,
    0x2b08192b08082b19,
    0x2b08192b19080808,
    0x2b08192b192b0808,
    0x2b082b080808082b,
    0x2b082b1908081908,
    0x2b082b2b08190819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b190808082b1908,
    0x2b19080819080808,
    0x2b1908082b2b0819,
    0x2b1908190819192b,
    0x2b1908192b080808,
    0x2b19082b19081919,
    0x2b19190808080808,
    0x2b191908082b082b,
    0x2b19190819081908,
    0x2b19191919190819,
    0x2b192b082b080819,
    0x2b192b19082b0808,
    0x2b2b08080808082b,
    0x2b2b080819190808,
    0x2b2b08082b081919,
    0x2b2b081908082b19,
    0x2b2b082b08080808,
    0x2b2b190808192b08,
    0x2b2b2b0819190808,
    0x2b2b2b1908081908,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ2XS_GRID: [u64; 512] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x080808080819192b,
    0x0808080808192b19,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b1919,
    0x08080808082b2b08,
    0x0808080819080819,
    0x0808080819081908,
    0x080808081908192b,
    0x0808080819082b19,
    0x0808080819190808,
    0x080808081919082b,
    0x0808080819191919,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b081919,
    0x080808082b082b08,
    0x080808082b190819,
    0x080808082b191908,
    0x080808082b192b19,
    0x080808082b2b0808,
    0x0808081908080819,
    0x0808081908081908,
    0x080808190808192b,
    0x0808081908082b19,
    0x0808081908190808,
    0x080808190819082b,
    0x0808081908191919,
    0x0808081908192b08,
    0x0808081908192b2b,
    0x08080819082b0819,
    0x08080819082b1908,
    0x0808081919080808,
    0x080808191908082b,
    0x0808081919081919,
    0x0808081919082b08,
    0x0808081919190819,
    0x0808081919191908,
    0x08080819192b0808,
    0x08080819192b2b08,
    0x080808192b080819,
    0x080808192b081908,
    0x080808192b190808,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b08081919,
    0x0808082b08082b08,
    0x0808082b08190819,
    0x0808082b08191908,
    0x0808082b082b0808,
    0x0808082b19080819,
    0x0808082b19081908,
    0x0808082b19190808,
    0x0808082b19191919,
    0x0808082b2b080808,
    0x0808082b2b082b2b,
    0x0808190808080819,
    0x0808190808081908,
    0x080819080808192b,
    0x0808190808082b19,
    0x0808190808190808,
    0x080819080819082b,
    0x0808190808191919,
    0x0808190808192b08,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819081919,
    0x0808190819082b08,
    0x0808190819190819,
    0x0808190819191908,
    0x080819081919192b,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908081919,
    0x0808191908082b08,
    0x0808191908190819,
    0x0808191908191908,
    0x08081919082b0808,
    0x0808191919080819,
    0x0808191919081908,
    0x0808191919190808,
    0x08081919192b0819,
    0x080819192b080808,
    0x0808192b08080819,
    0x0808192b08081908,
    0x0808192b08190808,
    0x0808192b082b192b,
    0x0808192b19080808,
    0x0808192b1908082b,
    0x0808192b2b081908,
    0x08082b0808080808,
    0x08082b080808082b,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808082b2b,
    0x08082b0808190819,
    0x08082b0808191908,
    0x08082b08082b0808,
    0x08082b08082b1919,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b0819192b08,
    0x08082b082b080808,
    0x08082b082b2b0808,
    0x08082b082b2b2b2b,
    0x08082b1908080819,
    0x08082b1908081908,
    0x08082b1908190808,
    0x08082b1919080808,
    0x08082b192b080819,
    0x08082b192b082b19,
    0x08082b2b08080808,
    0x08082b2b082b0808,
    0x08082b2b082b2b08,
    0x08082b2b2b19192b,
    0x08082b2b2b2b0808,
    0x0819080808080819,
    0x0819080808081908,
    0x081908080808192b,
    0x0819080808082b19,
    0x0819080808190808,
    0x081908080819082b,
    0x0819080808191919,
    0x0819080808192b08,
    0x08190808082b0819,
    0x08190808082b1908,
    0x0819080819080808,
    0x081908081908082b,
    0x0819080819081919,
    0x0819080819082b08,
    0x0819080819190819,
    0x0819080819191908,
    0x08190808192b0808,
    0x08190808192b2b2b,
    0x081908082b080819,
    0x081908082b081908,
    0x081908082b190808,
    0x0819081908080808,
    0x081908190808082b,
    0x0819081908081919,
    0x0819081908082b08,
    0x0819081908190819,
    0x0819081908191908,
    0x08190819082b0808,
    0x0819081919080819,
    0x0819081919081908,
    0x0819081919190808,
    0x081908192b080808,
    0x081908192b191908,
    0x081908192b19192b,
    0x0819082b08080819,
    0x0819082b08081908,
    0x0819082b0808192b,
    0x0819082b08190808,
    0x0819082b19080808,
    0x0819082b192b0808,
    0x0819190808080808,
    0x081919080808082b,
    0x0819190808081919,
    0x0819190808082b08,
    0x0819190808190819,
    0x0819190808191908,
    0x08191908082b0808,
    0x0819190819080819,
    0x0819190819081908,
    0x0819190819082b19,
    0x0819190819190808,
    0x08191908192b1908,
    0x081919082b080808,
    0x0819191908080819,
    0x0819191908081908,
    0x0819191908190808,
    0x0819191919080808,
    0x0819192b08080808,
    0x0819192b08191908,
    0x0819192b19082b19,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b080819082b,
    0x08192b0819080808,
    0x08192b0819191908,
    0x08192b082b08192b,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b19192b192b,
    0x08192b2b19190819,
    0x08192b2b2b2b2b19,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808081919,
    0x082b080808082b08,
    0x082b080808082b2b,
    0x082b080808190819,
    0x082b080808191908,
    0x082b0808082b0808,
    0x082b080819080819,
    0x082b080819081908,
    0x082b080819190808,
    0x082b08082b080808,
    0x082b08082b2b0808,
    0x082b081908080819,
    0x082b081908081908,
    0x082b081908190808,
    0x082b081919080808,
    0x082b081919082b08,
    0x082b0819192b1919,
    0x082b082b08080808,
    0x082b082b082b082b,
    0x082b082b2b080808,
    0x082b082b2b2b2b08,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b1908082b2b19,
    0x082b190819080808,
    0x082b191908080808,
    0x082b191919080819,
    0x082b19191919082b,
    0x082b19192b192b19,
    0x082b192b08080819,
    0x082b192b08192b2b,
    0x082b192b2b2b192b,
    0x082b2b0808080808,
    0x082b2b0808082b08,
    0x082b2b0808082b2b,
    0x082b2b08082b0808,
    0x082b2b0819191919,
    0x082b2b082b082b08,
    0x082b2b082b2b082b,
    0x082b2b19192b2b08,
    0x082b2b192b190808,
    0x082b2b2b08082b08,
    0x082b2b2b082b0808,
    0x082b2b2b2b08082b,
    0x082b2b2b2b082b08,
    0x082b2b2b2b082b2b,
    0x1908080808080819,
    0x1908080808081908,
    0x190808080808192b,
    0x1908080808082b19,
    0x1908080808190808,
    0x190808080819082b,
    0x1908080808191919,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x190808081908082b,
    0x1908080819081919,
    0x1908080819082b08,
    0x1908080819082b2b,
    0x1908080819190819,
    0x1908080819191908,
    0x19080808192b0808,
    0x19080808192b1919,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x190808190808082b,
    0x1908081908081919,
    0x1908081908082b08,
    0x1908081908190819,
    0x1908081908191908,
    0x19080819082b0808,
    0x1908081919080819,
    0x1908081919081908,
    0x1908081919190808,
    0x190808192b080808,
    0x190808192b081919,
    0x190808192b2b082b,
    0x1908082b08080819,
    0x1908082b08081908,
    0x1908082b08190808,
    0x1908082b0819082b,
    0x1908082b082b2b19,
    0x1908082b19080808,
    0x1908190808080808,
    0x190819080808082b,
    0x1908190808081919,
    0x1908190808082b08,
    0x1908190808190819,
    0x1908190808191908,
    0x1908190808192b19,
    0x19081908082b0808,
    0x1908190819080819,
    0x1908190819081908,
    0x1908190819190808,
    0x190819082b080808,
    0x190819082b191908,
    0x1908191908080819,
    0x1908191908081908,
    0x1908191908190808,
    0x19081919082b1908,
    0x1908191919080808,
    0x190819192b192b2b,
    0x1908192b08080808,
    0x1908192b08082b2b,
    0x1908192b19081908,
    0x1908192b19190808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b0819191908,
    0x19082b08192b082b,
    0x19082b1908080808,
    0x19082b1908190819,
    0x19082b1919081908,
    0x19082b1919190808,
    0x19082b19192b2b19,
    0x19082b2b08081908,
    0x1919080808080808,
    0x191908080808082b,
    0x1919080808081919,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808191908,
    0x19190808082b0808,
    0x19190808082b2b08,
    0x1919080819080819,
    0x1919080819081908,
    0x1919080819190808,
    0x191908082b080808,
    0x1919081908080819,
    0x1919081908081908,
    0x1919081908190808,
    0x1919081908191919,
    0x1919081919080808,
    0x191908191908082b,
    0x1919082b08080808,
    0x1919082b19081908,
    0x1919082b2b2b2b2b,
    0x1919190808080819,
    0x1919190808081908,
    0x1919190808190808,
    0x19191908082b0819,
    0x1919190819080808,
    0x19191908192b0808,
    0x191919082b080819,
    0x191919082b2b0819,
    0x1919191908080808,
    0x1919191908082b08,
    0x191919192b080808,
    0x191919192b082b08,
    0x1919192b082b0819,
    0x1919192b192b2b08,
    0x1919192b2b2b0819,
    0x19192b0808080808,
    0x19192b0808191908,
    0x19192b0819080819,
    0x19192b0819190808,
    0x19192b082b192b19,
    0x19192b1908192b2b,
    0x19192b1919080808,
    0x19192b191908082b,
    0x19192b2b2b081919,
    0x192b080808080819,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b080819191908,
    0x192b0808192b082b,
    0x192b08082b08192b,
    0x192b08082b2b2b19,
    0x192b081908080808,
    0x192b082b082b1908,
    0x192b082b19082b2b,
    0x192b082b2b19082b,
    0x192b190808080808,
    0x192b19080819192b,
    0x192b191908190808,
    0x192b191919080808,
    0x192b191919081919,
    0x192b19192b2b1908,
    0x192b2b0808080819,
    0x192b2b08192b2b2b,
    0x192b2b19082b1919,
    0x192b2b2b0808192b,
    0x192b2b2b19191908,
    0x192b2b2b192b082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808081919,
    0x2b08080808082b08,
    0x2b08080808190819,
    0x2b08080808191908,
    0x2b080808082b0808,
    0x2b080808082b2b2b,
    0x2b08080819080819,
    0x2b08080819081908,
    0x2b08080819190808,
    0x2b0808082b080808,
    0x2b0808082b08082b,
    0x2b0808082b2b2b08,
    0x2b0808082b2b2b2b,
    0x2b08081908080819,
    0x2b08081908081908,
    0x2b0808190808192b,
    0x2b08081908190808,
    0x2b08081919080808,
    0x2b08081919190819,
    0x2b08081919192b19,
    0x2b08082b08080808,
    0x2b08082b082b0808,
    0x2b08082b2b080808,
    0x2b08082b2b08082b,
    0x2b08082b2b2b0808,
    0x2b08082b2b2b2b08,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b0819080819082b,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b0819082b082b19,
    0x2b08191908080808,
    0x2b08191919081908,
    0x2b0819192b2b1919,
    0x2b08192b08192b08,
    0x2b08192b192b2b2b,
    0x2b082b0808080808,
    0x2b082b0808082b08,
    0x2b082b08082b1919,
    0x2b082b0819192b2b,
    0x2b082b082b080808,
    0x2b082b082b08082b,
    0x2b082b082b2b2b08,
    0x2b082b190808192b,
    0x2b082b2b082b082b,
    0x2b082b2b2b080808,
    0x2b082b2b2b082b08,
    0x2b082b2b2b19192b,
    0x2b082b2b2b2b2b08,
    0x2b19080808080819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b19080819080808,
    0x2b1908081919192b,
    0x2b1908082b081908,
    0x2b19081908080808,
    0x2b190819082b082b,
    0x2b190819192b1908,
    0x2b19082b1919192b,
    0x2b19082b2b082b19,
    0x2b19190808080808,
    0x2b19190808081919,
    0x2b19190819081908,
    0x2b19190819190808,
    0x2b19190819192b08,
    0x2b191919082b2b19,
    0x2b1919192b190808,
    0x2b1919192b19082b,
    0x2b19192b19080819,
    0x2b192b0819190819,
    0x2b192b082b2b192b,
    0x2b192b1919082b19,
    0x2b192b2b08191919,
    0x2b192b2b192b0808,
    0x2b2b080808080808,
    0x2b2b08080808082b,
    0x2b2b080808082b08,
    0x2b2b080808082b2b,
    0x2b2b0808082b0808,
    0x2b2b0808082b2b2b,
    0x2b2b08082b2b0808,
    0x2b2b081919190819,
    0x2b2b081919192b19,
    0x2b2b08192b2b192b,
    0x2b2b082b08080808,
    0x2b2b082b0808082b,
    0x2b2b082b08082b08,
    0x2b2b082b082b2b2b,
    0x2b2b082b2b080808,
    0x2b2b082b2b2b0808,
    0x2b2b190819080808,
    0x2b2b19082b191919,
    0x2b2b192b192b1919,
    0x2b2b192b2b192b08,
    0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808,
    0x2b2b2b08082b082b,
    0x2b2b2b08082b2b08,
    0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08,
    0x2b2b2b1908081908,
    0x2b2b2b192b081908,
    0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08,
    0x2b2b2b2b082b2b2b,
    0x2b2b2b2b2b190819,
    0x2b2b2b2b2b2b2b2b,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ2S_GRID: [u64; 1024] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x080808080819192b,
    0x0808080808192b19,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b1919,
    0x08080808082b2b08,
    0x0808080819080819,
    0x0808080819081908,
    0x080808081908192b,
    0x0808080819082b19,
    0x0808080819190808,
    0x080808081919082b,
    0x0808080819191919,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x08080808192b192b,
    0x08080808192b2b19,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b081919,
    0x080808082b082b08,
    0x080808082b190819,
    0x080808082b191908,
    0x080808082b2b0808,
    0x080808082b2b1919,
    0x080808082b2b2b2b,
    0x0808081908080819,
    0x0808081908081908,
    0x080808190808192b,
    0x0808081908082b19,
    0x0808081908190808,
    0x080808190819082b,
    0x0808081908191919,
    0x0808081908192b08,
    0x08080819082b0819,
    0x08080819082b1908,
    0x0808081919080808,
    0x080808191908082b,
    0x0808081919081919,
    0x0808081919082b08,
    0x0808081919190819,
    0x0808081919191908,
    0x080808191919192b,
    0x0808081919192b19,
    0x08080819192b0808,
    0x08080819192b1919,
    0x08080819192b2b08,
    0x080808192b080819,
    0x080808192b081908,
    0x080808192b190808,
    0x080808192b19082b,
    0x080808192b191919,
    0x080808192b2b0819,
    0x080808192b2b1908,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b08081919,
    0x0808082b08082b08,
    0x0808082b08190819,
    0x0808082b08191908,
    0x0808082b082b0808,
    0x0808082b082b2b2b,
    0x0808082b19080819,
    0x0808082b19081908,
    0x0808082b1908192b,
    0x0808082b19082b19,
    0x0808082b19190808,
    0x0808082b19191919,
    0x0808082b2b080808,
    0x0808082b2b081919,
    0x0808082b2b082b2b,
    0x0808082b2b191908,
    0x0808082b2b2b082b,
    0x0808190808080819,
    0x0808190808081908,
    0x080819080808192b,
    0x0808190808082b19,
    0x0808190808190808,
    0x080819080819082b,
    0x0808190808191919,
    0x0808190808192b08,
    0x08081908082b0819,
    0x08081908082b1908,
    0x08081908082b192b,
    0x08081908082b2b19,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819081919,
    0x0808190819082b08,
    0x0808190819082b2b,
    0x0808190819190819,
    0x0808190819191908,
    0x080819081919192b,
    0x0808190819192b19,
    0x08081908192b0808,
    0x08081908192b082b,
    0x08081908192b1919,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b08192b,
    0x080819082b082b19,
    0x080819082b190808,
    0x080819082b191919,
    0x080819082b192b08,
    0x080819082b2b0819,
    0x080819082b2b1908,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908081919,
    0x0808191908082b08,
    0x0808191908082b2b,
    0x0808191908190819,
    0x0808191908191908,
    0x080819190819192b,
    0x0808191908192b19,
    0x08081919082b0808,
    0x08081919082b1919,
    0x08081919082b2b08,
    0x0808191919080819,
    0x0808191919081908,
    0x080819191908192b,
    0x0808191919082b19,
    0x0808191919190808,
    0x080819191919082b,
    0x0808191919191919,
    0x0808191919192b08,
    0x08081919192b0819,
    0x08081919192b1908,
    0x080819192b080808,
    0x080819192b08082b,
    0x080819192b081919,
    0x080819192b082b08,
    0x080819192b190819,
    0x080819192b191908,
    0x080819192b2b0808,
    0x0808192b08080819,
    0x0808192b08081908,
    0x0808192b0808192b,
    0x0808192b08082b19,
    0x0808192b08190808,
    0x0808192b08191919,
    0x0808192b19080808,
    0x0808192b19081919,
    0x0808192b19082b08,
    0x0808192b19190819,
    0x0808192b19191908,
    0x0808192b192b0808,
    0x0808192b2b080819,
    0x0808192b2b081908,
    0x0808192b2b190808,
    0x08082b0808080808,
    0x08082b080808082b,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808190819,
    0x08082b0808191908,
    0x08082b080819192b,
    0x08082b0808192b19,
    0x08082b08082b0808,
    0x08082b08082b1919,
    0x08082b08082b2b2b,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b081908192b,
    0x08082b0819082b19,
    0x08082b0819190808,
    0x08082b081919082b,
    0x08082b0819191919,
    0x08082b0819192b08,
    0x08082b08192b0819,
    0x08082b08192b1908,
    0x08082b082b080808,
    0x08082b082b081919,
    0x08082b082b191908,
    0x08082b082b2b2b2b,
    0x08082b1908080819,
    0x08082b1908081908,
    0x08082b1908190808,
    0x08082b190819082b,
    0x08082b1908191919,
    0x08082b1908192b08,
    0x08082b19082b0819,
    0x08082b1919080808,
    0x08082b1919081919,
    0x08082b1919082b08,
    0x08082b1919190819,
    0x08082b1919191908,
    0x08082b19192b0808,
    0x08082b192b080819,
    0x08082b192b190808,
    0x08082b2b08080808,
    0x08082b2b08190819,
    0x08082b2b08191908,
    0x08082b2b082b082b,
    0x08082b2b082b2b08,
    0x08082b2b082b2b2b,
    0x08082b2b19190808,
    0x08082b2b2b192b19,
    0x0819080808080819,
    0x0819080808081908,
    0x081908080808192b,
    0x0819080808082b19,
    0x0819080808190808,
    0x081908080819082b,
    0x0819080808191919,
    0x0819080808192b08,
    0x08190808082b0819,
    0x08190808082b1908,
    0x08190808082b192b,
    0x0819080819080808,
    0x081908081908082b,
    0x0819080819081919,
    0x0819080819082b08,
    0x0819080819190819,
    0x0819080819191908,
    0x081908081919192b,
    0x0819080819192b19,
    0x08190808192b0808,
    0x08190808192b082b,
    0x08190808192b1919,
    0x08190808192b2b08,
    0x081908082b080819,
    0x081908082b081908,
    0x081908082b08192b,
    0x081908082b190808,
    0x081908082b191919,
    0x081908082b192b08,
    0x081908082b2b0819,
    0x081908082b2b1908,
    0x0819081908080808,
    0x081908190808082b,
    0x0819081908081919,
    0x0819081908082b08,
    0x0819081908082b2b,
    0x0819081908190819,
    0x0819081908191908,
    0x081908190819192b,
    0x0819081908192b19,
    0x08190819082b0808,
    0x08190819082b082b,
    0x08190819082b1919,
    0x08190819082b2b08,
    0x0819081919080819,
    0x0819081919081908,
    0x081908191908192b,
    0x0819081919082b19,
    0x0819081919190808,
    0x081908191919082b,
    0x0819081919191919,
    0x0819081919192b08,
    0x08190819192b0819,
    0x08190819192b1908,
    0x081908192b080808,
    0x081908192b08082b,
    0x081908192b081919,
    0x081908192b082b08,
    0x081908192b190819,
    0x081908192b191908,
    0x0819082b08080819,
    0x0819082b08081908,
    0x0819082b08082b19,
    0x0819082b08190808,
    0x0819082b08191919,
    0x0819082b082b0819,
    0x0819082b082b1908,
    0x0819082b19080808,
    0x0819082b19081919,
    0x0819082b19190819,
    0x0819082b19191908,
    0x0819082b2b080819,
    0x0819082b2b081908,
    0x0819082b2b190808,
    0x0819190808080808,
    0x081919080808082b,
    0x0819190808081919,
    0x0819190808082b08,
    0x0819190808190819,
    0x0819190808191908,
    0x081919080819192b,
    0x0819190808192b19,
    0x08191908082b0808,
    0x08191908082b1919,
    0x08191908082b2b08,
    0x0819190819080819,
    0x0819190819081908,
    0x081919081908192b,
    0x0819190819082b19,
    0x0819190819190808,
    0x081919081919082b,
    0x0819190819191919,
    0x0819190819192b08,
    0x08191908192b0819,
    0x08191908192b1908,
    0x081919082b080808,
    0x081919082b08082b,
    0x081919082b081919,
    0x081919082b082b08,
    0x081919082b190819,
    0x081919082b191908,
    0x081919082b2b0808,
    0x0819191908080819,
    0x0819191908081908,
    0x081919190808192b,
    0x0819191908082b19,
    0x0819191908190808,
    0x081919190819082b,
    0x0819191908191919,
    0x0819191908192b08,
    0x08191919082b0819,
    0x08191919082b1908,
    0x0819191919080808,
    0x081919191908082b,
    0x0819191919081919,
    0x0819191919082b08,
    0x0819191919190819,
    0x0819191919191908,
    0x08191919192b0808,
    0x081919192b080819,
    0x081919192b081908,
    0x081919192b190808,
    0x0819192b08080808,
    0x0819192b08081919,
    0x0819192b08082b08,
    0x0819192b08190819,
    0x0819192b08191908,
    0x0819192b082b0808,
    0x0819192b19080819,
    0x0819192b19081908,
    0x0819192b19190808,
    0x0819192b2b080808,
    0x0819192b2b2b2b2b,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b080808192b,
    0x08192b0808082b19,
    0x08192b0808190808,
    0x08192b0808191919,
    0x08192b0808192b08,
    0x08192b08082b0819,
    0x08192b0819080808,
    0x08192b081908082b,
    0x08192b0819081919,
    0x08192b0819082b08,
    0x08192b0819190819,
    0x08192b0819191908,
    0x08192b08192b0808,
    0x08192b082b080819,
    0x08192b082b081908,
    0x08192b1908080808,
    0x08192b190808082b,
    0x08192b1908081919,
    0x08192b1908082b08,
    0x08192b1908190819,
    0x08192b1908191908,
    0x08192b19082b0808,
    0x08192b1919080819,
    0x08192b1919081908,
    0x08192b1919190808,
    0x08192b19192b2b19,
    0x08192b192b2b082b,
    0x08192b2b08081908,
    0x08192b2b08190808,
    0x08192b2b19080808,
    0x08192b2b1919192b,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808081919,
    0x082b080808082b08,
    0x082b080808190819,
    0x082b080808191908,
    0x082b08080819192b,
    0x082b080808192b19,
    0x082b0808082b0808,
    0x082b0808082b1919,
    0x082b0808082b2b2b,
    0x082b080819080819,
    0x082b080819081908,
    0x082b080819190808,
    0x082b08081919082b,
    0x082b080819191919,
    0x082b0808192b1908,
    0x082b08082b080808,
    0x082b08082b082b2b,
    0x082b08082b191908,
    0x082b08082b2b2b2b,
    0x082b081908080819,
    0x082b081908081908,
    0x082b081908190808,
    0x082b08190819082b,
    0x082b081908191919,
    0x082b0819082b0819,
    0x082b081919080808,
    0x082b08191908082b,
    0x082b081919081919,
    0x082b081919190819,
    0x082b081919191908,
    0x082b0819192b0808,
    0x082b08192b080819,
    0x082b08192b081908,
    0x082b08192b190808,
    0x082b082b08080808,
    0x082b082b08082b2b,
    0x082b082b082b082b,
    0x082b082b082b2b08,
    0x082b082b082b2b2b,
    0x082b082b19081908,
    0x082b082b19190808,
    0x082b082b2b082b08,
    0x082b082b2b082b2b,
    0x082b082b2b2b2b08,
    0x082b190808080819,
    0x082b190808081908,
    0x082b19080808192b,
    0x082b190808082b19,
    0x082b190808190808,
    0x082b190808191919,
    0x082b190808192b08,
    0x082b1908082b0819,
    0x082b1908082b1908,
    0x082b190819080808,
    0x082b19081908082b,
    0x082b190819081919,
    0x082b190819082b08,
    0x082b190819190819,
    0x082b190819191908,
    0x082b1908192b0808,
    0x082b19082b080819,
    0x082b19082b081908,
    0x082b19082b190808,
    0x082b191908080808,
    0x082b191908081919,
    0x082b191908082b08,
    0x082b191908190819,
    0x082b191908191908,
    0x082b1919082b0808,
    0x082b191919080819,
    0x082b191919081908,
    0x082b191919190808,
    0x082b1919192b192b,
    0x082b19192b080808,
    0x082b192b08080819,
    0x082b192b08081908,
    0x082b192b08190808,
    0x082b192b19080808,
    0x082b192b19192b19,
    0x082b2b0808080808,
    0x082b2b0808081919,
    0x082b2b0808190819,
    0x082b2b0808191908,
    0x082b2b0819080819,
    0x082b2b0819081908,
    0x082b2b0819190808,
    0x082b2b082b082b2b,
    0x082b2b082b2b2b2b,
    0x082b2b1908080819,
    0x082b2b1908081908,
    0x082b2b1908190808,
    0x082b2b192b191919,
    0x082b2b2b08082b2b,
    0x082b2b2b082b082b,
    0x082b2b2b192b1908,
    0x082b2b2b2b082b08,
    0x082b2b2b2b082b2b,
    0x1908080808080819,
    0x1908080808081908,
    0x190808080808192b,
    0x1908080808082b19,
    0x1908080808190808,
    0x190808080819082b,
    0x1908080808191919,
    0x1908080808192b08,
    0x1908080808192b2b,
    0x19080808082b0819,
    0x19080808082b1908,
    0x19080808082b192b,
    0x1908080819080808,
    0x190808081908082b,
    0x1908080819081919,
    0x1908080819082b08,
    0x1908080819082b2b,
    0x1908080819190819,
    0x1908080819191908,
    0x190808081919192b,
    0x1908080819192b19,
    0x19080808192b0808,
    0x19080808192b082b,
    0x19080808192b1919,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x190808082b191919,
    0x190808082b192b08,
    0x190808082b2b0819,
    0x190808082b2b1908,
    0x1908081908080808,
    0x190808190808082b,
    0x1908081908081919,
    0x1908081908082b08,
    0x1908081908190819,
    0x1908081908191908,
    0x190808190819192b,
    0x1908081908192b19,
    0x19080819082b0808,
    0x19080819082b082b,
    0x19080819082b1919,
    0x1908081919080819,
    0x1908081919081908,
    0x190808191908192b,
    0x1908081919082b19,
    0x1908081919190808,
    0x190808191919082b,
    0x1908081919191919,
    0x1908081919192b08,
    0x19080819192b0819,
    0x19080819192b1908,
    0x190808192b080808,
    0x190808192b08082b,
    0x190808192b081919,
    0x190808192b082b08,
    0x190808192b190819,
    0x190808192b191908,
    0x190808192b2b0808,
    0x1908082b08080819,
    0x1908082b08081908,
    0x1908082b08190808,
    0x1908082b0819082b,
    0x1908082b08191919,
    0x1908082b08192b08,
    0x1908082b082b1908,
    0x1908082b19080808,
    0x1908082b19081919,
    0x1908082b19082b08,
    0x1908082b19190819,
    0x1908082b19191908,
    0x1908082b192b0808,
    0x1908082b2b080819,
    0x1908082b2b081908,
    0x1908190808080808,
    0x190819080808082b,
    0x1908190808081919,
    0x1908190808082b08,
    0x1908190808082b2b,
    0x1908190808190819,
    0x1908190808191908,
    0x190819080819192b,
    0x1908190808192b19,
    0x19081908082b0808,
    0x19081908082b082b,
    0x19081908082b1919,
    0x19081908082b2b08,
    0x1908190819080819,
    0x1908190819081908,
    0x190819081908192b,
    0x1908190819082b19,
    0x1908190819190808,
    0x190819081919082b,
    0x1908190819191919,
    0x1908190819192b08,
    0x19081908192b0819,
    0x19081908192b1908,
    0x190819082b080808,
    0x190819082b08082b,
    0x190819082b081919,
    0x190819082b082b08,
    0x190819082b190819,
    0x190819082b191908,
    0x190819082b2b0808,
    0x1908191908080819,
    0x1908191908081908,
    0x190819190808192b,
    0x1908191908082b19,
    0x1908191908190808,
    0x190819190819082b,
    0x1908191908191919,
    0x1908191908192b08,
    0x19081919082b0819,
    0x19081919082b1908,
    0x1908191919080808,
    0x190819191908082b,
    0x1908191919081919,
    0x1908191919082b08,
    0x1908191919190819,
    0x1908191919191908,
    0x19081919192b0808,
    0x19081919192b2b2b,
    0x190819192b080819,
    0x190819192b081908,
    0x190819192b190808,
    0x1908192b08080808,
    0x1908192b0808082b,
    0x1908192b08081919,
    0x1908192b08082b08,
    0x1908192b08190819,
    0x1908192b08191908,
    0x1908192b082b0808,
    0x1908192b19080819,
    0x1908192b19081908,
    0x1908192b19190808,
    0x1908192b2b080808,
    0x1908192b2b2b1919,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808082b19,
    0x19082b0808190808,
    0x19082b080819082b,
    0x19082b0808191919,
    0x19082b0808192b08,
    0x19082b08082b0819,
    0x19082b08082b1908,
    0x19082b0819080808,
    0x19082b081908082b,
    0x19082b0819081919,
    0x19082b0819082b08,
    0x19082b0819190819,
    0x19082b0819191908,
    0x19082b08192b0808,
    0x19082b082b081908,
    0x19082b082b190808,
    0x19082b1908080808,
    0x19082b190808082b,
    0x19082b1908081919,
    0x19082b1908082b08,
    0x19082b1908190819,
    0x19082b1908191908,
    0x19082b19082b0808,
    0x19082b1919080819,
    0x19082b1919081908,
    0x19082b1919190808,
    0x19082b192b080808,
    0x19082b192b19192b,
    0x19082b2b08080819,
    0x19082b2b08081908,
    0x19082b2b08190808,
    0x19082b2b19080808,
    0x1919080808080808,
    0x191908080808082b,
    0x1919080808081919,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808191908,
    0x191908080819192b,
    0x1919080808192b19,
    0x19190808082b0808,
    0x19190808082b082b,
    0x19190808082b1919,
    0x19190808082b2b08,
    0x1919080819080819,
    0x1919080819081908,
    0x191908081908192b,
    0x1919080819082b19,
    0x1919080819190808,
    0x191908081919082b,
    0x1919080819191919,
    0x1919080819192b08,
    0x19190808192b0819,
    0x19190808192b1908,
    0x191908082b080808,
    0x191908082b08082b,
    0x191908082b081919,
    0x191908082b082b08,
    0x191908082b190819,
    0x191908082b191908,
    0x1919081908080819,
    0x1919081908081908,
    0x191908190808192b,
    0x1919081908082b19,
    0x1919081908190808,
    0x191908190819082b,
    0x1919081908191919,
    0x1919081908192b08,
    0x19190819082b0819,
    0x19190819082b1908,
    0x1919081919080808,
    0x191908191908082b,
    0x1919081919081919,
    0x1919081919082b08,
    0x1919081919190819,
    0x1919081919191908,
    0x19190819192b0808,
    0x191908192b080819,
    0x191908192b081908,
    0x191908192b190808,
    0x1919082b08080808,
    0x1919082b08081919,
    0x1919082b08082b08,
    0x1919082b08190819,
    0x1919082b08191908,
    0x1919082b082b0808,
    0x1919082b19080819,
    0x1919082b19081908,
    0x1919082b19190808,
    0x1919082b192b2b19,
    0x1919082b2b080808,
    0x1919190808080819,
    0x1919190808081908,
    0x191919080808192b,
    0x1919190808082b19,
    0x1919190808190808,
    0x191919080819082b,
    0x1919190808191919,
    0x1919190808192b08,
    0x19191908082b0819,
    0x19191908082b1908,
    0x1919190819080808,
    0x191919081908082b,
    0x1919190819081919,
    0x1919190819082b08,
    0x1919190819190819,
    0x1919190819191908,
    0x19191908192b0808,
    0x191919082b080819,
    0x191919082b081908,
    0x191919082b190808,
    0x1919191908080808,
    0x191919190808082b,
    0x1919191908081919,
    0x1919191908082b08,
    0x1919191908190819,
    0x1919191908191908,
    0x19191919082b0808,
    0x1919191919080819,
    0x1919191919081908,
    0x1919191919190808,
    0x191919192b080808,
    0x1919192b08080819,
    0x1919192b08081908,
    0x1919192b08190808,
    0x1919192b082b192b,
    0x1919192b19080808,
    0x19192b0808080808,
    0x19192b080808082b,
    0x19192b0808081919,
    0x19192b0808082b08,
    0x19192b0808190819,
    0x19192b0808191908,
    0x19192b08082b0808,
    0x19192b0819080819,
    0x19192b0819081908,
    0x19192b0819190808,
    0x19192b0819192b2b,
    0x19192b082b080808,
    0x19192b1908080819,
    0x19192b1908081908,
    0x19192b1908190808,
    0x19192b1919080808,
    0x19192b2b08080808,
    0x19192b2b08192b19,
    0x19192b2b2b081919,
    0x19192b2b2b2b2b08,
    0x192b080808080819,
    0x192b080808081908,
    0x192b08080808192b,
    0x192b080808190808,
    0x192b08080819082b,
    0x192b080808191919,
    0x192b080808192b08,
    0x192b0808082b0819,
    0x192b0808082b1908,
    0x192b080819080808,
    0x192b080819081919,
    0x192b080819082b08,
    0x192b080819190819,
    0x192b080819191908,
    0x192b0808192b0808,
    0x192b08082b081908,
    0x192b08082b190808,
    0x192b081908080808,
    0x192b08190808082b,
    0x192b081908081919,
    0x192b081908082b08,
    0x192b081908190819,
    0x192b081908191908,
    0x192b0819082b0808,
    0x192b081919080819,
    0x192b081919081908,
    0x192b081919190808,
    0x192b08192b080808,
    0x192b08192b192b19,
    0x192b082b08081908,
    0x192b082b08190808,
    0x192b082b19080808,
    0x192b082b1919192b,
    0x192b082b2b2b0819,
    0x192b190808080808,
    0x192b190808081919,
    0x192b190808082b08,
    0x192b190808190819,
    0x192b190808191908,
    0x192b1908082b0808,
    0x192b190819080819,
    0x192b190819081908,
    0x192b190819190808,
    0x192b19082b080808,
    0x192b191908080819,
    0x192b191908081908,
    0x192b191908190808,
    0x192b191919080808,
    0x192b191919082b2b,
    0x192b1919192b2b08,
    0x192b19192b19082b,
    0x192b192b08080808,
    0x192b192b2b191908,
    0x192b2b0808080819,
    0x192b2b0808081908,
    0x192b2b0808190808,
    0x192b2b08192b1919,
    0x192b2b082b192b08,
    0x192b2b1908080808,
    0x192b2b19082b2b2b,
    0x192b2b2b1908082b,
    0x192b2b2b2b2b0819,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808081919,
    0x2b08080808082b08,
    0x2b08080808190819,
    0x2b08080808191908,
    0x2b08080808192b19,
    0x2b080808082b0808,
    0x2b080808082b1919,
    0x2b08080819080819,
    0x2b08080819081908,
    0x2b08080819190808,
    0x2b0808081919082b,
    0x2b08080819191919,
    0x2b08080819192b08,
    0x2b080808192b0819,
    0x2b0808082b080808,
    0x2b0808082b081919,
    0x2b0808082b190819,
    0x2b0808082b191908,
    0x2b08081908080819,
    0x2b08081908081908,
    0x2b08081908082b19,
    0x2b08081908190808,
    0x2b0808190819082b,
    0x2b08081908191919,
    0x2b08081908192b08,
    0x2b080819082b0819,
    0x2b080819082b1908,
    0x2b08081919080808,
    0x2b0808191908082b,
    0x2b08081919081919,
    0x2b08081919082b08,
    0x2b08081919190819,
    0x2b08081919191908,
    0x2b0808192b080819,
    0x2b0808192b081908,
    0x2b0808192b190808,
    0x2b0808192b2b2b19,
    0x2b08082b08080808,
    0x2b08082b08081919,
    0x2b08082b08082b2b,
    0x2b08082b08190819,
    0x2b08082b08191908,
    0x2b08082b19080819,
    0x2b08082b19081908,
    0x2b08082b19190808,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b0819080808192b,
    0x2b08190808082b19,
    0x2b08190808190808,
    0x2b0819080819082b,
    0x2b08190808191919,
    0x2b08190808192b08,
    0x2b081908082b0819,
    0x2b08190819080808,
    0x2b0819081908082b,
    0x2b08190819081919,
    0x2b08190819082b08,
    0x2b08190819190819,
    0x2b08190819191908,
    0x2b081908192b0808,
    0x2b0819082b080819,
    0x2b0819082b081908,
    0x2b0819082b190808,
    0x2b08191908080808,
    0x2b0819190808082b,
    0x2b08191908081919,
    0x2b08191908082b08,
    0x2b08191908190819,
    0x2b08191908191908,
    0x2b081919082b0808,
    0x2b08191919080819,
    0x2b08191919081908,
    0x2b08191919190808,
    0x2b0819192b080808,
    0x2b0819192b082b2b,
    0x2b08192b08080819,
    0x2b08192b08081908,
    0x2b08192b08190808,
    0x2b08192b082b2b19,
    0x2b08192b19080808,
    0x2b082b0808080808,
    0x2b082b0808081919,
    0x2b082b0808190819,
    0x2b082b0808191908,
    0x2b082b0819080819,
    0x2b082b0819081908,
    0x2b082b0819190808,
    0x2b082b082b2b082b,
    0x2b082b1908080819,
    0x2b082b1908081908,
    0x2b082b1919080808,
    0x2b082b19192b1919,
    0x2b082b2b082b082b,
    0x2b082b2b19192b08,
    0x2b082b2b19192b2b,
    0x2b082b2b2b08082b,
    0x2b082b2b2b2b082b,
    0x2b19080808080819,
    0x2b19080808081908,
    0x2b19080808082b19,
    0x2b19080808190808,
    0x2b1908080819082b,
    0x2b19080808191919,
    0x2b19080808192b08,
    0x2b190808082b1908,
    0x2b19080819080808,
    0x2b1908081908082b,
    0x2b19080819081919,
    0x2b19080819082b08,
    0x2b19080819190819,
    0x2b19080819191908,
    0x2b190808192b0808,
    0x2b1908082b080819,
    0x2b1908082b081908,
    0x2b1908082b190808,
    0x2b19081908080808,
    0x2b19081908081919,
    0x2b19081908190819,
    0x2b19081908191908,
    0x2b19081919080819,
    0x2b19081919081908,
    0x2b19081919190808,
    0x2b19081919192b2b,
    0x2b19082b08080819,
    0x2b19082b08081908,
    0x2b19082b08190808,
    0x2b19082b19080808,
    0x2b19082b2b2b192b,
    0x2b19190808080808,
    0x2b1919080808082b,
    0x2b19190808081919,
    0x2b19190808082b08,
    0x2b19190808190819,
    0x2b19190808191908,
    0x2b191908082b0808,
    0x2b19190819080819,
    0x2b19190819081908,
    0x2b19190819190808,
    0x2b1919082b080808,
    0x2b1919082b19192b,
    0x2b19191908080819,
    0x2b19191908081908,
    0x2b19191908190808,
    0x2b19191919080808,
    0x2b1919192b192b08,
    0x2b1919192b2b0819,
    0x2b19192b08080808,
    0x2b19192b1908192b,
    0x2b19192b192b1908,
    0x2b192b0808080819,
    0x2b192b0808081908,
    0x2b192b0808190808,
    0x2b192b08082b192b,
    0x2b192b0819080808,
    0x2b192b082b2b2b19,
    0x2b192b1908080808,
    0x2b192b1919082b19,
    0x2b192b191919082b,
    0x2b192b2b2b190808,
    0x2b2b080808080808,
    0x2b2b080808081919,
    0x2b2b080808082b2b,
    0x2b2b080808191908,
    0x2b2b0808082b082b,
    0x2b2b0808082b2b2b,
    0x2b2b080819080819,
    0x2b2b080819081908,
    0x2b2b080819190808,
    0x2b2b08082b2b082b,
    0x2b2b08082b2b2b2b,
    0x2b2b081919080808,
    0x2b2b0819192b1919,
    0x2b2b082b0808082b,
    0x2b2b082b08082b2b,
    0x2b2b082b082b082b,
    0x2b2b082b082b2b08,
    0x2b2b082b082b2b2b,
    0x2b2b082b2b08082b,
    0x2b2b082b2b082b08,
    0x2b2b082b2b082b2b,
    0x2b2b082b2b2b2b08,
    0x2b2b190808080819,
    0x2b2b190808081908,
    0x2b2b190808190808,
    0x2b2b190819080808,
    0x2b2b19082b082b19,
    0x2b2b19082b2b1908,
    0x2b2b191908080808,
    0x2b2b191908192b19,
    0x2b2b192b19190819,
    0x2b2b2b0808082b2b,
    0x2b2b2b08082b2b08,
    0x2b2b2b082b2b082b,
    0x2b2b2b1919191908,
    0x2b2b2b192b08192b,
    0x2b2b2b2b08082b08,
    0x2b2b2b2b08082b2b,
    0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b,
    0x2b2b2b2b082b2b08,
    0x2b2b2b2b2b082b08,
    0x2b2b2b2b2b2b2b2b,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// Codebook from the reference quantization header (baseline 4f07a6b18).
static IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffff,
    0xffffffffffffff01,
    0xffffffffffff0000,
    0xffffffffffff01ff,
    0xffffffffffff0101,
    0xffffffffff00ff00,
    0xffffffffff000000,
    0xffffffffff01ffff,
    0xffffffffff01ff01,
    0xffffffffff0101ff,
    0xffffffffff010101,
    0xffffffff00ff0000,
    0xffffffff0000ff00,
    0xffffffff000000ff,
    0xffffffff00000001,
    0xffffffff00010000,
    0xffffffff01ffffff,
    0xffffffff01ffff01,
    0xffffffff01ff01ff,
    0xffffffff01ff0101,
    0xffffffff01000000,
    0xffffffff0101ffff,
    0xffffffff0101ff01,
    0xffffffff010101ff,
    0xffffffff01010101,
    0xffffff00ffff00ff,
    0xffffff00ffff0000,
    0xffffff00ff00ff00,
    0xffffff00ff0000ff,
    0xffffff00ff000001,
    0xffffff00ff000100,
    0xffffff00ff000101,
    0xffffff00ff010000,
    0xffffff0000ffff00,
    0xffffff0000ff0001,
    0xffffff0000ff0100,
    0xffffff000000ff01,
    0xffffff0000000000,
    0xffffff0000000101,
    0xffffff000001ff00,
    0xffffff00000100ff,
    0xffffff0000010001,
    0xffffff00000101ff,
    0xffffff0001ff0000,
    0xffffff000100ff00,
    0xffffff00010000ff,
    0xffffff0001000001,
    0xffffff0001010000,
    0xffffff01ffffffff,
    0xffffff01ffffff01,
    0xffffff01ffff01ff,
    0xffffff01ffff0101,
    0xffffff01ff000000,
    0xffffff01ff01ffff,
    0xffffff01ff01ff01,
    0xffffff01ff0101ff,
    0xffffff01ff010101,
    0xffffff0100ff0000,
    0xffffff010000ff00,
    0xffffff0100000100,
    0xffffff01000100ff,
    0xffffff0100010100,
    0xffffff0101ffffff,
    0xffffff0101ffff01,
    0xffffff0101ff01ff,
    0xffffff0101ff0101,
    0xffffff010100ff00,
    0xffffff0101000000,
    0xffffff0101000100,
    0xffffff010101ffff,
    0xffffff010101ff01,
    0xffffff01010101ff,
    0xffffff0101010101,
    0xffff00ffff00ff00,
    0xffff00ffff0000ff,
    0xffff00ffff000001,
    0xffff00ffff010000,
    0xffff00ff00ffff00,
    0xffff00ff00ff0100,
    0xffff00ff00000000,
    0xffff00ff00000101,
    0xffff00ff000100ff,
    0xffff00ff00010000,
    0xffff00ff0100ff00,
    0xffff00ff01000100,
    0xffff00ff01010000,
    0xffff0000ffffff00,
    0xffff0000ffff00ff,
    0xffff0000ffff0000,
    0xffff0000ffff0001,
    0xffff0000ff000000,
    0xffff0000ff0001ff,
    0xffff0000ff000101,
    0xffff0000ff010100,
    0xffff000000ffffff,
    0xffff000000ff0000,
    0xffff000000ff0101,
    0xffff00000000ffff,
    0xffff00000000ff00,
    0xffff0000000000ff,
    0xffff000000000000,
    0xffff000000000001,
    0xffff000000000100,
    0xffff00000001ffff,
    0xffff00000001ff01,
    0xffff000000010000,
    0xffff0000000101ff,
    0xffff000000010101,
    0xffff000001ffff00,
    0xffff00000100ff00,
    0xffff000001000000,
    0xffff0000010001ff,
    0xffff000001000101,
    0xffff00000101ff00,
    0xffff0000010100ff,
    0xffff000001010000,
    0xffff000001010001,
    0xffff000001010100,
    0xffff0001ff0000ff,
    0xffff0001ff000100,
    0xffff000100ffff00,
    0xffff000100ff00ff,
    0xffff00010000ffff,
    0xffff00010000ff01,
    0xffff000100000000,
    0xffff0001000001ff,
    0xffff00010001ffff,
    0xffff00010001ff00,
    0xffff000100010001,
    0xffff000100010100,
    0xffff000101ff0000,
    0xffff00010100ff00,
    0xffff0001010000ff,
    0xffff000101000100,
    0xffff01ffffffffff,
    0xffff01ffffffff01,
    0xffff01ffffff01ff,
    0xffff01ffffff0101,
    0xffff01ffff000000,
    0xffff01ffff01ffff,
    0xffff01ffff01ff01,
    0xffff01ffff0101ff,
    0xffff01ffff010101,
    0xffff01ff00ff0000,
    0xffff01ff0000ff00,
    0xffff01ff00000001,
    0xffff01ff00010000,
    0xffff01ff01ffffff,
    0xffff01ff01ffff01,
    0xffff01ff01ff01ff,
    0xffff01ff01ff0101,
    0xffff01ff01000000,
    0xffff01ff0101ffff,
    0xffff01ff0101ff01,
    0xffff01ff010101ff,
    0xffff01ff01010101,
    0xffff0100ffff0000,
    0xffff0100ff00ff00,
    0xffff0100ff0000ff,
    0xffff0100ff000100,
    0xffff0100ff0100ff,
    0xffff0100ff010000,
    0xffff010000ffff00,
    0xffff01000000ffff,
    0xffff01000000ff00,
    0xffff010000000000,
    0xffff01000001ff00,
    0xffff0100000100ff,
    0xffff010000010100,
    0xffff01000100ff00,
    0xffff0100010000ff,
    0xffff010001000001,
    0xffff010001000100,
    0xffff010001010000,
    0xffff0101ffffffff,
    0xffff0101ffffff01,
    0xffff0101ffff01ff,
    0xffff0101ffff0101,
    0xffff0101ff000000,
    0xffff0101ff01ffff,
    0xffff0101ff01ff01,
    0xffff0101ff0101ff,
    0xffff0101ff010101,
    0xffff010100ff0000,
    0xffff01010000ff00,
    0xffff010100000100,
    0xffff01010001ff00,
    0xffff010100010000,
    0xffff010101ffffff,
    0xffff010101ffff01,
    0xffff010101ff0000,
    0xffff010101ff01ff,
    0xffff010101ff0101,
    0xffff010101000000,
    0xffff01010101ffff,
    0xffff01010101ff01,
    0xffff0101010101ff,
    0xffff010101010101,
    0xff00ffffff00ffff,
    0xff00ffffff00ff00,
    0xff00ffffff0000ff,
    0xff00ffffff000100,
    0xff00ffffff0100ff,
    0xff00ffffff010000,
    0xff00ffff00ffff00,
    0xff00ffff00ff00ff,
    0xff00ffff0000ffff,
    0xff00ffff00000000,
    0xff00ffff000001ff,
    0xff00ffff0001ff00,
    0xff00ffff000100ff,
    0xff00ffff00010000,
    0xff00ffff00010100,
    0xff00ffff0100ff00,
    0xff00ffff010000ff,
    0xff00ffff01000001,
    0xff00ffff0101ff00,
    0xff00ffff01010000,
    0xff00ff00ffffff00,
    0xff00ff00ffff00ff,
    0xff00ff00ffff0001,
    0xff00ff00ffff0100,
    0xff00ff00ff00ffff,
    0xff00ff00ff00ff01,
    0xff00ff00ff000000,
    0xff00ff00ff0001ff,
    0xff00ff00ff01ff00,
    0xff00ff00ff0100ff,
    0xff00ff00ff010100,
    0xff00ff0000ff0000,
    0xff00ff0000ff0101,
    0xff00ff000000ffff,
    0xff00ff000000ff00,
    0xff00ff000000ff01,
    0xff00ff00000000ff,
    0xff00ff0000000000,
    0xff00ff0000000001,
    0xff00ff0000000100,
    0xff00ff000001ffff,
    0xff00ff0000010000,
    0xff00ff0001ff00ff,
    0xff00ff000100ff01,
    0xff00ff0001000000,
    0xff00ff000101ff00,
    0xff00ff00010100ff,
    0xff00ff01ff00ff00,
    0xff00ff01ff0000ff,
    0xff00ff01ff000001,
    0xff00ff01ff010000,
    0xff00ff0100ffffff,
    0xff00ff0100ff0001,
    0xff00ff0100ff0100,
    0xff00ff010000ff01,
    0xff00ff0100000000,
    0xff00ff01000001ff,
    0xff00ff0100000101,
    0xff00ff01000100ff,
    0xff00ff0100010001,
    0xff00ff0101ff0000,
    0xff00ff010100ff00,
    0xff00ff01010000ff,
    0xff00ff0101000001,
    0xff00ff0101010000,
    0xff0000ffffffff00,
    0xff0000ffffff0001,
    0xff0000ffffff0100,
    0xff0000ffff0000ff,
    0xff0000ffff000000,
    0xff0000ffff0001ff,
    0xff0000ffff000100,
    0xff0000ffff01ff00,
    0xff0000ffff010001,
    0xff0000ff00ffff00,
    0xff0000ff00ff0000,
    0xff0000ff00ff0001,
    0xff0000ff00ff01ff,
    0xff0000ff00ff0101,
    0xff0000ff0000ff00,
    0xff0000ff000000ff,
    0xff0000ff00000000,
    0xff0000ff00000001,
    0xff0000ff00000100,
    0xff0000ff0001ff01,
    0xff0000ff00010000,
    0xff0000ff000101ff,
    0xff0000ff01ff00ff,
    0xff0000ff01ff0100,
    0xff0000ff0100ffff,
    0xff0000ff010000ff,
    0xff0000ff01000000,
    0xff0000ff010001ff,
    0xff0000ff01000100,
    0xff0000ff01000101,
    0xff0000ff0101ff00,
    0xff0000ff010100ff,
    0xff0000ff01010000,
    0xff0000ff01010100,
    0xff000000ffffff01,
    0xff000000ffff0000,
    0xff000000ffff0101,
    0xff000000ff00ff00,
    0xff000000ff0000ff,
    0xff000000ff000000,
    0xff000000ff000001,
    0xff000000ff000100,
    0xff000000ff01ffff,
    0xff000000ff01ff01,
    0xff000000ff010000,
    0xff000000ff0101ff,
    0xff000000ff010101,
    0xff00000000ffff00,
    0xff00000000ff00ff,
    0xff00000000ff0000,
    0xff00000000ff0001,
    0xff0000000000ff00,
    0xff0000000000ff01,
    0xff000000000000ff,
    0xff00000000000000,
    0xff00000000000001,
    0xff00000000000100,
    0xff00000000000101,
    0xff0000000001ff00,
    0xff000000000100ff,
    0xff00000000010000,
    0xff00000000010001,
    0xff00000000010100,
    0xff00000001ffffff,
    0xff00000001ffff01,
    0xff00000001ff00ff,
    0xff00000001ff0000,
    0xff00000001ff01ff,
    0xff00000001ff0101,
    0xff0000000100ffff,
    0xff0000000100ff00,
    0xff000000010000ff,
    0xff00000001000000,
    0xff00000001000001,
    0xff00000001000100,
    0xff00000001000101,
    0xff0000000101ffff,
    0xff0000000101ff01,
    0xff00000001010000,
    0xff000001ffffff00,
    0xff000001ffff00ff,
    0xff000001ffff0000,
    0xff000001ffff0001,
    0xff000001ff000000,
    0xff000001ff000001,
    0xff000001ff0001ff,
    0xff000001ff000101,
    0xff000001ff01ff00,
    0xff000001ff010001,
    0xff00000100ffffff,
    0xff00000100ffff01,
    0xff00000100ff00ff,
    0xff00000100ff0000,
    0xff00000100ff01ff,
    0xff00000100ff0101,
    0xff0000010000ff00,
    0xff00000100000000,
    0xff00000100000001,
    0xff000001000001ff,
    0xff00000100000100,
    0xff0000010001ff00,
    0xff000001000100ff,
    0xff00000100010000,
    0xff000001000101ff,
    0xff00000100010100,
    0xff00000100010101,
    0xff00000101ff0001,
    0xff00000101ff0101,
    0xff0000010100ff01,
    0xff00000101000000,
    0xff000001010100ff,
    0xff00000101010100,
    0xff0001ffff00ff00,
    0xff0001ffff000001,
    0xff0001ffff010000,
    0xff0001ff00ffff00,
    0xff0001ff00ff00ff,
    0xff0001ff00ff0001,
    0xff0001ff00ff0100,
    0xff0001ff0000ffff,
    0xff0001ff00000000,
    0xff0001ff000001ff,
    0xff0001ff00000101,
    0xff0001ff0001ffff,
    0xff0001ff0001ff00,
    0xff0001ff000100ff,
    0xff0001ff00010001,
    0xff0001ff00010100,
    0xff0001ff01ff0000,
    0xff0001ff0100ff00,
    0xff0001ff010000ff,
    0xff0001ff01010000,
    0xff000100ff00ffff,
    0xff000100ff00ff01,
    0xff000100ff000000,
    0xff000100ff000101,
    0xff000100ff01ff00,
    0xff000100ff010000,
    0xff00010000ffff01,
    0xff00010000ff00ff,
    0xff00010000ff0000,
    0xff00010000ff01ff,
    0xff0001000000ff00,
    0xff000100000000ff,
    0xff00010000000000,
    0xff00010000000001,
    0xff00010000000100,
    0xff00010000000101,
    0xff0001000001ffff,
    0xff00010000010000,
    0xff00010000010101,
    0xff00010001ff0100,
    0xff0001000100ff00,
    0xff0001000100ff01,
    0xff00010001000000,
    0xff000100010001ff,
    0xff0001000101ff00,
    0xff00010001010001,
    0xff00010001010100,
    0xff000101ffff0100,
    0xff000101ff000001,
    0xff000101ff0100ff,
    0xff000101ff010001,
    0xff00010100ff00ff,
    0xff00010100ff0001,
    0xff00010100ff0100,
    0xff0001010000ffff,
    0xff0001010000ff01,
    0xff00010100000000,
    0xff000101000001ff,
    0xff0001010001ff00,
    0xff00010100010001,
    0xff00010100010100,
    0xff00010101ff0000,
    0xff0001010100ff00,
    0xff00010101000001,
    0xff00010101000101,
    0xff01ffffffffffff,
    0xff01ffffffffff01,
    0xff01ffffffff01ff,
    0xff01ffffffff0101,
    0xff01ffffff000000,
    0xff01ffffff01ffff,
    0xff01ffffff01ff01,
    0xff01ffffff010000,
    0xff01ffffff0101ff,
    0xff01ffffff010101,
    0xff01ffff00ff0000,
    0xff01ffff0000ff00,
    0xff01ffff00000100,
    0xff01ffff0001ff00,
    0xff01ffff00010000,
    0xff01ffff01ffffff,
    0xff01ffff01ffff01,
    0xff01ffff01ff01ff,
    0xff01ffff01ff0101,
    0xff01ffff01000000,
    0xff01ffff0101ffff,
    0xff01ffff0101ff01,
    0xff01ffff01010000,
    0xff01ffff010101ff,
    0xff01ffff01010101,
    0xff01ff00ffff0000,
    0xff01ff00ff00ff00,
    0xff01ff00ff0000ff,
    0xff01ff00ff000100,
    0xff01ff00ff010000,
    0xff01ff0000ffff01,
    0xff01ff0000ff00ff,
    0xff01ff0000ff0100,
    0xff01ff0000000000,
    0xff01ff00000001ff,
    0xff01ff0000000101,
    0xff01ff000001ff00,
    0xff01ff00000100ff,
    0xff01ff0000010000,
    0xff01ff0000010001,
    0xff01ff0001ff0000,
    0xff01ff000100ffff,
    0xff01ff0001000001,
    0xff01ff0001000100,
    0xff01ff0001010000,
    0xff01ff01ffffff00,
    0xff01ff01ffff01ff,
    0xff01ff01ffff0101,
    0xff01ff01ff00ff00,
    0xff01ff01ff000000,
    0xff01ff01ff01ffff,
    0xff01ff01ff01ff01,
    0xff01ff01ff0101ff,
    0xff01ff01ff010101,
    0xff01ff0100ff0000,
    0xff01ff010000ff00,
    0xff01ff0100000001,
    0xff01ff0100000100,
    0xff01ff0100010000,
    0xff01ff0101ffff00,
    0xff01ff0101ff01ff,
    0xff01ff0101ff0101,
    0xff01ff010100ff00,
    0xff01ff0101000000,
    0xff01ff010101ffff,
    0xff01ff010101ff01,
    0xff01ff01010101ff,
    0xff01ff0101010101,
    0xff0100ffffff0000,
    0xff0100ffff0000ff,
    0xff0100ffff000001,
    0xff0100ffff000100,
    0xff0100ffff010000,
    0xff0100ff00ff00ff,
    0xff0100ff00ff0000,
    0xff0100ff00ff0001,
    0xff0100ff00ff0100,
    0xff0100ff0000ff01,
    0xff0100ff00000000,
    0xff0100ff000001ff,
    0xff0100ff00000101,
    0xff0100ff00010001,
    0xff0100ff01ff0000,
    0xff0100ff0100ff00,
    0xff0100ff010000ff,
    0xff0100ff01000100,
    0xff0100ff0101ff00,
    0xff0100ff01010000,
    0xff010000ffff0100,
    0xff010000ff000000,
    0xff010000ff01ff00,
    0xff010000ff010100,
    0xff01000000ffffff,
    0xff01000000ff0000,
    0xff01000000ff01ff,
    0xff0100000000ff00,
    0xff010000000000ff,
    0xff01000000000000,
    0xff01000000000100,
    0xff0100000001ff01,
    0xff01000000010000,
    0xff010000000101ff,
    0xff01000001ff0100,
    0xff0100000100ffff,
    0xff010000010000ff,
    0xff01000001000000,
    0xff010000010001ff,
    0xff01000001000101,
    0xff0100000101ff00,
    0xff010000010100ff,
    0xff01000001010001,
    0xff01000001010100,
    0xff010001ffff0000,
    0xff010001ff00ffff,
    0xff010001ff00ff01,
    0xff010001ff000100,
    0xff010001ff010000,
    0xff01000100ffff00,
    0xff01000100ff0100,
    0xff01000100000000,
    0xff0100010001ffff,
    0xff0100010001ff00,
    0xff01000100010100,
    0xff01000101ff00ff,
    0xff01000101ff0001,
    0xff0100010100ffff,
    0xff01000101000101,
    0xff0101ffffffffff,
    0xff0101ffffffff01,
    0xff0101ffffff01ff,
    0xff0101ffffff0101,
    0xff0101ffff000000,
    0xff0101ffff01ffff,
    0xff0101ffff01ff01,
    0xff0101ffff0101ff,
    0xff0101ffff010101,
    0xff0101ff00ff0000,
    0xff0101ff0000ff00,
    0xff0101ff000000ff,
    0xff0101ff00010000,
    0xff0101ff01ffffff,
    0xff0101ff01ffff01,
    0xff0101ff01ff01ff,
    0xff0101ff01ff0101,
    0xff0101ff0101ffff,
    0xff0101ff0101ff01,
    0xff0101ff010101ff,
    0xff0101ff01010101,
    0xff010100ffff0100,
    0xff010100ff00ff00,
    0xff010100ff0000ff,
    0xff010100ff000100,
    0xff010100ff010000,
    0xff01010000ff0001,
    0xff01010000ff0100,
    0xff0101000000ff01,
    0xff01010000000000,
    0xff0101000001ff00,
    0xff010100000100ff,
    0xff01010000010001,
    0xff01010000010100,
    0xff01010001ff0000,
    0xff0101000100ffff,
    0xff01010001000001,
    0xff01010001000100,
    0xff010100010100ff,
    0xff01010001010000,
    0xff010101ffffffff,
    0xff010101ffffff01,
    0xff010101ffff01ff,
    0xff010101ffff0101,
    0xff010101ff01ffff,
    0xff010101ff01ff01,
    0xff010101ff0101ff,
    0xff010101ff010101,
    0xff01010100ff0000,
    0xff0101010000ff00,
    0xff01010100000001,
    0xff01010100000100,
    0xff01010100010000,
    0xff01010101ffffff,
    0xff01010101ffff01,
    0xff01010101ff01ff,
    0xff01010101ff0101,
    0xff01010101000000,
    0xff0101010101ffff,
    0xff0101010101ff01,
    0xff010101010101ff,
    0xff01010101010101,
    0x00ffffffffff0000,
    0x00ffffffff00ff00,
    0x00ffffffff000001,
    0x00ffffffff010000,
    0x00ffffff00ff0100,
    0x00ffffff0000ff01,
    0x00ffffff00000000,
    0x00ffffff000001ff,
    0x00ffffff00000101,
    0x00ffffff0001ff00,
    0x00ffffff000100ff,
    0x00ffffff00010001,
    0x00ffffff010000ff,
    0x00ffffff01000100,
    0x00ffffff0101ff00,
    0x00ffffff01010001,
    0x00ffff00ffffffff,
    0x00ffff00ffffff00,
    0x00ffff00ffff00ff,
    0x00ffff00ffff0001,
    0x00ffff00ffff0100,
    0x00ffff00ff00ff01,
    0x00ffff00ff000000,
    0x00ffff00ff000001,
    0x00ffff00ff0001ff,
    0x00ffff00ff000101,
    0x00ffff00ff01ff00,
    0x00ffff00ff010001,
    0x00ffff00ff010100,
    0x00ffff0000ff0000,
    0x00ffff0000ff01ff,
    0x00ffff0000ff0101,
    0x00ffff000000ff00,
    0x00ffff00000000ff,
    0x00ffff0000000000,
    0x00ffff0000000001,
    0x00ffff0000000100,
    0x00ffff0000000101,
    0x00ffff0000010000,
    0x00ffff00000101ff,
    0x00ffff0000010101,
    0x00ffff0001ffff00,
    0x00ffff0001ff00ff,
    0x00ffff0001ff0001,
    0x00ffff000100ffff,
    0x00ffff000100ff01,
    0x00ffff0001000000,
    0x00ffff000101ffff,
    0x00ffff000101ff00,
    0x00ffff000101ff01,
    0x00ffff01ffff0000,
    0x00ffff01ff00ff00,
    0x00ffff01ff0000ff,
    0x00ffff01ff000001,
    0x00ffff01ff010000,
    0x00ffff0100ffff00,
    0x00ffff010000ff01,
    0x00ffff0100000000,
    0x00ffff0100000101,
    0x00ffff01000100ff,
    0x00ffff0100010100,
    0x00ffff0101ff0100,
    0x00ffff01010000ff,
    0x00ffff0101010000,
    0x00ff00ffffffff00,
    0x00ff00ffff000000,
    0x00ff00ffff000100,
    0x00ff00ffff010100,
    0x00ff00ff00ff0000,
    0x00ff00ff00ff01ff,
    0x00ff00ff00ff0101,
    0x00ff00ff0000ff00,
    0x00ff00ff000000ff,
    0x00ff00ff00000000,
    0x00ff00ff00000001,
    0x00ff00ff0001ff00,
    0x00ff00ff0001ff01,
    0x00ff00ff00010000,
    0x00ff00ff000101ff,
    0x00ff00ff00010101,
    0x00ff00ff01ffff00,
    0x00ff00ff01ff0001,
    0x00ff00ff01ff0100,
    0x00ff00ff0100ffff,
    0x00ff00ff0100ff01,
    0x00ff00ff01000000,
    0x00ff00ff0101ffff,
    0x00ff00ff0101ff00,
    0x00ff00ff01010100,
    0x00ff0000ffffff00,
    0x00ff0000ffffff01,
    0x00ff0000ffff0000,
    0x00ff0000ffff0101,
    0x00ff0000ff00ff00,
    0x00ff0000ff0000ff,
    0x00ff0000ff000000,
    0x00ff0000ff000001,
    0x00ff0000ff000100,
    0x00ff0000ff01ffff,
    0x00ff0000ff010000,
    0x00ff0000ff010101,
    0x00ff000000ffff00,
    0x00ff000000ff00ff,
    0x00ff000000ff0000,
    0x00ff000000ff0001,
    0x00ff000000ff0100,
    0x00ff00000000ffff,
    0x00ff00000000ff00,
    0x00ff0000000000ff,
    0x00ff000000000000,
    0x00ff000000000001,
    0x00ff0000000001ff,
    0x00ff000000000100,
    0x00ff00000001ff00,
    0x00ff0000000100ff,
    0x00ff000000010000,
    0x00ff000000010001,
    0x00ff000000010100,
    0x00ff000001ffff01,
    0x00ff000001ff00ff,
    0x00ff000001ff0000,
    0x00ff000001ff01ff,
    0x00ff00000100ff00,
    0x00ff0000010000ff,
    0x00ff000001000000,
    0x00ff000001000001,
    0x00ff000001000100,
    0x00ff000001000101,
    0x00ff000001010000,
    0x00ff0000010101ff,
    0x00ff000001010101,
    0x00ff0001ffffff00,
    0x00ff0001ffff0000,
    0x00ff0001ffff0100,
    0x00ff0001ff0000ff,
    0x00ff0001ff000000,
    0x00ff0001ff0001ff,
    0x00ff0001ff000101,
    0x00ff0001ff01ff00,
    0x00ff0001ff0100ff,
    0x00ff0001ff010100,
    0x00ff000100ffffff,
    0x00ff000100ffff01,
    0x00ff000100ff0000,
    0x00ff000100ff01ff,
    0x00ff00010000ffff,
    0x00ff00010000ff00,
    0x00ff00010000ff01,
    0x00ff000100000000,
    0x00ff000100000001,
    0x00ff000100000100,
    0x00ff00010001ff01,
    0x00ff000100010000,
    0x00ff0001000101ff,
    0x00ff000101ffff00,
    0x00ff000101ff0000,
    0x00ff000101ff0101,
    0x00ff0001010000ff,
    0x00ff000101000000,
    0x00ff00010101ff00,
    0x00ff0001010100ff,
    0x00ff000101010001,
    0x00ff01ffffff0000,
    0x00ff01ffff00ff00,
    0x00ff01ffff000000,
    0x00ff01ffff000101,
    0x00ff01ffff010000,
    0x00ff01ff00ffff01,
    0x00ff01ff00ff0100,
    0x00ff01ff0000ffff,
    0x00ff01ff00000000,
    0x00ff01ff000001ff,
    0x00ff01ff0001ff00,
    0x00ff01ff000100ff,
    0x00ff01ff00010001,
    0x00ff01ff00010100,
    0x00ff01ff01ff0000,
    0x00ff01ff0100ff00,
    0x00ff01ff010000ff,
    0x00ff01ff01000001,
    0x00ff01ff01000100,
    0x00ff01ff01010000,
    0x00ff0100ffffff00,
    0x00ff0100ffff0000,
    0x00ff0100ffff0001,
    0x00ff0100ffff0101,
    0x00ff0100ff00ffff,
    0x00ff0100ff0000ff,
    0x00ff0100ff000000,
    0x00ff0100ff0001ff,
    0x00ff0100ff01ff00,
    0x00ff0100ff0100ff,
    0x00ff0100ff010001,
    0x00ff010000ffffff,
    0x00ff010000ff0000,
    0x00ff010000ff0101,
    0x00ff01000000ff00,
    0x00ff01000000ff01,
    0x00ff0100000000ff,
    0x00ff010000000000,
    0x00ff010000000001,
    0x00ff010000000100,
    0x00ff01000001ffff,
    0x00ff01000001ff01,
    0x00ff010000010000,
    0x00ff010000010001,
    0x00ff010000010101,
    0x00ff010001ff0001,
    0x00ff010001ff0100,
    0x00ff01000100ff01,
    0x00ff010001000000,
    0x00ff010001000001,
    0x00ff0100010001ff,
    0x00ff01000101ff00,
    0x00ff0100010100ff,
    0x00ff010001010001,
    0x00ff010001010100,
    0x00ff0101ff000001,
    0x00ff010100ff00ff,
    0x00ff010100ff0001,
    0x00ff010100ff0100,
    0x00ff010100000000,
    0x00ff0101000001ff,
    0x00ff010100000101,
    0x00ff0101000100ff,
    0x00ff010100010100,
    0x00ff0101010000ff,
    0x00ff010101010000,
    0x0000ffffffffff00,
    0x0000ffffffff00ff,
    0x0000ffffffff0000,
    0x0000ffffffff0001,
    0x0000ffffffff0100,
    0x0000ffffff00ff01,
    0x0000ffffff000000,
    0x0000ffffff000101,
    0x0000ffffff01ff00,
    0x0000ffffff0100ff,
    0x0000ffffff010100,
    0x0000ffff00ffffff,
    0x0000ffff00ff0000,
    0x0000ffff00ff01ff,
    0x0000ffff0000ff00,
    0x0000ffff000000ff,
    0x0000ffff00000000,
    0x0000ffff00000001,
    0x0000ffff00000100,
    0x0000ffff00010000,
    0x0000ffff000101ff,
    0x0000ffff01ff0001,
    0x0000ffff01ff0100,
    0x0000ffff01000000,
    0x0000ffff010001ff,
    0x0000ffff0101ffff,
    0x0000ffff0101ff00,
    0x0000ffff01010001,
    0x0000ffff01010100,
    0x0000ff00ffff0000,
    0x0000ff00ffff01ff,
    0x0000ff00ffff0100,
    0x0000ff00ffff0101,
    0x0000ff00ff00ff00,
    0x0000ff00ff0000ff,
    0x0000ff00ff000000,
    0x0000ff00ff000001,
    0x0000ff00ff0001ff,
    0x0000ff00ff000100,
    0x0000ff00ff01ffff,
    0x0000ff00ff010000,
    0x0000ff00ff010001,
    0x0000ff00ff0101ff,
    0x0000ff00ff010101,
    0x0000ff0000ffff00,
    0x0000ff0000ff00ff,
    0x0000ff0000ff0000,
    0x0000ff0000ff0001,
    0x0000ff0000ff0100,
    0x0000ff000000ffff,
    0x0000ff000000ff00,
    0x0000ff000000ff01,
    0x0000ff00000000ff,
    0x0000ff0000000000,
    0x0000ff0000000001,
    0x0000ff00000001ff,
    0x0000ff0000000100,
    0x0000ff0000000101,
    0x0000ff000001ff00,
    0x0000ff00000100ff,
    0x0000ff0000010000,
    0x0000ff0000010001,
    0x0000ff0000010100,
    0x0000ff0001ffff01,
    0x0000ff0001ff0000,
    0x0000ff000100ff00,
    0x0000ff00010000ff,
    0x0000ff0001000000,
    0x0000ff0001000001,
    0x0000ff0001000100,
    0x0000ff000101ffff,
    0x0000ff0001010000,
    0x0000ff0001010101,
    0x0000ff01ffffff00,
    0x0000ff01ffff0001,
    0x0000ff01ff00ff01,
    0x0000ff01ff000000,
    0x0000ff01ff000101,
    0x0000ff01ff01ff00,
    0x0000ff01ff0100ff,
    0x0000ff0100ffff01,
    0x0000ff0100ff0000,
    0x0000ff0100ff0101,
    0x0000ff010000ff00,
    0x0000ff01000000ff,
    0x0000ff0100000000,
    0x0000ff0100000001,
    0x0000ff0100000100,
    0x0000ff010001ff01,
    0x0000ff0100010000,
    0x0000ff0101ff0000,
    0x0000ff010100ffff,
    0x0000ff010100ff01,
    0x0000ff0101000000,
    0x0000ff0101000100,
    0x0000ff0101000101,
    0x0000ff01010100ff,
    0x000000ffffff00ff,
    0x000000ffffff0000,
    0x000000ffff00ff00,
    0x000000ffff0000ff,
    0x000000ffff000000,
    0x000000ffff000001,
    0x000000ffff0001ff,
    0x000000ffff000100,
    0x000000ffff01ff00,
    0x000000ffff010000,
    0x000000ffff0101ff,
    0x000000ffff010101,
    0x000000ff00ffff00,
    0x000000ff00ff00ff,
    0x000000ff00ff0000,
    0x000000ff00ff0001,
    0x000000ff00ff0100,
    0x000000ff00ff0101,
    0x000000ff0000ffff,
    0x000000ff0000ff00,
    0x000000ff000000ff,
    0x000000ff00000000,
    0x000000ff00000001,
    0x000000ff000001ff,
    0x000000ff00000100,
    0x000000ff00000101,
    0x000000ff0001ff00,
    0x000000ff0001ff01,
    0x000000ff000100ff,
    0x000000ff00010000,
    0x000000ff00010001,
    0x000000ff00010100,
    0x000000ff01ffffff,
    0x000000ff01ff01ff,
    0x000000ff01ff0101,
    0x000000ff0100ff00,
    0x000000ff010000ff,
    0x000000ff01000000,
    0x000000ff01000001,
    0x000000ff01000100,
    0x000000ff0101ff00,
    0x000000ff010100ff,
    0x000000ff01010000,
    0x000000ff01010101,
    0x00000000ffffff00,
    0x00000000ffffff01,
    0x00000000ffff00ff,
    0x00000000ffff0000,
    0x00000000ffff0001,
    0x00000000ffff0100,
    0x00000000ff00ffff,
    0x00000000ff00ff00,
    0x00000000ff00ff01,
    0x00000000ff0000ff,
    0x00000000ff000000,
    0x00000000ff000001,
    0x00000000ff000100,
    0x00000000ff000101,
    0x00000000ff01ff00,
    0x00000000ff0100ff,
    0x00000000ff010000,
    0x00000000ff010001,
    0x00000000ff010100,
    0x0000000000ffffff,
    0x0000000000ffff00,
    0x0000000000ffff01,
    0x0000000000ff00ff,
    0x0000000000ff0000,
    0x0000000000ff0001,
    0x0000000000ff01ff,
    0x0000000000ff0100,
    0x000000000000ffff,
    0x000000000000ff00,
    0x000000000000ff01,
    0x00000000000000ff,
    0x0000000000000000,
    0x0000000000000001,
    0x00000000000001ff,
    0x0000000000000100,
    0x0000000000000101,
    0x000000000001ffff,
    0x000000000001ff00,
    0x00000000000100ff,
    0x0000000000010000,
    0x0000000000010001,
    0x00000000000101ff,
    0x0000000000010100,
    0x0000000000010101,
    0x0000000001ffff00,
    0x0000000001ff00ff,
    0x0000000001ff0000,
    0x0000000001ff0100,
    0x0000000001ff0101,
    0x000000000100ffff,
    0x000000000100ff00,
    0x00000000010000ff,
    0x0000000001000000,
    0x0000000001000001,
    0x00000000010001ff,
    0x0000000001000100,
    0x000000000101ff00,
    0x00000000010100ff,
    0x0000000001010000,
    0x0000000001010001,
    0x0000000001010100,
    0x00000001ffffffff,
    0x00000001ffffff00,
    0x00000001ffffff01,
    0x00000001ffff00ff,
    0x00000001ffff0001,
    0x00000001ffff01ff,
    0x00000001ffff0100,
    0x00000001ff00ff00,
    0x00000001ff0000ff,
    0x00000001ff000000,
    0x00000001ff0001ff,
    0x00000001ff000100,
    0x00000001ff01ffff,
    0x00000001ff01ff00,
    0x00000001ff01ff01,
    0x00000001ff0100ff,
    0x00000001ff010000,
    0x00000001ff010001,
    0x00000001ff0101ff,
    0x00000001ff010100,
    0x0000000100ffff00,
    0x0000000100ff0000,
    0x0000000100ff0001,
    0x0000000100ff01ff,
    0x0000000100ff0100,
    0x0000000100ff0101,
    0x000000010000ffff,
    0x000000010000ff00,
    0x000000010000ff01,
    0x00000001000000ff,
    0x0000000100000000,
    0x0000000100000001,
    0x00000001000001ff,
    0x0000000100000100,
    0x0000000100000101,
    0x000000010001ff00,
    0x00000001000100ff,
    0x0000000100010000,
    0x0000000100010100,
    0x0000000101ffff01,
    0x0000000101ff0000,
    0x0000000101ff0001,
    0x0000000101ff01ff,
    0x0000000101ff0100,
    0x0000000101ff0101,
    0x000000010100ff00,
    0x0000000101000000,
    0x0000000101000101,
    0x000000010101ff01,
    0x0000000101010000,
    0x0000000101010001,
    0x00000001010101ff,
    0x0000000101010100,
    0x000001ffffff00ff,
    0x000001ffffff0000,
    0x000001ffffff0001,
    0x000001ffffff0100,
    0x000001ffff00ffff,
    0x000001ffff000000,
    0x000001ffff0001ff,
    0x000001ffff01ff00,
    0x000001ffff010101,
    0x000001ff00ff0000,
    0x000001ff00ff01ff,
    0x000001ff00ff0101,
    0x000001ff0000ff00,
    0x000001ff000000ff,
    0x000001ff00000000,
    0x000001ff00000001,
    0x000001ff000001ff,
    0x000001ff00000100,
    0x000001ff0001ffff,
    0x000001ff0001ff01,
    0x000001ff000100ff,
    0x000001ff00010000,
    0x000001ff01ffff01,
    0x000001ff01ff0100,
    0x000001ff0100ffff,
    0x000001ff0100ff01,
    0x000001ff01000000,
    0x000001ff010001ff,
    0x000001ff0101ff00,
    0x000001ff01010100,
    0x00000100ffffff00,
    0x00000100ffffff01,
    0x00000100ffff0000,
    0x00000100ffff0101,
    0x00000100ff00ff00,
    0x00000100ff0000ff,
    0x00000100ff000000,
    0x00000100ff000001,
    0x00000100ff000100,
    0x00000100ff010000,
    0x0000010000ffff00,
    0x0000010000ff00ff,
    0x0000010000ff0000,
    0x0000010000ff0001,
    0x0000010000ff0100,
    0x000001000000ffff,
    0x000001000000ff00,
    0x000001000000ff01,
    0x00000100000000ff,
    0x0000010000000000,
    0x0000010000000001,
    0x00000100000001ff,
    0x0000010000000100,
    0x0000010000000101,
    0x000001000001ff00,
    0x00000100000100ff,
    0x0000010000010000,
    0x0000010000010001,
    0x0000010000010100,
    0x0000010001ffff00,
    0x0000010001ff0000,
    0x0000010001ff0100,
    0x000001000100ff00,
    0x00000100010000ff,
    0x0000010001000000,
    0x0000010001000001,
    0x00000100010001ff,
    0x0000010001000100,
    0x0000010001010000,
    0x00000101ffff00ff,
    0x00000101ffff01ff,
    0x00000101ff000000,
    0x00000101ff000101,
    0x00000101ff01ffff,
    0x00000101ff010000,
    0x00000101ff010001,
    0x00000101ff010100,
    0x0000010100ff0000,
    0x0000010100ff01ff,
    0x0000010100ff0100,
    0x000001010000ff00,
    0x0000010100000000,
    0x0000010100000001,
    0x00000101000001ff,
    0x0000010100000100,
    0x000001010001ff01,
    0x0000010100010000,
    0x00000101000101ff,
    0x0000010100010101,
    0x0000010101ffff00,
    0x0000010101ff0101,
    0x000001010100ff01,
    0x0000010101000000,
    0x0000010101000001,
    0x00000101010001ff,
    0x0000010101000101,
    0x000001010101ff00,
    0x0001ffffffff0000,
    0x0001ffffff0000ff,
    0x0001ffffff000001,
    0x0001ffffff000100,
    0x0001ffffff010000,
    0x0001ffff00ff00ff,
    0x0001ffff0000ffff,
    0x0001ffff00000000,
    0x0001ffff00000001,
    0x0001ffff000001ff,
    0x0001ffff00000101,
    0x0001ffff0001ff00,
    0x0001ffff000100ff,
    0x0001ffff00010001,
    0x0001ffff00010100,
    0x0001ffff01ffff00,
    0x0001ffff01000001,
    0x0001ffff01010000,
    0x0001ff00ffffff00,
    0x0001ff00ffff00ff,
    0x0001ff00ffff0001,
    0x0001ff00ffff0100,
    0x0001ff00ff00ff01,
    0x0001ff00ff000000,
    0x0001ff00ff01ff00,
    0x0001ff00ff01ff01,
    0x0001ff00ff010001,
    0x0001ff00ff010100,
    0x0001ff0000ff0000,
    0x0001ff0000ff0100,
    0x0001ff000000ff00,
    0x0001ff0000000000,
    0x0001ff0000000001,
    0x0001ff0000000100,
    0x0001ff0000010000,
    0x0001ff0000010001,
    0x0001ff0000010101,
    0x0001ff0001ff00ff,
    0x0001ff0001ff0101,
    0x0001ff000100ff01,
    0x0001ff0001000000,
    0x0001ff000101ff00,
    0x0001ff0001010001,
    0x0001ff0001010100,
    0x0001ff01ff00ff00,
    0x0001ff01ff000001,
    0x0001ff01ff000100,
    0x0001ff0100ffffff,
    0x0001ff0100ffff00,
    0x0001ff0100ff0001,
    0x0001ff0100000000,
    0x0001ff0100000001,
    0x0001ff01000001ff,
    0x0001ff010001ffff,
    0x0001ff0101ff0000,
    0x0001ff010100ff00,
    0x0001ff0101000001,
    0x0001ff0101010000,
    0x000100ffff00ff00,
    0x000100ffff00ff01,
    0x000100ffff000000,
    0x000100ffff000001,
    0x000100ffff000101,
    0x000100ffff01ff00,
    0x000100ffff010001,
    0x000100ffff010100,
    0x000100ff00ffffff,
    0x000100ff00ffff01,
    0x000100ff00ff0000,
    0x000100ff00ff01ff,
    0x000100ff00ff0101,
    0x000100ff0000ff00,
    0x000100ff000000ff,
    0x000100ff00000000,
    0x000100ff00000001,
    0x000100ff00000100,
    0x000100ff00000101,
    0x000100ff0001ffff,
    0x000100ff0001ff01,
    0x000100ff00010000,
    0x000100ff01ff00ff,
    0x000100ff01ff0000,
    0x000100ff01ff0100,
    0x000100ff0100ffff,
    0x000100ff0100ff01,
    0x000100ff010000ff,
    0x000100ff01000000,
    0x000100ff01000001,
    0x000100ff010001ff,
    0x000100ff01000101,
    0x000100ff0101ff00,
    0x000100ff010100ff,
    0x000100ff01010100,
    0x00010000ffff0000,
    0x00010000ffff01ff,
    0x00010000ffff0101,
    0x00010000ff00ff00,
    0x00010000ff000000,
    0x00010000ff000001,
    0x00010000ff000100,
    0x0001000000ff00ff,
    0x0001000000ff0000,
    0x0001000000ff0001,
    0x0001000000ff0100,
    0x000100000000ffff,
    0x000100000000ff00,
    0x00010000000000ff,
    0x0001000000000000,
    0x0001000000000001,
    0x0001000000000100,
    0x000100000001ff00,
    0x00010000000100ff,
    0x0001000000010000,
    0x0001000000010001,
    0x0001000000010100,
    0x0001000001ff0001,
    0x0001000001ff0100,
    0x0001000001ff0101,
    0x000100000100ff00,
    0x0001000001000000,
    0x0001000001000001,
    0x0001000001000100,
    0x0001000001000101,
    0x000100000101ff01,
    0x0001000001010000,
    0x0001000001010001,
    0x00010000010101ff,
    0x00010001ffffff01,
    0x00010001ffff0100,
    0x00010001ff000000,
    0x00010001ff01ffff,
    0x00010001ff010001,
    0x00010001ff0101ff,
    0x00010001ff010100,
    0x0001000100ffffff,
    0x0001000100ff0000,
    0x0001000100ff01ff,
    0x0001000100ff0101,
    0x000100010000ff00,
    0x00010001000000ff,
    0x0001000100000000,
    0x0001000100000001,
    0x00010001000001ff,
    0x0001000100000101,
    0x000100010001ffff,
    0x0001000100010000,
    0x00010001000101ff,
    0x0001000101ffffff,
    0x0001000101ffff01,
    0x0001000101ff0000,
    0x0001000101ff0101,
    0x00010001010000ff,
    0x0001000101000001,
    0x00010001010001ff,
    0x0001000101000100,
    0x000100010101ffff,
    0x00010001010100ff,
    0x0001000101010001,
    0x0001000101010101,
    0x000101ffff000001,
    0x000101ffff000100,
    0x000101ffff010000,
    0x000101ff00ffff00,
    0x000101ff0000ff01,
    0x000101ff00000000,
    0x000101ff00000101,
    0x000101ff0001ff00,
    0x000101ff00010100,
    0x000101ff01ff0000,
    0x000101ff0100ff00,
    0x000101ff010001ff,
    0x000101ff01010001,
    0x00010100ffffff00,
    0x00010100ffff00ff,
    0x00010100ff00ffff,
    0x00010100ff000000,
    0x00010100ff01ff00,
    0x00010100ff0100ff,
    0x00010100ff010001,
    0x00010100ff010100,
    0x0001010000ffffff,
    0x0001010000ffff00,
    0x0001010000ff0000,
    0x0001010000ff0001,
    0x0001010000ff01ff,
    0x000101000000ff00,
    0x00010100000000ff,
    0x0001010000000000,
    0x0001010000000001,
    0x0001010000000100,
    0x000101000001ffff,
    0x0001010000010000,
    0x0001010000010101,
    0x0001010001ffff01,
    0x0001010001ff00ff,
    0x0001010001ff0101,
    0x0001010001000000,
    0x000101000101ff00,
    0x00010100010100ff,
    0x0001010001010000,
    0x0001010001010100,
    0x00010101ff00ff00,
    0x00010101ff000001,
    0x00010101ff0001ff,
    0x0001010100ffff00,
    0x0001010100ff00ff,
    0x0001010100ff0100,
    0x000101010000ffff,
    0x0001010100000000,
    0x00010101000001ff,
    0x0001010100000101,
    0x00010101000100ff,
    0x0001010100010000,
    0x0001010100010100,
    0x0001010101ff0001,
    0x00010101010000ff,
    0x00010101010001ff,
    0x0001010101000101,
    0x0001010101010001,
    0x01ffffffffffffff,
    0x01ffffffffffff01,
    0x01ffffffffff01ff,
    0x01ffffffffff0101,
    0x01ffffffff01ffff,
    0x01ffffffff01ff01,
    0x01ffffffff0101ff,
    0x01ffffffff010101,
    0x01ffffff00ff0000,
    0x01ffffff0000ffff,
    0x01ffffff0000ff00,
    0x01ffffff000000ff,
    0x01ffffff00000001,
    0x01ffffff00000100,
    0x01ffffff00010000,
    0x01ffffff01ffffff,
    0x01ffffff01ffff01,
    0x01ffffff01ff01ff,
    0x01ffffff01ff0101,
    0x01ffffff01000000,
    0x01ffffff0101ffff,
    0x01ffffff0101ff01,
    0x01ffffff010101ff,
    0x01ffffff01010101,
    0x01ffff00ffff0000,
    0x01ffff00ff00ff00,
    0x01ffff00ff0000ff,
    0x01ffff00ff000001,
    0x01ffff00ff000100,
    0x01ffff00ff010000,
    0x01ffff0000ffff00,
    0x01ffff0000ff00ff,
    0x01ffff0000ff0100,
    0x01ffff000000ffff,
    0x01ffff000000ff01,
    0x01ffff0000000000,
    0x01ffff0000000001,
    0x01ffff00000001ff,
    0x01ffff0000000100,
    0x01ffff00000100ff,
    0x01ffff0000010001,
    0x01ffff0000010100,
    0x01ffff0001ff0000,
    0x01ffff0001ff0100,
    0x01ffff00010000ff,
    0x01ffff0001000001,
    0x01ffff0001000100,
    0x01ffff0001010000,
    0x01ffff01ffffffff,
    0x01ffff01ffffff01,
    0x01ffff01ffff01ff,
    0x01ffff01ffff0101,
    0x01ffff01ff000000,
    0x01ffff01ff01ffff,
    0x01ffff01ff01ff01,
    0x01ffff01ff0101ff,
    0x01ffff01ff010101,
    0x01ffff010000ff00,
    0x01ffff01000000ff,
    0x01ffff0100000100,
    0x01ffff0100010000,
    0x01ffff0101ffffff,
    0x01ffff0101ffff01,
    0x01ffff0101ff01ff,
    0x01ffff0101ff0101,
    0x01ffff0101000000,
    0x01ffff010101ffff,
    0x01ffff010101ff01,
    0x01ffff01010101ff,
    0x01ffff0101010101,
    0x01ff00ffff0000ff,
    0x01ff00ffff000100,
    0x01ff00ff00ffff00,
    0x01ff00ff00ff00ff,
    0x01ff00ff0000ff00,
    0x01ff00ff00000000,
    0x01ff00ff00000101,
    0x01ff00ff0001ff00,
    0x01ff00ff000100ff,
    0x01ff00ff00010100,
    0x01ff00ff010000ff,
    0x01ff00ff01000100,
    0x01ff0000ffffff00,
    0x01ff0000ffff0100,
    0x01ff0000ff00ff01,
    0x01ff0000ff000000,
    0x01ff0000ff000101,
    0x01ff0000ff010001,
    0x01ff0000ff010100,
    0x01ff000000ffffff,
    0x01ff000000ffff00,
    0x01ff000000ff0000,
    0x01ff000000ff01ff,
    0x01ff00000000ff00,
    0x01ff0000000000ff,
    0x01ff000000000000,
    0x01ff000000000001,
    0x01ff000000000100,
    0x01ff000000000101,
    0x01ff000000010000,
    0x01ff000000010001,
    0x01ff0000000101ff,
    0x01ff000000010101,
    0x01ff000001ffff00,
    0x01ff000001ff00ff,
    0x01ff000001ff0001,
    0x01ff000001ff0100,
    0x01ff00000100ffff,
    0x01ff00000100ff01,
    0x01ff000001000000,
    0x01ff0000010001ff,
    0x01ff000001010001,
    0x01ff0001ff00ff00,
    0x01ff0001ff000001,
    0x01ff0001ff000100,
    0x01ff0001ff010000,
    0x01ff000100ffff00,
    0x01ff000100ff00ff,
    0x01ff000100ff0100,
    0x01ff000100ff0101,
    0x01ff00010000ffff,
    0x01ff000100000000,
    0x01ff000100000100,
    0x01ff000100000101,
    0x01ff00010001ff00,
    0x01ff000100010001,
    0x01ff000100010101,
    0x01ff000101ff0000,
    0x01ff00010100ff00,
    0x01ff000101000101,
    0x01ff0001010100ff,
    0x01ff01ffffffffff,
    0x01ff01ffffffff01,
    0x01ff01ffffff01ff,
    0x01ff01ffffff0101,
    0x01ff01ffff000000,
    0x01ff01ffff01ffff,
    0x01ff01ffff01ff01,
    0x01ff01ffff0101ff,
    0x01ff01ffff010101,
    0x01ff01ff00ffff00,
    0x01ff01ff00ff0000,
    0x01ff01ff0000ff00,
    0x01ff01ff000000ff,
    0x01ff01ff00000100,
    0x01ff01ff00010000,
    0x01ff01ff00010100,
    0x01ff01ff01ffffff,
    0x01ff01ff01ffff01,
    0x01ff01ff01ff01ff,
    0x01ff01ff01ff0101,
    0x01ff01ff01000000,
    0x01ff01ff0101ffff,
    0x01ff01ff0101ff01,
    0x01ff01ff010101ff,
    0x01ff01ff01010101,
    0x01ff0100ffff0000,
    0x01ff0100ffff0001,
    0x01ff0100ff00ff00,
    0x01ff0100ff0000ff,
    0x01ff0100ff000001,
    0x01ff0100ff010000,
    0x01ff010000ffff00,
    0x01ff010000ff00ff,
    0x01ff010000ff0001,
    0x01ff010000ff0100,
    0x01ff01000000ffff,
    0x01ff01000000ff01,
    0x01ff010000000000,
    0x01ff010000000101,
    0x01ff01000001ff00,
    0x01ff0100000100ff,
    0x01ff010001ff0000,
    0x01ff010001000001,
    0x01ff010001000100,
    0x01ff010001010000,
    0x01ff0101ffffffff,
    0x01ff0101ffffff01,
    0x01ff0101ffff01ff,
    0x01ff0101ffff0101,
    0x01ff0101ff000000,
    0x01ff0101ff01ffff,
    0x01ff0101ff01ff01,
    0x01ff0101ff0101ff,
    0x01ff0101ff010101,
    0x01ff010100ff0000,
    0x01ff01010000ff00,
    0x01ff0101000000ff,
    0x01ff010100000001,
    0x01ff010101ffffff,
    0x01ff010101ffff01,
    0x01ff010101ff01ff,
    0x01ff010101ff0101,
    0x01ff010101000000,
    0x01ff01010101ffff,
    0x01ff01010101ff01,
    0x01ff0101010101ff,
    0x01ff010101010101,
    0x0100ffffffff0000,
    0x0100ffffff00ff00,
    0x0100ffffff000001,
    0x0100ffffff0001ff,
    0x0100ffffff000100,
    0x0100ffffff010000,
    0x0100ffff00ffff00,
    0x0100ffff00ff0001,
    0x0100ffff00ff0100,
    0x0100ffff00000000,
    0x0100ffff000001ff,
    0x0100ffff00000101,
    0x0100ffff00010100,
    0x0100ffff00010101,
    0x0100ffff01ff0000,
    0x0100ffff0100ff00,
    0x0100ffff010000ff,
    0x0100ffff01000001,
    0x0100ffff01000100,
    0x0100ffff01010000,
    0x0100ff00ffffff00,
    0x0100ff00ffff00ff,
    0x0100ff00ffff0001,
    0x0100ff00ffff0100,
    0x0100ff00ff00ffff,
    0x0100ff00ff000000,
    0x0100ff00ff0001ff,
    0x0100ff00ff000101,
    0x0100ff00ff01ff00,
    0x0100ff00ff0100ff,
    0x0100ff00ff010001,
    0x0100ff00ff010100,
    0x0100ff0000ffffff,
    0x0100ff0000ff0000,
    0x0100ff000000ffff,
    0x0100ff000000ff00,
    0x0100ff00000000ff,
    0x0100ff0000000000,
    0x0100ff0000000001,
    0x0100ff0000000100,
    0x0100ff000001ff01,
    0x0100ff0000010000,
    0x0100ff0001ff00ff,
    0x0100ff0001ff0001,
    0x0100ff000100ff01,
    0x0100ff0001000000,
    0x0100ff00010001ff,
    0x0100ff000101ff00,
    0x0100ff00010100ff,
    0x0100ff0001010001,
    0x0100ff0001010100,
    0x0100ff01ffff0000,
    0x0100ff01ff00ff00,
    0x0100ff01ff0000ff,
    0x0100ff01ff000100,
    0x0100ff01ff010000,
    0x0100ff0100ff00ff,
    0x0100ff0100ff0001,
    0x0100ff0100ff0100,
    0x0100ff010000ffff,
    0x0100ff010000ff01,
    0x0100ff0100000000,
    0x0100ff01000001ff,
    0x0100ff0100010001,
    0x0100ff0100010100,
    0x0100ff0101ff0000,
    0x0100ff01010000ff,
    0x0100ff0101000001,
    0x0100ff0101010100,
    0x010000ffffffff00,
    0x010000ffffff00ff,
    0x010000ffffff0001,
    0x010000ffff00ffff,
    0x010000ffff000000,
    0x010000ffff0001ff,
    0x010000ffff010001,
    0x010000ff00ffffff,
    0x010000ff00ff0101,
    0x010000ff0000ff00,
    0x010000ff000000ff,
    0x010000ff00000000,
    0x010000ff00000001,
    0x010000ff000001ff,
    0x010000ff00000100,
    0x010000ff0001ffff,
    0x010000ff0001ff00,
    0x010000ff0001ff01,
    0x010000ff00010000,
    0x010000ff01ff00ff,
    0x010000ff01ff0001,
    0x010000ff0100ff01,
    0x010000ff010000ff,
    0x010000ff01000000,
    0x010000ff010001ff,
    0x010000ff0101ff00,
    0x010000ff01010100,
    0x01000000ffffffff,
    0x01000000ffff0000,
    0x01000000ffff01ff,
    0x01000000ffff0101,
    0x01000000ff00ffff,
    0x01000000ff00ff00,
    0x01000000ff0000ff,
    0x01000000ff000000,
    0x01000000ff000001,
    0x01000000ff000100,
    0x01000000ff01ff00,
    0x01000000ff010000,
    0x01000000ff010100,
    0x01000000ff010101,
    0x0100000000ffff00,
    0x0100000000ff00ff,
    0x0100000000ff0000,
    0x0100000000ff0001,
    0x0100000000ff0100,
    0x010000000000ffff,
    0x010000000000ff00,
    0x010000000000ff01,
    0x01000000000000ff,
    0x0100000000000000,
    0x0100000000000001,
    0x01000000000001ff,
    0x0100000000000100,
    0x0100000000000101,
    0x010000000001ff00,
    0x01000000000100ff,
    0x0100000000010000,
    0x0100000000010001,
    0x0100000000010100,
    0x0100000001ffff00,
    0x0100000001ff0000,
    0x0100000001ff01ff,
    0x010000000100ff00,
    0x010000000100ff01,
    0x01000000010000ff,
    0x0100000001000000,
    0x0100000001000001,
    0x0100000001000100,
    0x0100000001000101,
    0x010000000101ffff,
    0x010000000101ff01,
    0x0100000001010000,
    0x01000000010101ff,
    0x0100000001010101,
    0x01000001ffffff00,
    0x01000001ffff00ff,
    0x01000001ff00ffff,
    0x01000001ff000000,
    0x01000001ff000100,
    0x01000001ff01ffff,
    0x01000001ff010001,
    0x01000001ff010100,
    0x0100000100ff0000,
    0x0100000100ff01ff,
    0x0100000100ff0100,
    0x010000010000ff00,
    0x010000010000ff01,
    0x0100000100000000,
    0x0100000100000001,
    0x0100000100000100,
    0x0100000100010000,
    0x01000001000101ff,
    0x0100000101ffff01,
    0x0100000101ff00ff,
    0x0100000101ff0100,
    0x0100000101ff0101,
    0x010000010100ff01,
    0x01000001010000ff,
    0x0100000101000000,
    0x01000001010100ff,
    0x0100000101010001,
    0x0100000101010100,
    0x010001ffffff0000,
    0x010001ffff000001,
    0x010001ffff000100,
    0x010001ffff010000,
    0x010001ff00ffff00,
    0x010001ff00ff0001,
    0x010001ff0000ffff,
    0x010001ff0000ff01,
    0x010001ff00000000,
    0x010001ff00000001,
    0x010001ff00000101,
    0x010001ff000100ff,
    0x010001ff00010000,
    0x010001ff01ff0000,
    0x010001ff0100ff00,
    0x010001ff01000001,
    0x010001ff01000100,
    0x010001ff01010000,
    0x01000100ffff00ff,
    0x01000100ffff0001,
    0x01000100ffff0100,
    0x01000100ff00ffff,
    0x01000100ff00ff01,
    0x01000100ff000000,
    0x01000100ff0001ff,
    0x01000100ff000101,
    0x01000100ff01ffff,
    0x01000100ff01ff00,
    0x01000100ff0100ff,
    0x01000100ff010001,
    0x0100010000ffffff,
    0x0100010000ffff01,
    0x0100010000ff0000,
    0x0100010000ff01ff,
    0x0100010000ff0101,
    0x010001000000ff00,
    0x01000100000000ff,
    0x0100010000000000,
    0x0100010000000001,
    0x0100010000000100,
    0x010001000001ff01,
    0x0100010000010000,
    0x0100010000010001,
    0x0100010000010101,
    0x0100010001ffff00,
    0x0100010001ff00ff,
    0x010001000100ffff,
    0x010001000100ff01,
    0x0100010001000000,
    0x0100010001000101,
    0x010001000101ff00,
    0x0100010001010001,
    0x01000101ffff0000,
    0x01000101ff000000,
    0x01000101ff010000,
    0x0100010100ff00ff,
    0x0100010100ff0001,
    0x0100010100ff0100,
    0x010001010000ffff,
    0x0100010100000000,
    0x01000101000001ff,
    0x010001010001ff00,
    0x0100010101ff0000,
    0x010001010100ff00,
    0x01000101010000ff,
    0x0100010101000000,
    0x0100010101000001,
    0x0101ffffffffffff,
    0x0101ffffffffff01,
    0x0101ffffffff01ff,
    0x0101ffffffff0101,
    0x0101ffffff000000,
    0x0101ffffff01ffff,
    0x0101ffffff01ff01,
    0x0101ffffff0101ff,
    0x0101ffffff010101,
    0x0101ffff00ff0000,
    0x0101ffff0000ff00,
    0x0101ffff000000ff,
    0x0101ffff00000001,
    0x0101ffff00000100,
    0x0101ffff01ffffff,
    0x0101ffff01ffff01,
    0x0101ffff01ff01ff,
    0x0101ffff01ff0101,
    0x0101ffff01000000,
    0x0101ffff0101ffff,
    0x0101ffff0101ff01,
    0x0101ffff010101ff,
    0x0101ffff01010101,
    0x0101ff00ffff0000,
    0x0101ff00ffff0100,
    0x0101ff00ff00ff00,
    0x0101ff00ff0000ff,
    0x0101ff00ff000001,
    0x0101ff00ff000100,
    0x0101ff00ff000101,
    0x0101ff0000ff0001,
    0x0101ff0000ff0100,
    0x0101ff000000ff00,
    0x0101ff0000000000,
    0x0101ff00000001ff,
    0x0101ff0000000101,
    0x0101ff000001ff00,
    0x0101ff00000100ff,
    0x0101ff0001ff0000,
    0x0101ff000100ffff,
    0x0101ff000100ff01,
    0x0101ff0001000001,
    0x0101ff0001000100,
    0x0101ff01ffffff01,
    0x0101ff01ffff01ff,
    0x0101ff01ffff0101,
    0x0101ff01ff00ffff,
    0x0101ff01ff000100,
    0x0101ff01ff01ff01,
    0x0101ff01ff0101ff,
    0x0101ff01ff010101,
    0x0101ff0100ff0000,
    0x0101ff010000ff00,
    0x0101ff0100000001,
    0x0101ff0100000100,
    0x0101ff0100010000,
    0x0101ff0101ffffff,
    0x0101ff0101ffff01,
    0x0101ff0101ff01ff,
    0x0101ff0101ff0101,
    0x0101ff0101000000,
    0x0101ff010101ffff,
    0x0101ff010101ff01,
    0x0101ff01010101ff,
    0x0101ff0101010101,
    0x010100ffff000100,
    0x010100ffff010000,
    0x010100ff00ffff00,
    0x010100ff00ff00ff,
    0x010100ff0000ffff,
    0x010100ff000000ff,
    0x010100ff00000000,
    0x010100ff000001ff,
    0x010100ff00000101,
    0x010100ff0001ff00,
    0x010100ff00010000,
    0x010100ff00010001,
    0x010100ff000101ff,
    0x010100ff00010100,
    0x010100ff01ff0000,
    0x01010000ffff0001,
    0x01010000ffff0100,
    0x01010000ff00ffff,
    0x01010000ff00ff01,
    0x01010000ff000000,
    0x01010000ff0001ff,
    0x01010000ff010001,
    0x01010000ff010100,
    0x0101000000ffff01,
    0x0101000000ff0000,
    0x010100000000ff00,
    0x01010000000000ff,
    0x0101000000000000,
    0x0101000000000001,
    0x0101000000000100,
    0x0101000000010000,
    0x0101000000010101,
    0x0101000001ffff00,
    0x0101000001ff00ff,
    0x0101000001ff0000,
    0x0101000001ff0001,
    0x0101000001ff0100,
    0x010100000100ff01,
    0x0101000001000000,
    0x01010000010001ff,
    0x01010001ffff0000,
    0x01010001ff00ff00,
    0x01010001ff000001,
    0x01010001ff000101,
    0x01010001ff01ff00,
    0x01010001ff010000,
    0x0101000100ff00ff,
    0x0101000100ff0001,
    0x0101000100ff0101,
    0x010100010000ff01,
    0x0101000100000000,
    0x0101000100000001,
    0x01010001000001ff,
    0x010100010001ffff,
    0x010100010001ff01,
    0x0101000101ff0001,
    0x010100010100ffff,
    0x0101000101000000,
    0x0101000101000001,
    0x0101000101000100,
    0x010100010101ff00,
    0x01010001010100ff,
    0x0101000101010001,
    0x010101ffffffffff,
    0x010101ffffffff01,
    0x010101ffffff01ff,
    0x010101ffffff0101,
    0x010101ffff01ffff,
    0x010101ffff01ff01,
    0x010101ffff0101ff,
    0x010101ffff010101,
    0x010101ff0000ff00,
    0x010101ff000000ff,
    0x010101ff00000001,
    0x010101ff00000100,
    0x010101ff01ffffff,
    0x010101ff01ffff01,
    0x010101ff01ff01ff,
    0x010101ff01ff0101,
    0x010101ff01000000,
    0x010101ff0101ffff,
    0x010101ff0101ff01,
    0x010101ff010101ff,
    0x010101ff01010101,
    0x01010100ffff0000,
    0x01010100ff0000ff,
    0x01010100ff000100,
    0x01010100ff01ff00,
    0x01010100ff010000,
    0x0101010000ffff00,
    0x010101000000ffff,
    0x0101010000000000,
    0x0101010000000101,
    0x010101000001ff00,
    0x0101010000010001,
    0x0101010000010100,
    0x010101000100ffff,
    0x0101010001000001,
    0x01010101ffffffff,
    0x01010101ffffff01,
    0x01010101ffff01ff,
    0x01010101ffff0101,
    0x01010101ff01ffff,
    0x01010101ff01ff01,
    0x01010101ff0101ff,
    0x01010101ff010101,
    0x010101010000ff00,
    0x01010101000000ff,
    0x0101010100000001,
    0x0101010101ffffff,
    0x0101010101ffff01,
    0x0101010101ff01ff,
    0x0101010101ff0101,
    0x0101010101000000,
    0x010101010101ffff,
    0x010101010101ff01,
    0x01010101010101ff,
    0x0101010101010101,
];

#[cfg(test)]
mod tests {
    use super::*;

    fn half_bytes(half: u16) -> [u8; 2] {
        half.to_le_bytes()
    }

    /// FNV-1a over little-endian IEEE-754 bit patterns, used for cross-language parity.
    fn fnv1a_f32(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    fn q8_block(d: u16, q: &[i8; 32]) -> Vec<u8> {
        let mut block = Vec::with_capacity(34);
        block.extend_from_slice(&half_bytes(d));
        block.extend(q.iter().map(|&value| value as u8));
        block
    }

    fn decode_hex(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
            .collect()
    }

    /// Check one synthetic block against the reference C++ FNV and first values.
    fn assert_dequant_reference(dtype: DType, hex: &str, first: &[f32], fnv: u64) {
        let block = decode_hex(hex);
        assert_eq!(block.len(), dtype.block_bytes(), "{} bytes", dtype.name());
        let mut decoded = vec![0.0f32; dtype.block_elements()];
        dequantize_block(dtype, &block, &mut decoded).unwrap();
        assert_eq!(fnv1a_f32(&decoded), fnv, "{} FNV mismatch", dtype.name());
        assert_eq!(
            &decoded[..first.len()],
            first,
            "{} first values",
            dtype.name()
        );

        let tensor = Tensor::new(dtype, [dtype.block_elements()], block).unwrap();
        let whole = tensor.dequantize_to_f32().unwrap();
        assert_eq!(
            fnv1a_f32(whole.as_slice()),
            fnv,
            "{} tensor FNV",
            dtype.name()
        );
        assert_eq!(
            tensor.dequantize_row(0).unwrap().as_slice(),
            whole.as_slice()
        );
    }

    fn f16_tensor<S: AsRef<[usize]>>(shape: S, halves: &[u16]) -> Tensor {
        let mut bytes = Vec::with_capacity(halves.len() * 2);
        for &half in halves {
            bytes.extend_from_slice(&half_bytes(half));
        }
        Tensor::new(DType::F16, shape, bytes).unwrap()
    }

    fn build_gguf_image(entries: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());

        let mut payload = Vec::new();
        let mut offsets = Vec::with_capacity(entries.len());
        for &(_, _, _, data) in entries {
            offsets.push(payload.len() as u64);
            payload.extend_from_slice(data);
        }
        for ((name, dims, ggml_type, _), offset) in entries.iter().zip(offsets) {
            header.extend_from_slice(&(name.len() as u64).to_le_bytes());
            header.extend_from_slice(name.as_bytes());
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in *dims {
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

    #[test]
    fn dtype_table_and_ggml_mapping() {
        let expected = [
            (DType::F32, 0, 1, 4),
            (DType::F16, 1, 1, 2),
            (DType::Q4_0, 2, 32, 18),
            (DType::Q4_1, 3, 32, 20),
            (DType::Q5_0, 6, 32, 22),
            (DType::Q5_1, 7, 32, 24),
            (DType::Q8_0, 8, 32, 34),
            (DType::Q2_K, 10, 256, 84),
            (DType::Q3_K, 11, 256, 110),
            (DType::Q4_K, 12, 256, 144),
            (DType::Q5_K, 13, 256, 176),
            (DType::Q6_K, 14, 256, 210),
            (DType::IQ2_XXS, 16, 256, 66),
            (DType::IQ2_XS, 17, 256, 74),
            (DType::IQ3_XXS, 18, 256, 98),
            (DType::IQ1_S, 19, 256, 50),
            (DType::IQ4_NL, 20, 32, 18),
            (DType::IQ3_S, 21, 256, 110),
            (DType::IQ2_S, 22, 256, 82),
            (DType::IQ4_XS, 23, 256, 136),
            (DType::IQ1_M, 29, 256, 56),
            (DType::BF16, 30, 1, 2),
            (DType::Q2_0, 42, 64, 18),
        ];
        for (dtype, id, elements, bytes) in expected {
            assert_eq!(dtype.ggml_type_id(), id);
            assert_eq!(DType::from_ggml_type(id).unwrap(), dtype);
            assert_eq!(dtype.block_elements(), elements);
            assert_eq!(dtype.block_bytes(), bytes);
        }
        assert_eq!(
            DType::from_ggml_type(99),
            Err(TensorError::UnknownGgmlType(99))
        );
        assert_eq!(DType::F32.row_size(7).unwrap(), 28);
        assert_eq!(DType::F16.row_size(7).unwrap(), 14);
        assert_eq!(DType::BF16.row_size(7).unwrap(), 14);
        assert_eq!(DType::Q4_0.row_size(32).unwrap(), 18);
        assert_eq!(DType::Q4_0.row_size(64).unwrap(), 36);
        assert_eq!(DType::Q4_1.row_size(32).unwrap(), 20);
        assert_eq!(DType::Q5_K.row_size(256).unwrap(), 176);
        assert_eq!(DType::IQ2_XXS.row_size(512).unwrap(), 132);
        assert_eq!(DType::Q4_K.row_size(512).unwrap(), 288);
        assert_eq!(
            DType::Q4_0.row_size(33),
            Err(TensorError::RowBlockMismatch {
                dtype: DType::Q4_0,
                row_len: 33,
                block: 32,
            })
        );
    }

    #[test]
    fn f16_conversion_matches_reference_bits() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        let nan = f16_to_f32(0x7e00);
        assert!(nan.is_nan());
        assert_eq!(nan.to_bits(), 0x7fc0_0000);
    }

    #[test]
    fn scalar_and_f32_buffer_checked_access() {
        assert_eq!(Scalar::from(1.5).dtype(), DType::F32);
        assert_eq!(Scalar::F32(-2.0).to_f32(), -2.0);
        assert_eq!(Scalar::F16(0x3c00).dtype(), DType::F16);
        assert_eq!(Scalar::F16(0x3c00).to_f32(), 1.0);
        assert_eq!(Scalar::BF16(0x3f80).dtype(), DType::BF16);
        assert_eq!(Scalar::BF16(0x3f80).to_f32(), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);

        let mut buffer = F32Buffer::from_slice(&[1.0, -2.5]);
        assert_eq!(buffer.len(), 2);
        assert_eq!(buffer[1], -2.5);
        assert_eq!(buffer.get(0).unwrap(), 1.0);
        assert_eq!(buffer.set(0, 3.5), Ok(()));
        assert_eq!(buffer.as_slice(), &[3.5, -2.5]);
        assert_eq!(
            buffer.get(2),
            Err(TensorError::IndexOutOfBounds { index: 2, len: 2 })
        );
        assert_eq!(
            buffer.set(2, 0.0),
            Err(TensorError::IndexOutOfBounds { index: 2, len: 2 })
        );
        let zeros = F32Buffer::zeros(3).unwrap();
        assert_eq!(zeros.as_slice(), &[0.0, 0.0, 0.0]);
        assert!(F32Buffer::new().is_empty());
    }

    #[test]
    fn shape_helpers_use_row_major_order_and_reverse_gguf_dims() {
        assert_eq!(checked_numel(&[2, 3, 4]).unwrap(), 24);
        assert_eq!(checked_numel(&[]), Err(TensorError::EmptyShape));
        assert_eq!(
            checked_numel(&[usize::MAX, 2]),
            Err(TensorError::ShapeOverflow)
        );
        assert_eq!(contiguous_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
        assert_eq!(contiguous_strides(&[]), Err(TensorError::EmptyShape));
        assert_eq!(shape_from_gguf_dims(&[4, 3, 2]).unwrap(), vec![2, 3, 4]);
        assert_eq!(gguf_dims_from_shape(&[2, 3, 4]).unwrap(), vec![4, 3, 2]);
        assert_eq!(shape_from_gguf_dims(&[]), Err(TensorError::EmptyShape));
        assert_eq!(
            shape_from_gguf_dims(&[u64::MAX, 2]),
            Err(TensorError::ShapeOverflow)
        );
        assert_eq!(expected_bytes(DType::Q8_0, &[2, 32]).unwrap(), 68);
        assert_eq!(expected_bytes(DType::Q4_K, &[2, 256]).unwrap(), 288);
    }

    #[test]
    fn f32_and_f16_tensors_round_trip_and_rows() {
        let tensor = Tensor::from_f32([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.rank(), 2);
        assert_eq!(tensor.numel(), 6);
        assert!(!tensor.is_empty());
        assert_eq!(tensor.row_len(), 3);
        assert_eq!(tensor.row_count(), 2);
        assert_eq!(tensor.row_stride_bytes(), 12);
        assert_eq!(tensor.strides().unwrap(), vec![3, 1]);
        assert_eq!(tensor.data().len(), 24);
        assert_eq!(&tensor.data()[0..4], &1.0f32.to_le_bytes());
        assert_eq!(
            tensor.dequantize_to_f32().unwrap().as_slice(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(
            tensor.dequantize_row(1).unwrap().as_slice(),
            &[4.0, 5.0, 6.0]
        );
        assert_eq!(
            tensor.dequantize_row(2),
            Err(TensorError::IndexOutOfBounds { index: 2, len: 2 })
        );
        let reshaped = tensor.clone().reshape([3, 2]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(reshaped.data(), tensor.data());
        assert_eq!(
            tensor.clone().reshape([4, 2]),
            Err(TensorError::BufferLengthMismatch {
                operation: "Tensor::reshape",
                expected: 6,
                actual: 8,
            })
        );

        let mut raw = Vec::new();
        for half in [0x3c00u16, 0xc000, 0x3800, 0x0000] {
            raw.extend_from_slice(&half_bytes(half));
        }
        let f16_tensor = Tensor::new(DType::F16, [2, 2], raw).unwrap();
        assert_eq!(
            f16_tensor.dequantize_to_f32().unwrap().as_slice(),
            &[1.0, -2.0, 0.5, 0.0]
        );
        assert_eq!(
            f16_tensor.dequantize_row(0).unwrap().as_slice(),
            &[1.0, -2.0]
        );
        assert_eq!(
            f16_tensor.dequantize_row(1).unwrap().as_slice(),
            &[0.5, 0.0]
        );
    }

    #[test]
    fn tensor_and_block_bounds_are_checked() {
        assert_eq!(
            Tensor::new(DType::F32, [2, 2], vec![0u8; 15]),
            Err(TensorError::DataLengthMismatch {
                expected: 16,
                actual: 15,
            })
        );
        assert_eq!(
            Tensor::from_f32([2, 2], vec![1.0, 2.0, 3.0]),
            Err(TensorError::BufferLengthMismatch {
                operation: "Tensor::from_f32",
                expected: 4,
                actual: 3,
            })
        );
        assert_eq!(
            Tensor::new(DType::Q4_0, [1, 31], vec![0u8; 18]),
            Err(TensorError::RowBlockMismatch {
                dtype: DType::Q4_0,
                row_len: 31,
                block: 32,
            })
        );
        assert_eq!(
            Tensor::zeros_f32([usize::MAX, 2]),
            Err(TensorError::ShapeOverflow)
        );
        let empty = Tensor::new(DType::Q8_0, [0, 32], Vec::new()).unwrap();
        assert!(empty.is_empty());
        assert!(empty.dequantize_to_f32().unwrap().is_empty());
        assert_eq!(
            empty.dequantize_row(0),
            Err(TensorError::IndexOutOfBounds { index: 0, len: 0 })
        );

        let block = vec![0u8; 34];
        let mut out = [0.0f32; 32];
        assert_eq!(
            dequantize_block(DType::Q8_0, &block[..33], &mut out),
            Err(TensorError::BufferTooSmall {
                needed: 34,
                actual: 33,
            })
        );
        let mut short_out = [0.0f32; 31];
        assert_eq!(
            dequantize_block(DType::Q8_0, &block, &mut short_out),
            Err(TensorError::BufferTooSmall {
                needed: 32,
                actual: 31,
            })
        );
    }

    #[test]
    fn q8_0_synthetic_block_and_tensor_decode() {
        let d = f16_to_f32(0x3400);
        assert_eq!(d, 0.25);
        let mut q = [0i8; 32];
        for (j, slot) in q.iter_mut().enumerate() {
            *slot = match j {
                0 => -128,
                31 => 127,
                _ => (j as i32 - 16) as i8,
            };
        }
        let block = q8_block(0x3400, &q);
        let expected: Vec<f32> = q.iter().map(|&value| (value as f32) * d).collect();
        assert_eq!(expected[0], -32.0);
        assert_eq!(expected[15], -0.25);
        assert_eq!(expected[16], 0.0);
        assert_eq!(expected[31], 31.75);

        let mut decoded = [0.0f32; 32];
        dequantize_block(DType::Q8_0, &block, &mut decoded).unwrap();
        assert_eq!(decoded.as_slice(), expected.as_slice());
        // The reference dequantize_q8_0 and the Python reference both produce this checksum.
        assert_eq!(fnv1a_f32(&decoded), 0xb9d9_903c_25b7_8ede);

        let two_rows = [block.clone(), block.clone()].concat();
        let tensor = Tensor::new(DType::Q8_0, [2, 32], two_rows).unwrap();
        assert_eq!(tensor.row_count(), 2);
        assert_eq!(tensor.row_stride_bytes(), 34);
        assert_eq!(
            tensor.dequantize_to_f32().unwrap().as_slice(),
            [expected.as_slice(), expected.as_slice()].concat()
        );
        assert_eq!(
            tensor.dequantize_row(1).unwrap().as_slice(),
            expected.as_slice()
        );
    }

    #[test]
    fn q4_0_synthetic_block_has_low_then_high_nibble_order() {
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&half_bytes(0x4000));
        block[2] = 0x21;
        block[3] = 0x8f;
        let d = 2.0f32;
        let expected: Vec<f32> = (0..32)
            .map(|index| {
                let byte = block[2 + (index % 16)];
                let q = if index < 16 {
                    (byte & 15) as i32 - 8
                } else {
                    (byte >> 4) as i32 - 8
                };
                q as f32 * d
            })
            .collect();
        assert_eq!(expected[0], -14.0);
        assert_eq!(expected[1], 14.0);
        assert_eq!(expected[2], -16.0);
        assert_eq!(expected[16], -12.0);
        assert_eq!(expected[17], 0.0);
        assert_eq!(expected[18], -16.0);

        let tensor = Tensor::new(DType::Q4_0, [32], block).unwrap();
        let decoded = tensor.dequantize_to_f32().unwrap();
        assert_eq!(decoded.as_slice(), expected.as_slice());
        // The reference dequantize_q4_0 and the Python reference both produce this checksum.
        assert_eq!(fnv1a_f32(decoded.as_slice()), 0x0f83_3800_8c7d_3f32);
    }

    fn q4_k_synthetic_block() -> (Vec<u8>, Vec<f32>) {
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&half_bytes(0x3c00)); // d = 1.0
        block[2..4].copy_from_slice(&half_bytes(0x3800)); // dmin = 0.5
        let scales = [
            (2u8 << 6) | 1,
            (1u8 << 6) | 3,
            (3u8 << 6) | 5,
            7,
            (1u8 << 6) | 2,
            (2u8 << 6) | 4,
            (3u8 << 6) | 6,
            8,
            (5u8 << 4) | 4,
            (6u8 << 4) | 6,
            (7u8 << 4) | 8,
            (8u8 << 4) | 10,
        ];
        block[4..16].copy_from_slice(&scales);
        block[16] = 0x21;
        block[16 + 32] = 0xa5;
        block[16 + 64] = 0xf1;
        block[16 + 96] = 0x7e;

        // Independently unpacked six-bit scale/minimum values for the eight sub-blocks.
        let scale_j: [f32; 8] = [1.0, 3.0, 5.0, 7.0, 36.0, 22.0, 56.0, 10.0];
        let min_j: [f32; 8] = [2.0, 4.0, 6.0, 8.0, 21.0, 38.0, 55.0, 8.0];
        let d = 1.0f32;
        let dmin = 0.5f32;
        let mut expected = vec![0.0f32; 256];
        for g in 0..4 {
            let j0 = 2 * g;
            let j1 = 2 * g + 1;
            let d0 = d * scale_j[j0];
            let n0 = dmin * min_j[j0];
            let d1 = d * scale_j[j1];
            let n1 = dmin * min_j[j1];
            for l in 0..32 {
                let byte = block[16 + 32 * g + l];
                let lo = d0 * (byte & 15) as f32;
                let hi = d1 * (byte >> 4) as f32;
                expected[64 * g + l] = lo - n0;
                expected[64 * g + 32 + l] = hi - n1;
            }
        }
        (block, expected)
    }

    #[test]
    fn q4_k_synthetic_block_exercises_six_bit_scale_unpacking() {
        let (block, expected) = q4_k_synthetic_block();
        assert_eq!(expected[0], 0.0);
        assert_eq!(expected[32], 4.0);
        assert_eq!(expected[64], 22.0);
        assert_eq!(expected[96], 66.0);
        assert_eq!(expected[128], 25.5);
        assert_eq!(expected[160], 311.0);
        assert_eq!(expected[192], 756.5);
        assert_eq!(expected[224], 66.0);

        let tensor = Tensor::new(DType::Q4_K, [256], block).unwrap();
        let decoded = tensor.dequantize_to_f32().unwrap();
        assert_eq!(decoded.as_slice(), expected.as_slice());
        // The reference dequantize_q4_K and the Python reference both produce this checksum.
        assert_eq!(fnv1a_f32(decoded.as_slice()), 0x2efa_5218_eb1c_46ec);
        assert_eq!(
            tensor.dequantize_row(0).unwrap().as_slice(),
            expected.as_slice()
        );
    }

    fn q6_k_synthetic_block() -> (Vec<u8>, Vec<f32>) {
        let mut block = vec![0u8; 210];
        block[0] = 0x5a; // ql[0] = a for n=0, l=0
        block[32] = 0xe7; // ql[32] = c for n=0, l=0
        block[128] = 0xd2; // qh[0]
        let scales: [i8; 16] = std::array::from_fn(|index| index as i8 - 3);
        for (index, &scale) in scales.iter().enumerate() {
            block[192 + index] = scale as u8;
        }
        block[208..210].copy_from_slice(&half_bytes(0x3800)); // d = 0.5

        let d = 0.5f32;
        let mut expected = vec![0.0f32; 256];
        for n in 0..2 {
            for l in 0..32 {
                let s = 8 * n + (l >> 4);
                let base = 128 * n + l;
                expected[base] = (d * scales[s] as f32) * -32.0;
                expected[base + 32] = (d * scales[s + 2] as f32) * -32.0;
                expected[base + 64] = (d * scales[s + 4] as f32) * -32.0;
                expected[base + 96] = (d * scales[s + 6] as f32) * -32.0;
            }
        }

        let h = 0xd2u8;
        let a = 0x5au8;
        let c = 0xe7u8;
        let q0 = ((a & 15) | ((h & 3) << 4)) as i32 - 32;
        let q1 = ((c & 15) | (((h >> 2) & 3) << 4)) as i32 - 32;
        let q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
        let q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
        expected[0] = (d * scales[0] as f32) * q0 as f32;
        expected[32] = (d * scales[2] as f32) * q1 as f32;
        expected[64] = (d * scales[4] as f32) * q2 as f32;
        expected[96] = (d * scales[6] as f32) * q3 as f32;
        (block, expected)
    }

    #[test]
    fn q6_k_synthetic_block_exercises_bit_planes_and_signed_scales() {
        let (block, expected) = q6_k_synthetic_block();
        assert_eq!(expected[0], -15.0);
        assert_eq!(expected[32], 12.5);
        assert_eq!(expected[64], -5.5);
        assert_eq!(expected[96], 45.0);
        assert_eq!(expected[128], -80.0);
        assert_eq!(expected[160], -112.0);
        assert_eq!(expected[192], -144.0);
        assert_eq!(expected[224], -176.0);

        let tensor = Tensor::new(DType::Q6_K, [256], block).unwrap();
        let decoded = tensor.dequantize_to_f32().unwrap();
        assert_eq!(decoded.as_slice(), expected.as_slice());
        // The reference dequantize_q6_K and the Python reference both produce this checksum.
        assert_eq!(fnv1a_f32(decoded.as_slice()), 0xb6f8_6e4b_ddd7_3d83);
        assert_eq!(
            tensor.dequantize_row(0).unwrap().as_slice(),
            expected.as_slice()
        );
    }

    #[test]
    fn f32_matvec_and_matmul_reference_values_are_exact() {
        let lhs = Tensor::from_f32([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            matvec_f32(&lhs, &[1.0, 2.0, 3.0]).unwrap().as_slice(),
            &[14.0, 32.0]
        );
        assert_eq!(
            matvec(&lhs, &[1.0, 2.0, 3.0]).unwrap().as_slice(),
            &[14.0, 32.0]
        );
        assert_eq!(
            matvec_f32(&lhs, &[1.0, 2.0]),
            Err(TensorError::DimensionMismatch {
                operation: "matvec_f32",
                left: 3,
                right: 2,
            })
        );

        let rhs = Tensor::from_f32([3, 2], vec![1.0, 0.0, 2.0, 1.0, 0.0, 2.0]).unwrap();
        let product = matmul_f32(&lhs, &rhs).unwrap();
        assert_eq!(product.dtype(), DType::F32);
        assert_eq!(product.shape(), &[2, 2]);
        assert_eq!(
            product.dequantize_to_f32().unwrap().as_slice(),
            &[5.0, 8.0, 14.0, 17.0]
        );
        assert_eq!(
            matmul_f32(&lhs, &lhs),
            Err(TensorError::DimensionMismatch {
                operation: "matmul_f32",
                left: 3,
                right: 2,
            })
        );

        let f16_tensor = Tensor::new(DType::F16, [1, 1], half_bytes(0x3c00).to_vec()).unwrap();
        assert_eq!(
            matvec_f32(&f16_tensor, &[1.0]),
            Err(TensorError::WrongDtype {
                operation: "matvec_f32",
                expected: DType::F32,
                actual: DType::F16,
            })
        );
        let vector_tensor = Tensor::from_f32([3], vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            matmul_f32(&lhs, &vector_tensor),
            Err(TensorError::WrongRank {
                operation: "matmul_f32",
                expected: 2,
                actual: 1,
            })
        );

        let zero_cols = Tensor::from_f32([2, 0], Vec::new()).unwrap();
        assert_eq!(matvec_f32(&zero_cols, &[]).unwrap().as_slice(), &[0.0, 0.0]);
        let zero_rows = Tensor::from_f32([0, 3], Vec::new()).unwrap();
        assert!(matvec_f32(&zero_rows, &[1.0, 2.0, 3.0]).unwrap().is_empty());
        let empty_rhs = Tensor::from_f32([0, 3], Vec::new()).unwrap();
        let empty_product = matmul_f32(&zero_cols, &empty_rhs).unwrap();
        assert_eq!(empty_product.shape(), &[2, 3]);
        assert_eq!(
            empty_product.dequantize_to_f32().unwrap().as_slice(),
            &[0.0; 6]
        );
    }

    #[test]
    fn matmul_is_deterministic_across_repeats() {
        let lhs = Tensor::from_f32(
            [3, 4],
            vec![
                0.1, -0.2, 0.3, 0.4, 1.5, 2.25, -3.125, 0.5, 7.0, -0.75, 0.0625, 2.0,
            ],
        )
        .unwrap();
        let rhs = Tensor::from_f32(
            [4, 3],
            vec![
                0.25, 0.5, -1.0, 1.0, -0.125, 0.75, 2.0, 0.0, 0.5, -0.5, 1.5, 0.25,
            ],
        )
        .unwrap();
        let first = matmul_f32(&lhs, &rhs).unwrap();
        assert_eq!(first.shape(), &[3, 3]);
        let first_values = first.dequantize_to_f32().unwrap();
        assert_eq!(first_values.len(), 9);
        // Explicit float32 multiply-then-add Python reference checksum.
        assert_eq!(fnv1a_f32(first_values.as_slice()), 0x7c8d_abf4_bf63_81e6);
        for _ in 0..64 {
            let again = matmul_f32(&lhs, &rhs).unwrap();
            assert_eq!(again, first);
            assert_eq!(
                fnv1a_f32(again.dequantize_to_f32().unwrap().as_slice()),
                0x7c8d_abf4_bf63_81e6
            );
        }
        assert!(first_values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn quantized_matvec_decodes_rows_then_dots_in_fixed_order() {
        let mut row0 = [0i8; 32];
        for (j, slot) in row0.iter_mut().enumerate() {
            *slot = j as i8 - 16;
        }
        let row1 = [1i8; 32];
        let data = [q8_block(0x3400, &row0), q8_block(0x3400, &row1)].concat();
        let matrix = Tensor::new(DType::Q8_0, [2, 32], data).unwrap();
        let input = [1.0f32; 32];
        let result = matvec(&matrix, &input).unwrap();
        assert_eq!(result.as_slice(), &[-4.0, 8.0]);
        assert_eq!(matvec(&matrix, &input).unwrap(), result);
        assert_eq!(
            matvec(&matrix, &[1.0f32; 31]),
            Err(TensorError::DimensionMismatch {
                operation: "matvec",
                left: 32,
                right: 31,
            })
        );
    }

    #[test]
    fn extended_legacy_and_k_blocks_match_bitinf_reference() {
        let bytes = decode_hex("803f00c0003f00bf");
        let bf16 = Tensor::new(DType::BF16, [2, 2], bytes).unwrap();
        let decoded = bf16.dequantize_to_f32().unwrap();
        assert_eq!(decoded.as_slice(), &[1.0, -2.0, 0.5, -0.5]);
        assert_eq!(fnv1a_f32(decoded.as_slice()), 0xdb95e9c0dd4c3888);
        assert_dequant_reference(
            DType::Q2_0,
            "003e557a9fc4e90e33587da2c7ec11365b80",
            &[0.0, 0.0, 0.0, 0.0, 1.5, 1.5, 3.0, 0.0],
            0xfaeceeac0f2ddd75,
        );
        assert_dequant_reference(
            DType::Q4_1,
            "003e00b49fc4e90e33587da2c7ec11365b80a5ca",
            &[22.25, 5.75, 13.25, 20.75, 4.25, 11.75, 19.25, 2.75],
            0xeb9e4fb07c8926d9,
        );
        assert_dequant_reference(
            DType::Q5_0,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14",
            &[4.5, -1.0, 1.5, -4.0, 6.5, -7.0, 3.5, -2.0],
            0xd49c11b1a7f18aa5,
        );
        assert_dequant_reference(
            DType::Q5_1,
            "003800b49fc4e90e33587da2c7ec11365b80a5caef14395e",
            &[9.25, 11.75, 14.25, 8.75, 11.25, 5.75, 0.25, 10.75],
            0x179a867cf53effc4,
        );
        assert_dequant_reference(
            DType::Q2_K,
            "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c5176003800b4",
            &[16.5, 0.0, 5.5, 11.0, 16.5, 0.0, 5.5, 11.0],
            0xff1a2d102978a0b3,
        );
        assert_dequant_reference(
            DType::Q3_K,
            "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d820038",
            &[40.5, -54.0, 13.5, -27.0, 40.5, -54.0, 13.5, -27.0],
            0x7b3e70d4756a91ff,
        );
        assert_dequant_reference(
            DType::Q5_K,
            "003e00b49fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c3156",
            &[1268.25, 12.75, 989.25, 477.75, 1454.25, 198.75, 1175.25, 663.75],
            0x0196fdf4ec425ee7,
        );
    }

    #[test]
    fn iq1_iq2_iq3_iq4_blocks_match_bitinf_reference() {
        assert_dequant_reference(
            DType::IQ1_S,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20",
            &[-1.3125, 0.1875, 1.6875, 1.6875, 1.6875, 0.1875, 1.6875, 0.1875],
            0x5571c3f0655a5c37,
        );
        assert_dequant_reference(
            DType::IQ1_M,
            "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d60000000000e00030",
            &[-0.1875, 1.3125, -0.1875, -0.1875, 1.3125, -0.1875, -1.6875, -0.1875],
            0x5588eca5f2afae4a,
        );
        assert_dequant_reference(
            DType::IQ2_XXS,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b70",
            &[-29.5625, 29.5625, 17.1875, -17.1875, 17.1875, -5.5, -17.1875, 5.5],
            0x62691c5e3f745950,
        );
        assert_dequant_reference(
            DType::IQ2_XS,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398",
            &[-5.5, 17.1875, -5.5, -29.5625, -5.5, -17.1875, 5.5, -5.5],
            0x20cc0e1369b54b35,
        );
        assert_dequant_reference(
            DType::IQ2_S,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0",
            &[-72.5625, 42.1875, -13.5, 13.5, -13.5, -72.5625, -42.1875, -13.5],
            0xe7c5b6fcc1f1c28b,
        );
        assert_dequant_reference(
            DType::IQ3_XXS,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10",
            &[-6.5, 4.5, -3.5, 1.5, -7.75, 3.5, 2.5, -2.5],
            0xfbea90d9f1da2ef4,
        );
        assert_dequant_reference(
            DType::IQ3_S,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7cc",
            &[-40.5, 121.5, -175.5, -94.5, -175.5, -94.5, 13.5, -40.5],
            0x50b72b3bbc22f4b4,
        );
        assert_dequant_reference(
            DType::IQ4_NL,
            "0038557a9fc4e90e33587da2c7ec11365b80",
            &[-17.5, 12.5, 56.5, -24.5, 6.5, 44.5, -32.5, 0.5],
            0x512b503f3e8b5379,
        );
        assert_dequant_reference(
            DType::IQ4_XS,
            "0038557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698e",
            &[32.5, -0.5, -34.5, 41.5, 5.0, -26.5, 52.0, 11.0],
            0x67d093d31cb47e24,
        );
    }

    #[test]
    fn gguf_payload_loading_validates_shapes_types_and_bounds() {
        let dense = Tensor::from_f32([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mut q = [0i8; 32];
        for (j, slot) in q.iter_mut().enumerate() {
            *slot = j as i8 - 16;
        }
        let q8_payload = [q8_block(0x3400, &q), q8_block(0x3400, &q)].concat();
        let image = build_gguf_image(&[
            ("dense", &[3u64, 2], 0u32, dense.data()),
            ("q8", &[32u64, 2], 8u32, &q8_payload),
        ]);

        let loaded_dense = gguf_tensor_from_bytes(&image, "dense").unwrap();
        assert_eq!(loaded_dense.dtype(), DType::F32);
        assert_eq!(loaded_dense.shape(), &[2, 3]);
        assert_eq!(loaded_dense, dense);

        let loaded_q8 = gguf_tensor_from_bytes(&image, "q8").unwrap();
        assert_eq!(loaded_q8.dtype(), DType::Q8_0);
        assert_eq!(loaded_q8.shape(), &[2, 32]);
        assert_eq!(loaded_q8.data(), q8_payload.as_slice());
        let decoded = loaded_q8.dequantize_to_f32().unwrap();
        assert_eq!(decoded.len(), 64);
        assert_eq!(decoded[0], -4.0);
        assert_eq!(decoded[31], 3.75);
        assert_eq!(
            gguf_tensor_from_bytes(&image, "missing"),
            Err(TensorError::TensorNotFound {
                name: "missing".to_string(),
            })
        );
        assert!(matches!(
            gguf_tensor_from_bytes(&image[..image.len() - 1], "q8"),
            Err(TensorError::GgufPayloadOutOfBounds { .. })
        ));

        let bad_type = build_gguf_image(&[("bad", &[1u64], 99u32, &[])]);
        assert_eq!(
            gguf_tensor_from_bytes(&bad_type, "bad"),
            Err(TensorError::UnknownGgmlType(99))
        );
        assert!(matches!(
            gguf_tensor_from_bytes(b"GGUF", "dense"),
            Err(TensorError::Gguf(_))
        ));

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "bitinf-engine-tensors-{}-{unique}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &image).unwrap();
        assert_eq!(load_gguf_tensor(&path, "dense").unwrap(), dense);
        assert_eq!(load_gguf_tensor(&path, "q8").unwrap(), loaded_q8);
        let all = load_gguf_tensors(&path).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].name, "dense");
        assert_eq!(all[0].tensor, dense);
        assert_eq!(all[1].name, "q8");
        assert_eq!(all[1].tensor, loaded_q8);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn f16_matmul_and_quantized_gemm_reference() {
        let lhs = f16_tensor([2, 2], &[0x3c00, 0x4000, 0x4200, 0x4400]);
        let rhs = f16_tensor([2, 2], &[0x3800, 0xbc00, 0x4000, 0x3400]);
        let product = matmul_f16(&lhs, &rhs).unwrap();
        assert_eq!(product.dtype(), DType::F32);
        assert_eq!(product.shape(), &[2, 2]);
        assert_eq!(
            product.dequantize_to_f32().unwrap().as_slice(),
            &[4.5, -0.5, 9.5, -2.0]
        );
        assert_eq!(gemm(&lhs, &rhs).unwrap(), product);
        let f32_lhs = Tensor::from_f32([1, 1], vec![1.0]).unwrap();
        assert_eq!(
            matmul_f16(&f32_lhs, &rhs),
            Err(TensorError::WrongDtype {
                operation: "matmul_f16",
                expected: DType::F16,
                actual: DType::F32,
            })
        );

        let mut row0 = [0i8; 32];
        for (j, slot) in row0.iter_mut().enumerate() {
            *slot = j as i8 - 16;
        }
        let row1 = [1i8; 32];
        let weights = Tensor::new(
            DType::Q8_0,
            [2, 32],
            [q8_block(0x3400, &row0), q8_block(0x3400, &row1)].concat(),
        )
        .unwrap();
        let mut activation_halves = Vec::with_capacity(64);
        for k in 0..32 {
            activation_halves.push(0x3c00); // 1.0
            activation_halves.push(if k == 0 { 0x3c00 } else { 0x0000 });
        }
        let activations = f16_tensor([32, 2], &activation_halves);
        let mixed = gemm(&weights, &activations).unwrap();
        assert_eq!(mixed.dtype(), DType::F32);
        assert_eq!(mixed.shape(), &[2, 2]);
        assert_eq!(
            mixed.dequantize_to_f32().unwrap().as_slice(),
            &[-4.0, -4.0, 8.0, 0.25]
        );
        assert_eq!(
            gemv(&weights, &[1.0f32; 32]).unwrap().as_slice(),
            &[-4.0, 8.0]
        );
    }
}
