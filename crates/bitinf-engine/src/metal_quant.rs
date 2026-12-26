//! Native quantized-weight execution layer built on the existing Metal GGML
//! GEMV kernels and the block codecs in [`crate::tensors`].
//!
//! [`QuantizedMatrix`] owns raw GGML block bytes plus a supported quantized
//! [`DType`] and a normalized two-dimensional matrix shape. Supported dtypes are
//! Q4_0, Q4_1, Q4_K, Q6_K, and Q8_0; validation and normalization from
//! [`Tensor`] payloads reuse [`crate::tensors::Tensor`]'s shape/block-size checks.
//!
//! # Execution
//!
//! [`QuantizedMatrix::gemv`] tries the native Metal fused dequantize+GEMV path
//! (through a thread-local [`MetalBackend`] cache, honoring
//! [`crate::metal_backend::metal_acceleration`], including `BITINF_METAL=off`)
//! and falls back to a scalar CPU implementation that decodes each block with
//! [`crate::tensors::dequantize_block`] and accumulates the dot product in
//! ascending column order. [`QuantizedMatrix::gemv_with_unit`] reports whether
//! Metal or the CPU fallback produced the result.
//!
//! [`QuantizedMatrix::gemm`] / [`QuantizedMatrix::forward_matrix`] handle a
//! batch of token rows: the Metal path uses native batched quantized GEMM
//! kernels that upload the weight blocks once per call and reuse them for all
//! tokens in one dispatch (output row-major `[tokens, rows]`), while the CPU
//! fallback loops the per-token GEMV reference. [`QuantizedMatrix::gemm_with_unit`]
//! reports the execution unit.
//!
//! # Parity and validation
//!
//! [`QuantizedMatrix::dequantize`] returns the full row-major F32 matrix using
//! the existing `tensors` codecs, and [`QuantizedMatrix::to_tensor`] reconstructs
//! the packed [`Tensor`]. Typed [`QuantError`] values cover unsupported dtypes,
//! tensor/payload errors, invalid shapes, GEMV vector length, and GEMM token/
//! input length mismatches.
//!
//! # Remaining gaps
//!
//! `model_forward` uses this layer for quantized projection weights and batched
//! prefill GEMM, but embedding/norm/bias tensors and KV caches remain F32, and
//! attention prefill is still token-by-token. There is no cross-request
//! batching, bias/activation fusion, quantized KV cache, or integration with
//! the `forward` Metal dispatch counters/cache (this module keeps its own
//! thread-local [`MetalBackend`] cache). Other GGML quantized dtypes (Q5_0,
//! Q5_1, Q2_K, Q3_K, Q5_K, IQ*, Q2_0, Q8_K, MXFP4) and F16/BF16 layers are not
//! handled here.

use std::cell::RefCell;
use std::fmt;
use std::path::Path;

use crate::forward::Matrix;
use crate::metal_backend::{self, MetalAcceleration, MetalBackend};
use crate::tensors::{self, DType, Tensor, TensorError};

/// Quantized dtypes supported by [`QuantizedMatrix`] (in preference order).
pub const SUPPORTED_DTYPES: [DType; 5] = [
    DType::Q4_0,
    DType::Q4_1,
    DType::Q4_K,
    DType::Q6_K,
    DType::Q8_0,
];

/// Typed failure of [`QuantizedMatrix`] construction or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// A block/tensor validation or GGUF loading error from `tensors`.
    Tensor(TensorError),
    /// The tensor dtype has no native quantized GEMV path in this layer.
    UnsupportedDType { dtype: DType },
    /// Empty/zero/overflowing matrix shape or malformed raw payload.
    Shape {
        operation: &'static str,
        detail: String,
    },
    /// A GEMV vector length does not match the matrix column count.
    DimensionMismatch {
        operation: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "quantized tensor error: {error}"),
            Self::UnsupportedDType { dtype } => {
                write!(f, "unsupported quantized matrix dtype `{}`", dtype.name())
            }
            Self::Shape { operation, detail } => {
                write!(f, "quantized matrix operation `{operation}` rejected its shape: {detail}")
            }
            Self::DimensionMismatch {
                operation,
                expected,
                actual,
            } => write!(
                f,
                "quantized matrix operation `{operation}`: expected vector length {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for QuantError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for QuantError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// Which execution path produced a [`QuantizedGemvResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedGemvUnit {
    /// The operation ran through the Metal backend.
    Metal,
    /// The operation ran through the scalar CPU fallback.
    CpuFallback,
}

/// Result of [`QuantizedMatrix::gemv_with_unit`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedGemvResult {
    pub values: Vec<f32>,
    pub unit: QuantizedGemvUnit,
}

/// Result of [`QuantizedMatrix::gemm_with_unit`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedGemmResult {
    pub values: Vec<f32>,
    pub unit: QuantizedGemvUnit,
}

/// A quantized matrix stored as raw GGML blocks.
///
/// `shape` is normalized to `[rows, cols]`; constructing from a rank-N tensor
/// keeps the last dimension as `cols` and flattens all leading dimensions into
/// `rows` (for a dense weight `[out_features, in_features]` this is unchanged).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedMatrix {
    dtype: DType,
    shape: [usize; 2],
    data: Vec<u8>,
}

thread_local! {
    /// Lazily opened Metal backend for quantized GEMV. Kept thread-local because
    /// the Metal device/handle types are not `Send`/`Sync`.
    static QUANTIZED_METAL_BACKEND: RefCell<Option<MetalBackend>> =
        const { RefCell::new(None) };
}

impl QuantizedMatrix {
    /// Construct from raw GGML block bytes and a logical shape.
    ///
    /// The shape is validated through [`Tensor::new`] (including block alignment
    /// and exact payload byte length) and normalized to `[rows, cols]`.
    pub fn from_raw<S: AsRef<[usize]>>(
        dtype: DType,
        shape: S,
        data: Vec<u8>,
    ) -> Result<Self, QuantError> {
        const OP: &str = "QuantizedMatrix::from_raw";
        if !SUPPORTED_DTYPES.contains(&dtype) {
            return Err(QuantError::UnsupportedDType { dtype });
        }
        let shape = shape.as_ref();
        if shape.is_empty() {
            return Err(QuantError::Shape {
                operation: OP,
                detail: "shape must have at least one dimension".to_string(),
            });
        }
        if let Some(index) = shape.iter().position(|&dim| dim == 0) {
            return Err(QuantError::Shape {
                operation: OP,
                detail: format!("shape dimension {index} is zero"),
            });
        }
        let tensor = Tensor::new(dtype, shape, data)?;
        Self::from_tensor_owned(tensor, OP)
    }

    /// Construct from an existing packed [`Tensor`], copying its raw bytes.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self, QuantError> {
        let dtype = tensor.dtype();
        if !SUPPORTED_DTYPES.contains(&dtype) {
            return Err(QuantError::UnsupportedDType { dtype });
        }
        Self::from_tensor_owned(tensor.clone(), "QuantizedMatrix::from_tensor")
    }

    /// Load a named tensor from an in-memory GGUF image and store its raw bytes.
    ///
    /// The GGUF directory/payload validation is delegated to
    /// [`crate::tensors::gguf_tensor_from_bytes`].
    pub fn from_gguf_bytes(bytes: &[u8], name: &str) -> Result<Self, QuantError> {
        let tensor = tensors::gguf_tensor_from_bytes(bytes, name)?;
        Self::from_tensor_owned(tensor, "QuantizedMatrix::from_gguf_bytes")
    }

    /// Load a named tensor from a GGUF file and store its raw bytes.
    ///
    /// The file header/payload validation is delegated to
    /// [`crate::tensors::load_gguf_tensor`].
    pub fn from_gguf_file(path: impl AsRef<Path>, name: &str) -> Result<Self, QuantError> {
        let tensor = tensors::load_gguf_tensor(path, name)?;
        Self::from_tensor_owned(tensor, "QuantizedMatrix::from_gguf_file")
    }

    /// Load a named tensor from an already-read [`crate::tensors::NamedTensor`].
    pub fn from_named_tensor(named: &crate::tensors::NamedTensor) -> Result<Self, QuantError> {
        Self::from_tensor(&named.tensor)
    }

    fn from_tensor_owned(tensor: Tensor, operation: &'static str) -> Result<Self, QuantError> {
        let dtype = tensor.dtype();
        if !SUPPORTED_DTYPES.contains(&dtype) {
            return Err(QuantError::UnsupportedDType { dtype });
        }
        if tensor.rank() == 0 {
            return Err(QuantError::Shape {
                operation,
                detail: "tensor shape must have at least one dimension".to_string(),
            });
        }
        let cols = tensor.row_len();
        let rows = tensor.row_count();
        if rows == 0 || cols == 0 {
            return Err(QuantError::Shape {
                operation,
                detail: format!("matrix dimensions must be positive, got {rows} x {cols}"),
            });
        }
        Ok(Self {
            dtype,
            shape: [rows, cols],
            data: tensor.into_data(),
        })
    }

    /// Storage dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Normalized matrix shape `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.shape[0], self.shape[1])
    }

    /// Number of matrix rows (`numel / cols`).
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Number of contiguous columns (the GEMV input length).
    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    /// Total logical elements.
    pub fn numel(&self) -> usize {
        self.rows() * self.cols()
    }

    /// Raw packed GGML block bytes, exactly as stored in the tensor payload.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Reconstruct the packed [`Tensor`] with normalized `[rows, cols]` shape.
    pub fn to_tensor(&self) -> Result<Tensor, QuantError> {
        Tensor::new(self.dtype, self.shape, self.data.clone()).map_err(QuantError::from)
    }

    /// Decode the whole matrix to row-major F32 values using `tensors` codecs.
    pub fn dequantize(&self) -> Result<Vec<f32>, QuantError> {
        const OP: &str = "QuantizedMatrix::dequantize";
        let block_elements = self.dtype.block_elements();
        let block_bytes = self.dtype.block_bytes();
        let numel = self
            .rows()
            .checked_mul(self.cols())
            .ok_or_else(|| QuantError::Shape {
                operation: OP,
                detail: "element count overflows usize".to_string(),
            })?;
        let mut values = vec![0.0f32; numel];
        for (block_index, block) in self.data.chunks_exact(block_bytes).enumerate() {
            let start = block_index * block_elements;
            tensors::dequantize_block(
                self.dtype,
                block,
                &mut values[start..start + block_elements],
            )?;
        }
        Ok(values)
    }

    /// Decode the whole matrix into an F32 [`Tensor`] of shape `[rows, cols]`.
    pub fn dequantize_tensor(&self) -> Result<Tensor, QuantError> {
        let values = self.dequantize()?;
        Tensor::from_f32(self.shape, values).map_err(QuantError::from)
    }

    /// Fused dequantize + matrix-vector product `[rows, cols] * [cols] -> [rows]`.
    ///
    /// Tries the Metal backend first and falls back to the scalar CPU path;
    /// use [`QuantizedMatrix::gemv_with_unit`] to observe which path ran.
    pub fn gemv(&self, vector: &[f32]) -> Result<Vec<f32>, QuantError> {
        Ok(self.gemv_with_unit(vector)?.values)
    }

    /// Like [`QuantizedMatrix::gemv`], but also reports the execution unit.
    pub fn gemv_with_unit(&self, vector: &[f32]) -> Result<QuantizedGemvResult, QuantError> {
        const OP: &str = "QuantizedMatrix::gemv";
        if vector.len() != self.cols() {
            return Err(QuantError::DimensionMismatch {
                operation: OP,
                expected: self.cols(),
                actual: vector.len(),
            });
        }
        if let Some(values) =
            try_metal_gemv(self.dtype, &self.data, self.rows(), self.cols(), vector)
        {
            return Ok(QuantizedGemvResult {
                values,
                unit: QuantizedGemvUnit::Metal,
            });
        }
        Ok(QuantizedGemvResult {
            values: cpu_gemv(self.dtype, &self.data, self.rows(), self.cols(), vector),
            unit: QuantizedGemvUnit::CpuFallback,
        })
    }

    /// Fused dequantize + matrix-matrix product for a batch of token rows.
    ///
    /// `inputs` is row-major `[tokens, cols]` and the result is row-major
    /// `[tokens, rows]`. The Metal path uses a native batched quantized GEMM
    /// kernel that uploads the weight blocks once per call and reuses them for
    /// every token; the CPU fallback loops the per-token GEMV reference.
    pub fn gemm(&self, inputs: &[f32], tokens: usize) -> Result<Vec<f32>, QuantError> {
        Ok(self.gemm_with_unit(inputs, tokens)?.values)
    }

    /// Like [`QuantizedMatrix::gemm`], but also reports the execution unit.
    pub fn gemm_with_unit(
        &self,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<QuantizedGemmResult, QuantError> {
        const OP: &str = "QuantizedMatrix::gemm";
        if tokens == 0 {
            return Err(QuantError::Shape {
                operation: OP,
                detail: "tokens must be positive".to_string(),
            });
        }
        let expected = tokens
            .checked_mul(self.cols())
            .ok_or_else(|| QuantError::Shape {
                operation: OP,
                detail: "tokens * cols overflows usize".to_string(),
            })?;
        if inputs.len() != expected {
            return Err(QuantError::DimensionMismatch {
                operation: OP,
                expected,
                actual: inputs.len(),
            });
        }
        if let Some(values) = try_metal_gemm(
            self.dtype,
            &self.data,
            self.rows(),
            self.cols(),
            inputs,
            tokens,
        ) {
            return Ok(QuantizedGemmResult {
                values,
                unit: QuantizedGemvUnit::Metal,
            });
        }
        Ok(QuantizedGemmResult {
            values: cpu_gemm(
                self.dtype,
                &self.data,
                self.rows(),
                self.cols(),
                inputs,
                tokens,
            ),
            unit: QuantizedGemvUnit::CpuFallback,
        })
    }

    /// Apply this matrix to every row of a dense `[tokens, cols]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, QuantError> {
        const OP: &str = "QuantizedMatrix::forward_matrix";
        if input.cols() != self.cols() {
            return Err(QuantError::DimensionMismatch {
                operation: OP,
                expected: self.cols(),
                actual: input.cols(),
            });
        }
        let values = self.gemm(input.as_slice(), input.rows())?;
        Matrix::new(input.rows(), self.rows(), values).map_err(|error| QuantError::Shape {
            operation: OP,
            detail: error.to_string(),
        })
    }
}

/// Try the Metal backend for a validated quantized matrix GEMV.
///
/// Returns `None` when Metal acceleration is disabled (`BITINF_METAL` or
/// [`crate::metal_backend::set_metal_acceleration`]), no Metal device opens, or
/// the device call fails; the caller then runs [`cpu_gemv`].
fn try_metal_gemv(
    dtype: DType,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    vector: &[f32],
) -> Option<Vec<f32>> {
    if metal_backend::metal_acceleration() != MetalAcceleration::Auto {
        return None;
    }
    QUANTIZED_METAL_BACKEND.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(MetalBackend::open());
        }
        let backend = slot.as_ref()?;
        if !matches!(backend, MetalBackend::Metal(_)) {
            return None;
        }
        let result = match dtype {
            DType::Q4_0 => backend.q4_0_gemv_f32(blocks, rows, cols, vector),
            DType::Q4_1 => backend.q4_1_gemv_f32(blocks, rows, cols, vector),
            DType::Q4_K => backend.q4_k_gemv_f32(blocks, rows, cols, vector),
            DType::Q6_K => backend.q6_k_gemv_f32(blocks, rows, cols, vector),
            DType::Q8_0 => backend.q8_0_gemv_f32(blocks, rows, cols, vector),
            _ => return None,
        };
        result.ok()
    })
}

/// Try the Metal backend for a validated multi-token quantized GEMM. Returns
/// `None` when Metal acceleration is disabled, unavailable, or fails, so the
/// caller runs [`cpu_gemm`].
fn try_metal_gemm(
    dtype: DType,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    tokens: usize,
) -> Option<Vec<f32>> {
    if metal_backend::metal_acceleration() != MetalAcceleration::Auto {
        return None;
    }
    QUANTIZED_METAL_BACKEND.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(MetalBackend::open());
        }
        let backend = slot.as_ref()?;
        if !matches!(backend, MetalBackend::Metal(_)) {
            return None;
        }
        let result = match dtype {
            DType::Q4_0 => backend.q4_0_gemm_f32(blocks, rows, cols, inputs, tokens),
            DType::Q4_1 => backend.q4_1_gemm_f32(blocks, rows, cols, inputs, tokens),
            DType::Q4_K => backend.q4_k_gemm_f32(blocks, rows, cols, inputs, tokens),
            DType::Q6_K => backend.q6_k_gemm_f32(blocks, rows, cols, inputs, tokens),
            DType::Q8_0 => backend.q8_0_gemm_f32(blocks, rows, cols, inputs, tokens),
            _ => return None,
        };
        result.ok()
    })
}

/// Scalar CPU fallback for batched GEMM: one validated per-token GEMV per row.
fn cpu_gemm(
    dtype: DType,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    tokens: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens * rows);
    for token in 0..tokens {
        let start = token * cols;
        out.extend(cpu_gemv(
            dtype,
            blocks,
            rows,
            cols,
            &inputs[start..start + cols],
        ));
    }
    out
}

/// Scalar CPU fallback: decode each block with `tensors::dequantize_block` and
/// dot with the shared vector in ascending column order for every row.
fn cpu_gemv(dtype: DType, blocks: &[u8], rows: usize, cols: usize, vector: &[f32]) -> Vec<f32> {
    let block_elements = dtype.block_elements();
    let block_bytes = dtype.block_bytes();
    let blocks_per_row = cols / block_elements;
    let mut decoded = vec![0.0f32; block_elements];
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut acc = 0.0f32;
        for block_index in 0..blocks_per_row {
            let block_start = (row * blocks_per_row + block_index) * block_bytes;
            let block = &blocks[block_start..block_start + block_bytes];
            tensors::dequantize_block(dtype, block, &mut decoded)
                .expect("QuantizedMatrix validated block bytes before execution");
            let vector_base = block_index * block_elements;
            for (value, weight) in decoded
                .iter()
                .zip(&vector[vector_base..vector_base + block_elements])
            {
                acc += value * weight;
            }
        }
        out.push(acc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::TensorError;

    fn seeded(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * 1.75);
        }
        out
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    /// Deterministic valid GGML blocks with finite F16 scales.
    fn seeded_blocks(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        let block_count = rows * (cols / block_elements);
        let mut state = seed;
        let mut out = Vec::with_capacity(block_count * block_bytes);
        for _ in 0..block_count {
            match dtype {
                DType::Q4_0 => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q4_1 => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    lcg_next(&mut state);
                    let sign = (((state >> 41) as u16) & 1) << 15;
                    let m = sign | 0x2c00u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&m.to_le_bytes());
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q4_K => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    lcg_next(&mut state);
                    let dmin = 0x2000u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&dmin.to_le_bytes());
                    for _ in 0..12 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..128 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q6_K => {
                    for _ in 0..128 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..64 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                }
                DType::Q8_0 => {
                    lcg_next(&mut state);
                    let scale = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&scale.to_le_bytes());
                    for _ in 0..32 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                other => unreachable!("unsupported test dtype {other:?}"),
            }
        }
        out
    }

    fn numeric_cases() -> [(DType, usize, usize); 5] {
        [
            (DType::Q4_0, 3, 128),
            (DType::Q4_1, 3, 128),
            (DType::Q4_K, 2, 512),
            (DType::Q6_K, 2, 512),
            (DType::Q8_0, 3, 128),
        ]
    }

    /// Reference CPU parity: dequantize the matrix with `tensors` codecs, then
    /// dot each row with the vector in ascending column order.
    fn dequantized_dot(matrix: &QuantizedMatrix, vector: &[f32]) -> Vec<f32> {
        let decoded = matrix.dequantize().unwrap();
        decoded
            .chunks_exact(matrix.cols())
            .map(|row| {
                row.iter()
                    .zip(vector)
                    .fold(0.0f32, |acc, (weight, input)| acc + weight * input)
            })
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, what: &str) -> f32 {
        assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
        let mut max_diff = 0.0f32;
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            let tolerance = atol + rtol * expected.abs();
            assert!(
                diff <= tolerance,
                "{what}[{index}]: actual={actual} expected={expected} diff={diff:e} tolerance={tolerance:e}"
            );
            max_diff = max_diff.max(diff);
        }
        max_diff
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gemv_uses_metal_and_matches_dequantized_dot_each_dtype() {
        metal_backend::set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(
            metal_backend::metal_acceleration(),
            MetalAcceleration::Auto,
            "unset BITINF_METAL for this Metal evidence test"
        );
        for (index, (dtype, rows, cols)) in numeric_cases().into_iter().enumerate() {
            let data = seeded_blocks(dtype, rows, cols, 0xb000 + index as u64);
            let matrix = QuantizedMatrix::from_raw(dtype, [rows, cols], data).unwrap();
            let vector = seeded(0xb100 + index as u64, cols);
            let expected = dequantized_dot(&matrix, &vector);
            let result = matrix.gemv_with_unit(&vector).unwrap();
            assert_eq!(
                result.unit,
                QuantizedGemvUnit::Metal,
                "expected Metal execution for {dtype:?}"
            );
            let max_diff = assert_close(
                &result.values,
                &expected,
                1e-4,
                1e-4,
                &format!("metal gemv {dtype:?}"),
            );
            assert_eq!(matrix.gemv(&vector).unwrap(), result.values);
            println!(
                "metal_quant gemv dtype={} rows={rows} cols={cols} unit=Metal max_abs_diff={max_diff:e}",
                dtype.name()
            );
        }
    }

    #[test]
    fn gemv_cpu_fallback_matches_dequantized_dot_each_dtype() {
        metal_backend::set_metal_acceleration(MetalAcceleration::CpuOnly);
        for (index, (dtype, rows, cols)) in numeric_cases().into_iter().enumerate() {
            let data = seeded_blocks(dtype, rows, cols, 0xb200 + index as u64);
            let matrix = QuantizedMatrix::from_raw(dtype, [rows, cols], data).unwrap();
            let vector = seeded(0xb300 + index as u64, cols);
            let expected = dequantized_dot(&matrix, &vector);
            let result = matrix.gemv_with_unit(&vector).unwrap();
            assert_eq!(
                result.unit,
                QuantizedGemvUnit::CpuFallback,
                "expected CPU fallback for {dtype:?}"
            );
            let max_diff = assert_close(
                &result.values,
                &expected,
                1e-5,
                1e-5,
                &format!("cpu gemv {dtype:?}"),
            );
            println!(
                "metal_quant cpu fallback dtype={} rows={rows} cols={cols} max_abs_diff={max_diff:e}",
                dtype.name()
            );
        }
        metal_backend::set_metal_acceleration(MetalAcceleration::Auto);
    }

    #[test]
    fn from_tensor_normalizes_and_roundtrips() {
        let data = seeded_blocks(DType::Q4_0, 2, 32, 0xb400);
        let tensor = Tensor::new(DType::Q4_0, [2, 32], data.clone()).unwrap();
        let matrix = QuantizedMatrix::from_tensor(&tensor).unwrap();
        assert_eq!(matrix.dtype(), DType::Q4_0);
        assert_eq!(matrix.shape(), (2, 32));
        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.cols(), 32);
        assert_eq!(matrix.numel(), 64);
        assert_eq!(matrix.data(), data.as_slice());
        assert_eq!(matrix.to_tensor().unwrap(), tensor);
        let decoded = tensor.dequantize_to_f32().unwrap();
        assert_eq!(matrix.dequantize().unwrap(), decoded.as_slice());
        let decoded_tensor = matrix.dequantize_tensor().unwrap();
        assert_eq!(decoded_tensor.dtype(), DType::F32);
        assert_eq!(decoded_tensor.shape(), &[2, 32]);
        assert_eq!(
            decoded_tensor.dequantize_to_f32().unwrap().as_slice(),
            decoded.as_slice()
        );

        // Rank-3 payload normalizes by flattening leading dimensions into rows.
        let data3 = seeded_blocks(DType::Q4_0, 6, 64, 0xb401);
        let tensor3 = Tensor::new(DType::Q4_0, [2, 3, 64], data3).unwrap();
        let matrix3 = QuantizedMatrix::from_tensor(&tensor3).unwrap();
        assert_eq!(matrix3.shape(), (6, 64));
        let vector = seeded(0xb402, 64);
        let expected = dequantized_dot(&matrix3, &vector);
        let got = matrix3.gemv(&vector).unwrap();
        assert_close(&got, &expected, 1e-4, 1e-4, "rank-3 normalized gemv");
    }

    fn build_gguf_image(name: &str, dims: &[u64], ggml_type: u32, data: &[u8]) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&1u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&ggml_type.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        let data_offset = header.len().div_ceil(32) * 32;
        header.resize(data_offset, 0);
        header.extend_from_slice(data);
        header
    }

    #[test]
    fn loads_named_tensor_from_gguf_bytes_and_file() {
        let (rows, cols) = (3usize, 128usize);
        let data = seeded_blocks(DType::Q8_0, rows, cols, 0xb500);
        let image = build_gguf_image(
            "blk.0.weight",
            &[cols as u64, rows as u64],
            DType::Q8_0.ggml_type_id(),
            &data,
        );
        let matrix = QuantizedMatrix::from_gguf_bytes(&image, "blk.0.weight").unwrap();
        assert_eq!(matrix.dtype(), DType::Q8_0);
        assert_eq!(matrix.shape(), (rows, cols));
        assert_eq!(matrix.data(), data.as_slice());
        assert!(matches!(
            QuantizedMatrix::from_gguf_bytes(&image, "missing"),
            Err(QuantError::Tensor(TensorError::TensorNotFound { .. }))
        ));

        let path =
            std::env::temp_dir().join(format!("bitinf_metal_quant_{}.gguf", std::process::id()));
        std::fs::write(&path, &image).unwrap();
        let from_file = QuantizedMatrix::from_gguf_file(&path, "blk.0.weight").unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(from_file, matrix);
    }

    #[test]
    fn validation_errors_are_typed() {
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::F32, [2, 2], vec![0u8; 16]),
            Err(QuantError::UnsupportedDType { dtype: DType::F32 })
        ));
        let f32_tensor = Tensor::from_f32([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(matches!(
            QuantizedMatrix::from_tensor(&f32_tensor),
            Err(QuantError::UnsupportedDType { dtype: DType::F32 })
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::Q4_0, [0usize, 32], Vec::new()),
            Err(QuantError::Shape { .. })
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::Q4_0, [], Vec::new()),
            Err(QuantError::Shape { .. })
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::Q4_0, [2, 30], vec![0u8; 1]),
            Err(QuantError::Tensor(_))
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::Q4_0, [2, 32], vec![0u8; 17]),
            Err(QuantError::Tensor(_))
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(DType::Q4_K, [1, 512], vec![0u8; 144]),
            Err(QuantError::Tensor(_))
        ));
        let matrix = QuantizedMatrix::from_raw(
            DType::Q4_1,
            [2, 32],
            seeded_blocks(DType::Q4_1, 2, 32, 0xb600),
        )
        .unwrap();
        assert!(matches!(
            matrix.gemv(&[0.0; 31]),
            Err(QuantError::DimensionMismatch {
                operation: "QuantizedMatrix::gemv",
                expected: 32,
                actual: 31
            })
        ));
    }

    fn gemm_reference(matrix: &QuantizedMatrix, inputs: &[f32], tokens: usize) -> Vec<f32> {
        let decoded = matrix.dequantize().unwrap();
        let rows = matrix.rows();
        let cols = matrix.cols();
        let mut out = Vec::with_capacity(tokens * rows);
        for token in 0..tokens {
            let input = &inputs[token * cols..(token + 1) * cols];
            for row in 0..rows {
                let weights = &decoded[row * cols..(row + 1) * cols];
                out.push(
                    weights
                        .iter()
                        .zip(input)
                        .fold(0.0f32, |acc, (weight, value)| acc + weight * value),
                );
            }
        }
        out
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gemm_uses_metal_and_matches_dequantized_reference_for_batches_2_to_8() {
        metal_backend::set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(
            metal_backend::metal_acceleration(),
            MetalAcceleration::Auto,
            "unset BITINF_METAL for this Metal evidence test"
        );
        for (index, (dtype, rows, cols)) in numeric_cases().into_iter().enumerate() {
            let data = seeded_blocks(dtype, rows, cols, 0xc000 + index as u64);
            let matrix = QuantizedMatrix::from_raw(dtype, [rows, cols], data).unwrap();
            let mut worst = 0.0f32;
            for tokens in 2..=8usize {
                let seed = 0xc100 + index as u64 * 0x10 + tokens as u64;
                let inputs = seeded(seed, tokens * cols);
                let expected = gemm_reference(&matrix, &inputs, tokens);
                let result = matrix.gemm_with_unit(&inputs, tokens).unwrap();
                assert_eq!(
                    result.unit,
                    QuantizedGemvUnit::Metal,
                    "expected Metal GEMM for {dtype:?} tokens={tokens}"
                );
                let max_diff = assert_close(
                    &result.values,
                    &expected,
                    1e-4,
                    1e-4,
                    &format!("metal gemm {dtype:?} tokens={tokens}"),
                );
                worst = worst.max(max_diff);
                assert_eq!(matrix.gemm(&inputs, tokens).unwrap(), result.values);
                let input_matrix = Matrix::new(tokens, cols, inputs).unwrap();
                let forward_matrix = matrix.forward_matrix(&input_matrix).unwrap();
                assert_eq!(forward_matrix.shape(), (tokens, rows));
                assert_eq!(forward_matrix.as_slice(), result.values.as_slice());
            }
            println!(
                "metal_quant gemm dtype={} batches=2..8 unit=Metal worst_max_abs_diff={worst:e}",
                dtype.name()
            );
        }
    }

    #[test]
    fn gemm_cpu_fallback_matches_dequantized_reference_for_batches_2_to_8() {
        metal_backend::set_metal_acceleration(MetalAcceleration::CpuOnly);
        for (index, (dtype, rows, cols)) in numeric_cases().into_iter().enumerate() {
            let data = seeded_blocks(dtype, rows, cols, 0xd000 + index as u64);
            let matrix = QuantizedMatrix::from_raw(dtype, [rows, cols], data).unwrap();
            for tokens in 2..=8usize {
                let seed = 0xd100 + index as u64 * 0x10 + tokens as u64;
                let inputs = seeded(seed, tokens * cols);
                let expected = gemm_reference(&matrix, &inputs, tokens);
                let result = matrix.gemm_with_unit(&inputs, tokens).unwrap();
                assert_eq!(
                    result.unit,
                    QuantizedGemvUnit::CpuFallback,
                    "expected CPU GEMM fallback for {dtype:?} tokens={tokens}"
                );
                assert_close(
                    &result.values,
                    &expected,
                    1e-5,
                    1e-5,
                    &format!("cpu gemm {dtype:?} tokens={tokens}"),
                );
                let input_matrix = Matrix::new(tokens, cols, inputs).unwrap();
                let forward_matrix = matrix.forward_matrix(&input_matrix).unwrap();
                assert_eq!(forward_matrix.shape(), (tokens, rows));
                assert_eq!(forward_matrix.as_slice(), result.values.as_slice());
            }
        }
        metal_backend::set_metal_acceleration(MetalAcceleration::Auto);
    }

    #[test]
    fn gemm_invalid_inputs_are_typed() {
        let matrix = QuantizedMatrix::from_raw(
            DType::Q4_0,
            [2, 32],
            seeded_blocks(DType::Q4_0, 2, 32, 0xe000),
        )
        .unwrap();
        assert!(matches!(
            matrix.gemm(&[], 0),
            Err(QuantError::Shape {
                operation: "QuantizedMatrix::gemm",
                ..
            })
        ));
        assert!(matches!(
            matrix.gemm(&[0.0; 63], 2),
            Err(QuantError::DimensionMismatch {
                operation: "QuantizedMatrix::gemm",
                expected: 64,
                actual: 63
            })
        ));
        let wrong_cols = Matrix::new(2, 16, vec![0.0; 32]).unwrap();
        assert!(matches!(
            matrix.forward_matrix(&wrong_cols),
            Err(QuantError::DimensionMismatch {
                operation: "QuantizedMatrix::forward_matrix",
                expected: 32,
                actual: 16
            })
        ));
    }
}
