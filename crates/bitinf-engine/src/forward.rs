//! Transformer forward primitives: typed F32 matrices, normalization, RoPE,
//! attention with a KV cache, feed-forward blocks, MoE routing, embeddings, and
//! softmax.
//!
//! # Scope
//!
//! Every scalar kernel here is a single-threaded, scalar IEEE-754 `f32`
//! reference with a fixed accumulation order. Linear layers use the
//! GGUF orientation: weights are `[out_features, in_features]` and
//! compute `y = W * x (+ bias)`. Tokens in matrices are rows
//! (`[tokens, features]`).
//!
//! * [`Matrix`] is the compute-facing dense `f32` helper. It can be converted to
//!   and from [`crate::tensors::Tensor`] (any supported GGML dtype is dequantized
//!   to `f32` on the way in; conversion out always produces `F32`).
//! * [`RmsNorm`] computes `x * w / sqrt(mean(x^2) + eps)` and [`LayerNorm`]
//!   computes `(x - mean) * w / sqrt(var + eps) + b`.
//! * [`Rope`] applies rotary position embeddings per head. The default pairing is
//!   half-split (LLaMA/Qwen-style: `(x[i], x[i + rotary_dim / 2])`); adjacent
//!   pairing `(x[2i], x[2i + 1])` is available through [`RopePairing::Adjacent`].
//!   Dimensions beyond `rotary_dim` are copied through unchanged.
//! * [`scaled_dot_product_attention`] is the single-head reference over
//!   `[queries, head_dim]` and `[keys, head_dim]`. [`Attention`] adds grouped
//!   query heads (GQA/MQA) and appends every token's K/V to a [`KvCache`] before
//!   attending over the whole cached history, so decoding is causal by
//!   construction. [`Attention::forward`] processes a whole token sequence
//!   token-by-token through the same path (no parallel prefill kernel).
//! * [`Linear`], [`Mlp`], and [`GatedFfn`] are dense feed-forward building blocks.
//!   Gated FFN computes `down(activation(gate(x)) * up(x))`.
//! * [`KvCache`] is a dense, fixed-capacity `f32` cache laid out as
//!   `[capacity, num_kv_heads, head_dim]`, with append, read, truncate, and clear.
//! * [`MoeRouter`] / [`moe_top_k_route`] select the highest router logits (ties
//!   go to the lower expert index) and softmax-normalize the selected logits.
//! * [`embedding_lookup`] and [`embedding_lookup_sequence`] gather rows from a
//!   `[vocab, hidden]` matrix; [`softmax`] is max-shifted for stability.
//!
//! # Optional Apple Metal acceleration
//!
//! [`Matrix::matmul`], [`Matrix::matvec`], [`softmax`], and cached attention
//! ([`Attention::forward_step`], also used token-by-token by
//! [`Attention::forward`]) dispatch large shapes to [`crate::metal_backend`]'s
//! runtime-compiled kernels on macOS when a system-default Metal device is
//! available:
//!
//! * matvec with `rows * cols >= FORWARD_MATVEC_MIN_MACS` (1,048,576);
//! * matmul with `rows * inner * cols >= FORWARD_MATMUL_MIN_MACS` (1,048,576);
//! * softmax with at least `FORWARD_SOFTMAX_MIN_LEN` (4096) elements;
//! * a cached attention step with `queries * keys * num_heads * head_dim >=
//!   FORWARD_GQA_ATTENTION_MIN_MACS` (1,048,576), using the multi-head/GQA
//!   Metal kernel on the token-major KV cache slice;
//! * [`rms_norm`] / [`layer_norm`] with at least 1024 elements;
//! * [`Rope`] (`apply_head`, `apply_heads`, `apply_sequence`) with at least
//!   1024 element pairs (`seq_len * num_heads * rotary_dim / 2`);
//! * [`Activation::Silu`] / [`Mlp`] / [`GatedFfn`] activation work with at
//!   least 4096 elements (fused SiLU-gate for `GatedFfn`).
//!
//! Smaller shapes and every other operation in this module stay on the scalar
//! CPU code above. Selection is exposed per thread through
//! [`crate::metal_backend::set_metal_acceleration`] with
//! [`MetalAcceleration::Auto`](crate::metal_backend::MetalAcceleration::Auto) as
//! the default, and can be forced to the CPU for all threads with the
//! `BITINF_METAL` environment variable (`off`, `0`, `false`, `cpu`, `disable`,
//! or `disabled`). Disabled policy, a missing device, a failed MSL compile, or a
//! failed dispatch all fall back to the scalar CPU path. The Metal device and
//! its runtime-compiled kernels are opened lazily and cached per thread, so the
//! first eligible call on each thread pays the MSL compile cost. The GPU kernels
//! are synchronous with fixed per-output accumulation order, so repeated calls
//! are deterministic.
//!
//! Metal results differ from the scalar reference within documented tolerances:
//! matmul/matvec/attention/norm/RoPE/activation
//! `|metal - cpu| <= 1e-4 + 1e-4 * |cpu|`, softmax
//! `|metal - cpu| <= 1e-5 + 1e-4 * |cpu|`. Dispatch counters and the last
//! fallback error are available from
//! [`crate::metal_backend::forward_metal_stats`] and
//! [`crate::metal_backend::last_forward_metal_error`].
//!
//! # Unsupported backends and performance
//!
//! CUDA, HIP, SYCL, and Vulkan kernels, SIMD, quantized kernels, and
//! tensor-core/batched GEMM are not part of this module; large F32 operands can
//! use the Metal kernels routed through [`crate::metal_backend`] as listed above,
//! and the only other bridge is dequantize-on-load through
//! [`Matrix::from_tensor`]. The scalar operations
//! are naive loops: matmul is `O(m*n*k)`, attention is
//! `O(tokens^2 * heads * head_dim)` during prefill and `O(cache_len * heads *
//! head_dim)` per decoded token, and the KV cache is dense with no paging, ring
//! reuse, or quantization. There is no flash attention, sliding-window/ALiBi or
//! custom mask support, dropout, LoRA/adapters, tensor parallelism, speculative
//! decoding, MTP, or model-specific RoPE scaling (NTK/YaRN/linear scaling). RoPE
//! angles are computed with `f32` `powf`/`sin_cos`; positions beyond 2^24 lose
//! integer precision when cast to `f32`. The Metal kernels are also unoptimized
//! (one thread per row/output, serial inner loops, one-thread softmax, fresh
//! buffers and a blocking wait per call); these kernels prioritize readable,
//! deterministic correctness over throughput.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::tensors::{dequantize_block, expected_bytes, DType, Tensor, TensorError};

/// Error returned by the forward primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForwardError {
    /// An operation needs at least one element.
    EmptyInput { operation: &'static str },
    /// A shape/configuration dimension must be nonzero.
    ZeroDimension {
        operation: &'static str,
        name: &'static str,
    },
    /// Element-count arithmetic overflowed `usize`.
    ShapeOverflow { operation: &'static str },
    /// Two participating dimensions do not agree.
    DimensionMismatch {
        operation: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A flat buffer does not have the required number of elements.
    BufferLengthMismatch {
        operation: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A row/column/position/head/token index is outside the available range.
    IndexOutOfBounds {
        operation: &'static str,
        index: usize,
        len: usize,
    },
    /// A scalar configuration value or relation is invalid.
    InvalidArgument {
        operation: &'static str,
        message: String,
    },
    /// Appending to a KV cache at full capacity.
    CacheFull { capacity: usize },
    /// An error bubbled up from [`crate::tensors`].
    Tensor(TensorError),
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { operation } => write!(f, "{operation}: input is empty"),
            Self::ZeroDimension { operation, name } => {
                write!(f, "{operation}: dimension {name} must be nonzero")
            }
            Self::ShapeOverflow { operation } => {
                write!(f, "{operation}: element count overflowed usize")
            }
            Self::DimensionMismatch {
                operation,
                expected,
                actual,
            } => write!(f, "{operation}: expected {expected}, got {actual}"),
            Self::BufferLengthMismatch {
                operation,
                expected,
                actual,
            } => write!(f, "{operation}: expected {expected} elements, got {actual}"),
            Self::IndexOutOfBounds {
                operation,
                index,
                len,
            } => write!(
                f,
                "{operation}: index {index} is out of bounds for length {len}"
            ),
            Self::InvalidArgument { operation, message } => {
                write!(f, "{operation}: {message}")
            }
            Self::CacheFull { capacity } => {
                write!(f, "KV cache is full (capacity {capacity} tokens)")
            }
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
        }
    }
}

impl std::error::Error for ForwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for ForwardError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

fn invalid(operation: &'static str, message: impl Into<String>) -> ForwardError {
    ForwardError::InvalidArgument {
        operation,
        message: message.into(),
    }
}

fn validate_positive(
    operation: &'static str,
    name: &'static str,
    value: usize,
) -> Result<(), ForwardError> {
    if value == 0 {
        Err(ForwardError::ZeroDimension { operation, name })
    } else {
        Ok(())
    }
}

fn validate_positive_scalar(
    operation: &'static str,
    name: &'static str,
    value: f32,
) -> Result<(), ForwardError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(
            operation,
            format!("{name} must be finite and positive, got {value}"),
        ))
    }
}

/// A dense row-major `f32` matrix: `rows` tokens/features by `cols` elements.
///
/// `rows` and `cols` must both be nonzero and `data.len()` must equal
/// `rows * cols`. Rows are contiguous, so `row(i)` is `x[i, ..]`.
#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
    gpu_handle: Arc<Mutex<Option<u64>>>,
    gpu_failed: Arc<AtomicBool>,
}

impl PartialEq for Matrix {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows && self.cols == other.cols && self.data == other.data
    }
}

impl Matrix {
    /// Construct a matrix from row-major data, validating dimensions and length.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, ForwardError> {
        let operation = "Matrix::new";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let len = rows
            .checked_mul(cols)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if data.len() != len {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: len,
                actual: data.len(),
            });
        }
        Ok(Self {
            rows,
            cols,
            data,
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Construct a zero-filled matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, ForwardError> {
        let operation = "Matrix::zeros";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let len = rows
            .checked_mul(cols)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Construct a matrix from equally long rows. Empty input and empty rows are
    /// rejected.
    pub fn from_rows(rows: &[Vec<f32>]) -> Result<Self, ForwardError> {
        let operation = "Matrix::from_rows";
        let first = rows.first().ok_or(ForwardError::EmptyInput { operation })?;
        let cols = first.len();
        validate_positive(operation, "cols", cols)?;
        let len = rows
            .len()
            .checked_mul(cols)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let mut data = Vec::with_capacity(len);
        for row in rows {
            if row.len() != cols {
                return Err(ForwardError::BufferLengthMismatch {
                    operation,
                    expected: cols,
                    actual: row.len(),
                });
            }
            data.extend_from_slice(row);
        }
        Ok(Self {
            rows: rows.len(),
            cols,
            data,
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Wrap a rank-2 [`Tensor`], dequantizing it to `f32` if needed.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self, ForwardError> {
        let operation = "Matrix::from_tensor";
        let shape = tensor.shape();
        if shape.len() != 2 {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: 2,
                actual: shape.len(),
            });
        }
        let values = tensor.dequantize_to_f32()?.into_vec();
        Self::new(shape[0], shape[1], values)
    }

    /// Copy this matrix into a rank-2 `F32` [`Tensor`].
    pub fn to_tensor(&self) -> Result<Tensor, ForwardError> {
        Ok(Tensor::from_f32_slice([self.rows, self.cols], &self.data)?)
    }

    /// Number of rows (tokens or output features).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (features per row).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the matrix has no elements. Valid matrices always have nonzero
    /// dimensions, so this is always `false`; it mirrors collection conventions.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Row-major element storage.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable row-major element storage.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consume the matrix and return its row-major data.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Borrow one row.
    pub fn row(&self, row: usize) -> Result<&[f32], ForwardError> {
        if row >= self.rows {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::row",
                index: row,
                len: self.rows,
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Mutably borrow one row.
    pub fn row_mut(&mut self, row: usize) -> Result<&mut [f32], ForwardError> {
        if row >= self.rows {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::row_mut",
                index: row,
                len: self.rows,
            });
        }
        let start = row * self.cols;
        Ok(&mut self.data[start..start + self.cols])
    }

    /// Read one element.
    pub fn get(&self, row: usize, col: usize) -> Result<f32, ForwardError> {
        if row >= self.rows {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::get",
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::get",
                index: col,
                len: self.cols,
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Write one element.
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> Result<(), ForwardError> {
        if row >= self.rows {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::set",
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::set",
                index: col,
                len: self.cols,
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Transpose to `[cols, rows]`.
    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.data.len()];
        for (row, values) in self.data.chunks_exact(self.cols).enumerate() {
            for (col, &value) in values.iter().enumerate() {
                data[col * self.rows + row] = value;
            }
        }
        Matrix {
            rows: self.cols,
            cols: self.rows,
            data,
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        }
    }

    fn gpu_matvec(&self, vector: &[f32]) -> Option<Vec<f32>> {
        if !Linear::gpu_dense_enabled()
            || self.rows.saturating_mul(self.cols) < gpu_dense_min_elements()
            || self.gpu_failed.load(Ordering::Relaxed)
        {
            return None;
        }
        let backend = crate::cuda_backend::global_gpu_backend()?;
        let mut handle_guard = self.gpu_handle.lock().ok()?;
        let handle = if let Some(handle) = *handle_guard {
            handle
        } else {
            let mut gpu = backend.lock().ok()?;
            let byte_len = self.data.len().checked_mul(std::mem::size_of::<f32>())?;
            let bytes =
                unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), byte_len) };
            let handle = match gpu.upload_raw(bytes) {
                Ok(handle) => handle,
                Err(error) => {
                    self.gpu_failed.store(true, Ordering::Relaxed);
                    Linear::log_gpu_dense_fallback(&error.to_string());
                    return None;
                }
            };
            *handle_guard = Some(handle);
            handle
        };
        let mut gpu = backend.lock().ok()?;
        match gpu.gemv_f32_device(handle, vector, self.rows, self.cols) {
            Ok(output) => {
                Linear::log_gpu_dense_active(self.rows, self.cols);
                Some(output)
            }
            Err(error) => {
                self.gpu_failed.store(true, Ordering::Relaxed);
                Linear::log_gpu_dense_fallback(&error.to_string());
                None
            }
        }
    }

    /// Ensure this matrix has a device copy and return `(handle, rows, cols)`.
    /// Applies the same GPU-dense switch and minimum element count as the GPU
    /// path of [`Self::matvec`]; returns `None` when the matrix would stay on
    /// the host.
    pub(crate) fn gpu_handle_ready(
        &self,
        gpu: &mut crate::cuda_backend::CudaBackend,
    ) -> Option<(u64, usize, usize)> {
        if !Linear::gpu_dense_enabled()
            || self.rows.saturating_mul(self.cols) < gpu_dense_min_elements()
        {
            return None;
        }
        self.gpu_handle_ready_any_size(gpu)
    }

    /// Like [`Self::gpu_handle_ready`] but without the minimum element count,
    /// so small matrices consumed by a fused device kernel (for example the
    /// hyper-connection inject projection) can also live on the device.
    pub(crate) fn gpu_handle_ready_any_size(
        &self,
        gpu: &mut crate::cuda_backend::CudaBackend,
    ) -> Option<(u64, usize, usize)> {
        if !Linear::gpu_dense_enabled() || self.gpu_failed.load(Ordering::Relaxed) {
            return None;
        }
        let mut handle_guard = self.gpu_handle.lock().ok()?;
        if let Some(handle) = *handle_guard {
            return Some((handle, self.rows, self.cols));
        }
        let byte_len = self.data.len().checked_mul(std::mem::size_of::<f32>())?;
        let bytes =
            unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), byte_len) };
        match gpu.upload_raw(bytes) {
            Ok(handle) => {
                *handle_guard = Some(handle);
                Some((handle, self.rows, self.cols))
            }
            Err(error) => {
                self.gpu_failed.store(true, Ordering::Relaxed);
                Linear::log_gpu_dense_fallback(&error.to_string());
                None
            }
        }
    }

    /// Matrix-vector product: `[rows, cols] * [cols] -> [rows]`, accumulating in
    /// ascending column order. Large products may run on Metal when acceleration
    /// is enabled and available; results then match the scalar reference within
    /// the documented tolerance in the module docs, and all other cases use the
    /// scalar loop below.
    pub fn matvec(&self, vector: &[f32]) -> Result<Vec<f32>, ForwardError> {
        let operation = "Matrix::matvec";
        if vector.len() != self.cols {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: self.cols,
                actual: vector.len(),
            });
        }
        if let Some(out) =
            crate::metal_backend::metal_forward_matvec(&self.data, self.rows, self.cols, vector)
        {
            return Ok(out);
        }
        if let Some(out) = self.gpu_matvec(vector) {
            return Ok(out);
        }
        Ok(linear_forward_dense(self, vector, None))
    }

    /// Matrix-matrix product: `[m, k] * [k, n] -> [m, n]`, accumulating in
    /// ascending inner-dimension order. Large products may run on Metal when
    /// acceleration is enabled and available; results then match the scalar
    /// reference within the documented tolerance in the module docs, and all
    /// other cases use the scalar loop below.
    pub fn matmul(&self, rhs: &Matrix) -> Result<Matrix, ForwardError> {
        let operation = "Matrix::matmul";
        if self.cols != rhs.rows {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: self.cols,
                actual: rhs.rows,
            });
        }
        if let Some(out) = crate::metal_backend::metal_forward_matmul(
            &self.data, self.rows, self.cols, &rhs.data, rhs.cols,
        ) {
            return Matrix::new(self.rows, rhs.cols, out);
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            let left = &self.data[i * k..(i + 1) * k];
            for j in 0..n {
                let mut acc = 0.0f32;
                for (p, &left_value) in left.iter().enumerate() {
                    acc += left_value * rhs.data[p * n + j];
                }
                out[i * n + j] = acc;
            }
        }
        Matrix::new(m, n, out)
    }
}

/// Scalar dot product of two equally long, non-empty vectors.
pub fn dot(left: &[f32], right: &[f32]) -> Result<f32, ForwardError> {
    let operation = "dot";
    if left.is_empty() || right.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    if left.len() != right.len() {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: left.len(),
            actual: right.len(),
        });
    }
    let mut acc = 0.0f32;
    for (&a, &b) in left.iter().zip(right) {
        acc += a * b;
    }
    Ok(acc)
}

/// Numerically stable softmax over one non-empty vector (max-shifted).
///
/// Returns an error when the input is empty or the normalization sum is not a
/// finite positive number (for example all `-inf` inputs). Vectors of at least
/// `FORWARD_SOFTMAX_MIN_LEN` elements may run on Metal when acceleration is
/// enabled and available; results then match the scalar reference within the
/// tolerance documented in the module docs. Inputs containing non-finite values
/// are left to the scalar validation below, which produces the same errors.
pub fn softmax(input: &[f32]) -> Result<Vec<f32>, ForwardError> {
    let operation = "softmax";
    if input.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    if let Some(out) = crate::metal_backend::metal_forward_softmax(input) {
        return Ok(out);
    }
    let mut max = input[0];
    for &value in &input[1..] {
        if value > max {
            max = value;
        }
    }
    let mut out = Vec::with_capacity(input.len());
    let mut sum = 0.0f32;
    for &value in input {
        let exp = (value - max).exp();
        sum += exp;
        out.push(exp);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(invalid(
            operation,
            format!("softmax normalization sum is not usable ({sum})"),
        ));
    }
    for value in &mut out {
        *value /= sum;
    }
    Ok(out)
}

/// RMSNorm over one vector: `x_i * weight_i / sqrt(mean(x^2) + eps)`.
pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, ForwardError> {
    let operation = "rms_norm";
    if input.is_empty() || weight.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    if input.len() != weight.len() {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: input.len(),
            actual: weight.len(),
        });
    }
    validate_positive_scalar(operation, "eps", eps)?;
    if let Some(out) = crate::metal_backend::metal_forward_rms_norm(input, weight, eps) {
        return Ok(out);
    }
    let n = input.len() as f32;
    let mut sum_sq = 0.0f32;
    for &value in input {
        sum_sq += value * value;
    }
    let inv_rms = 1.0 / (sum_sq / n + eps).sqrt();
    Ok(input
        .iter()
        .zip(weight)
        .map(|(&value, &scale)| value * inv_rms * scale)
        .collect())
}

/// LayerNorm over one vector: `(x_i - mean) * weight_i / sqrt(var + eps) + bias_i`.
///
/// `var` is the biased (divide-by-`n`) variance.
pub fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, ForwardError> {
    let operation = "layer_norm";
    if input.is_empty() || weight.is_empty() || bias.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    if input.len() != weight.len() {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: input.len(),
            actual: weight.len(),
        });
    }
    if bias.len() != weight.len() {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: weight.len(),
            actual: bias.len(),
        });
    }
    validate_positive_scalar(operation, "eps", eps)?;
    if let Some(out) = crate::metal_backend::metal_forward_layer_norm(input, weight, bias, eps) {
        return Ok(out);
    }
    let n = input.len() as f32;
    let mut sum = 0.0f32;
    for &value in input {
        sum += value;
    }
    let mean = sum / n;
    let mut sum_sq_dev = 0.0f32;
    for &value in input {
        let delta = value - mean;
        sum_sq_dev += delta * delta;
    }
    let inv_std = 1.0 / (sum_sq_dev / n + eps).sqrt();
    Ok(input
        .iter()
        .zip(weight)
        .zip(bias)
        .map(|((&value, &scale), &offset)| (value - mean) * inv_std * scale + offset)
        .collect())
}

/// RMSNorm parameters with per-channel weights.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNorm {
    /// Validate a nonzero weight vector and a finite positive `eps`.
    pub fn new(weight: Vec<f32>, eps: f32) -> Result<Self, ForwardError> {
        let operation = "RmsNorm::new";
        if weight.is_empty() {
            return Err(ForwardError::EmptyInput { operation });
        }
        validate_positive_scalar(operation, "eps", eps)?;
        Ok(Self { weight, eps })
    }

    /// Per-channel scale weights.
    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    /// Normalization epsilon.
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Feature width.
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Normalize one feature vector.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        rms_norm(input, &self.weight, self.eps)
    }

    /// Normalize every row (token) of a `[tokens, dim]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        let operation = "RmsNorm::forward_matrix";
        if input.cols() != self.weight.len() {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: self.weight.len(),
                actual: input.cols(),
            });
        }
        let mut data = Vec::with_capacity(input.len());
        for row in input.as_slice().chunks_exact(input.cols()) {
            data.extend(self.forward(row)?);
        }
        Matrix::new(input.rows(), input.cols(), data)
    }
}

/// LayerNorm parameters with per-channel weights and biases.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    /// Validate matching non-empty weight/bias vectors and a finite positive `eps`.
    pub fn new(weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Result<Self, ForwardError> {
        let operation = "LayerNorm::new";
        if weight.is_empty() || bias.is_empty() {
            return Err(ForwardError::EmptyInput { operation });
        }
        if weight.len() != bias.len() {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: weight.len(),
                actual: bias.len(),
            });
        }
        validate_positive_scalar(operation, "eps", eps)?;
        Ok(Self { weight, bias, eps })
    }

    /// Per-channel scale weights.
    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    /// Per-channel biases.
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// Normalization epsilon.
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Feature width.
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Normalize one feature vector.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        layer_norm(input, &self.weight, &self.bias, self.eps)
    }

    /// Normalize every row (token) of a `[tokens, dim]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        let operation = "LayerNorm::forward_matrix";
        if input.cols() != self.weight.len() {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: self.weight.len(),
                actual: input.cols(),
            });
        }
        let mut data = Vec::with_capacity(input.len());
        for row in input.as_slice().chunks_exact(input.cols()) {
            data.extend(self.forward(row)?);
        }
        Matrix::new(input.rows(), input.cols(), data)
    }
}

/// How RoPE pairs elements within a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairing {
    /// Pair `(x[2i], x[2i + 1])` (GPT-J-style).
    Adjacent,
    /// Pair `(x[i], x[i + rotary_dim / 2])` (LLaMA/Qwen-style).
    HalfSplit,
}

/// Rotary position embedding parameters.
///
/// A pair `(i, j)` is rotated by `theta_i(position)`:
/// `y_i = x_i cos(theta) - x_j sin(theta)`, `y_j = x_i sin(theta) + x_j cos(theta)`,
/// where `theta = position * base^(-2i / rotary_dim)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    head_dim: usize,
    rotary_dim: usize,
    base: f32,
    pairing: RopePairing,
}

impl Rope {
    /// Create a half-split RoPE over the full `head_dim`.
    pub fn new(head_dim: usize, rotary_dim: usize, base: f32) -> Result<Self, ForwardError> {
        Self::with_pairing(head_dim, rotary_dim, base, RopePairing::HalfSplit)
    }

    /// Create RoPE with an explicit pairing convention.
    pub fn with_pairing(
        head_dim: usize,
        rotary_dim: usize,
        base: f32,
        pairing: RopePairing,
    ) -> Result<Self, ForwardError> {
        let operation = "Rope::with_pairing";
        validate_positive(operation, "head_dim", head_dim)?;
        validate_positive(operation, "rotary_dim", rotary_dim)?;
        if rotary_dim > head_dim {
            return Err(invalid(
                operation,
                format!("rotary_dim ({rotary_dim}) must not exceed head_dim ({head_dim})"),
            ));
        }
        if !rotary_dim.is_multiple_of(2) {
            return Err(invalid(
                operation,
                format!("rotary_dim must be even, got {rotary_dim}"),
            ));
        }
        validate_positive_scalar(operation, "base", base)?;
        Ok(Self {
            head_dim,
            rotary_dim,
            base,
            pairing,
        })
    }

    /// Total elements per head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Rotated elements per head (the rest pass through).
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// RoPE base (for example 10_000 or 1_000_000).
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Pairing convention.
    pub fn pairing(&self) -> RopePairing {
        self.pairing
    }

    fn rotate_head(&self, head: &mut [f32], position: usize) {
        let half = self.rotary_dim / 2;
        for pair in 0..half {
            let (i, j) = match self.pairing {
                RopePairing::Adjacent => (2 * pair, 2 * pair + 1),
                RopePairing::HalfSplit => (pair, pair + half),
            };
            let exponent = -2.0 * pair as f32 / self.rotary_dim as f32;
            let angle = position as f32 * self.base.powf(exponent);
            let (sin, cos) = angle.sin_cos();
            let x_i = head[i];
            let x_j = head[j];
            head[i] = x_i * cos - x_j * sin;
            head[j] = x_i * sin + x_j * cos;
        }
    }

    /// Rotate a single head vector in place at `position`.
    pub fn apply_head(&self, head: &mut [f32], position: usize) -> Result<(), ForwardError> {
        let operation = "Rope::apply_head";
        if head.len() != self.head_dim {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: self.head_dim,
                actual: head.len(),
            });
        }
        if let Some(rotated) = crate::metal_backend::metal_forward_rope(
            head,
            1,
            self.head_dim,
            self.rotary_dim,
            self.base,
            position,
            matches!(self.pairing, RopePairing::Adjacent),
        ) {
            head.copy_from_slice(&rotated);
            return Ok(());
        }
        self.rotate_head(head, position);
        Ok(())
    }

    /// Rotate `num_heads` contiguous heads at the same `position`.
    pub fn apply_heads(
        &self,
        input: &mut [f32],
        num_heads: usize,
        position: usize,
    ) -> Result<(), ForwardError> {
        let operation = "Rope::apply_heads";
        validate_positive(operation, "num_heads", num_heads)?;
        let expected = num_heads
            .checked_mul(self.head_dim)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if input.len() != expected {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected,
                actual: input.len(),
            });
        }
        if let Some(rotated) = crate::metal_backend::metal_forward_rope(
            input,
            num_heads,
            self.head_dim,
            self.rotary_dim,
            self.base,
            position,
            matches!(self.pairing, RopePairing::Adjacent),
        ) {
            input.copy_from_slice(&rotated);
            return Ok(());
        }
        for head in input.chunks_exact_mut(self.head_dim) {
            self.rotate_head(head, position);
        }
        Ok(())
    }

    /// Rotate a contiguous `[seq_len, num_heads, head_dim]` token block, where
    /// token `t` uses `position = start_position + t`.
    pub fn apply_sequence(
        &self,
        input: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        start_position: usize,
    ) -> Result<(), ForwardError> {
        let operation = "Rope::apply_sequence";
        validate_positive(operation, "num_heads", num_heads)?;
        let per_token = num_heads
            .checked_mul(self.head_dim)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let expected = seq_len
            .checked_mul(per_token)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if input.len() != expected {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected,
                actual: input.len(),
            });
        }
        if let Some(rotated) = crate::metal_backend::metal_forward_rope(
            input,
            num_heads,
            self.head_dim,
            self.rotary_dim,
            self.base,
            start_position,
            matches!(self.pairing, RopePairing::Adjacent),
        ) {
            input.copy_from_slice(&rotated);
            return Ok(());
        }
        for (token, token_values) in input.chunks_exact_mut(per_token).enumerate() {
            let position = start_position.checked_add(token).ok_or_else(|| {
                invalid(operation, "sequence position overflowed usize".to_string())
            })?;
            for head in token_values.chunks_exact_mut(self.head_dim) {
                self.rotate_head(head, position);
            }
        }
        Ok(())
    }
}

/// Dense `f32` KV cache laid out as `[capacity, num_kv_heads, head_dim]`.
///
/// Only the first [`KvCache::len`] positions are active. Storage is allocated once
/// in [`KvCache::new`]; `append` overwrites the next position and fails with
/// [`ForwardError::CacheFull`] at capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCache {
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    width: usize,
    len: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KvCache {
    /// Allocate an empty cache with `max_seq_len` token slots.
    pub fn new(
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "KvCache::new";
        validate_positive(operation, "max_seq_len", max_seq_len)?;
        validate_positive(operation, "num_kv_heads", num_kv_heads)?;
        validate_positive(operation, "head_dim", head_dim)?;
        let width = num_kv_heads
            .checked_mul(head_dim)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let total = max_seq_len
            .checked_mul(width)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        Ok(Self {
            max_seq_len,
            num_kv_heads,
            head_dim,
            width,
            len: 0,
            keys: vec![0.0; total],
            values: vec![0.0; total],
        })
    }

    /// Maximum number of tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of KV heads stored per token.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Elements per KV head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Elements per token across all KV heads (`num_kv_heads * head_dim`).
    pub fn row_len(&self) -> usize {
        self.width
    }

    /// Number of appended tokens.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been appended.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the cache reached `max_seq_len`.
    pub fn is_full(&self) -> bool {
        self.len == self.max_seq_len
    }

    /// Unused token slots.
    pub fn remaining(&self) -> usize {
        self.max_seq_len - self.len
    }

    /// Active keys, flattened as `[len, num_kv_heads, head_dim]`.
    pub fn keys(&self) -> &[f32] {
        &self.keys[..self.len * self.width]
    }

    /// Active values, flattened as `[len, num_kv_heads, head_dim]`.
    pub fn values(&self) -> &[f32] {
        &self.values[..self.len * self.width]
    }

    /// Keys for one token position across all KV heads.
    pub fn keys_at(&self, position: usize) -> Result<&[f32], ForwardError> {
        let operation = "KvCache::keys_at";
        if position >= self.len {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: position,
                len: self.len,
            });
        }
        let start = position * self.width;
        Ok(&self.keys[start..start + self.width])
    }

    /// Values for one token position across all KV heads.
    pub fn values_at(&self, position: usize) -> Result<&[f32], ForwardError> {
        let operation = "KvCache::values_at";
        if position >= self.len {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: position,
                len: self.len,
            });
        }
        let start = position * self.width;
        Ok(&self.values[start..start + self.width])
    }

    /// Keys for one head at one token position.
    pub fn key(&self, position: usize, head: usize) -> Result<&[f32], ForwardError> {
        let operation = "KvCache::key";
        if position >= self.len {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: position,
                len: self.len,
            });
        }
        if head >= self.num_kv_heads {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: head,
                len: self.num_kv_heads,
            });
        }
        let start = position * self.width + head * self.head_dim;
        Ok(&self.keys[start..start + self.head_dim])
    }

    /// Values for one head at one token position.
    pub fn value(&self, position: usize, head: usize) -> Result<&[f32], ForwardError> {
        let operation = "KvCache::value";
        if position >= self.len {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: position,
                len: self.len,
            });
        }
        if head >= self.num_kv_heads {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: head,
                len: self.num_kv_heads,
            });
        }
        let start = position * self.width + head * self.head_dim;
        Ok(&self.values[start..start + self.head_dim])
    }

    /// Append one token's K/V vectors (`num_kv_heads * head_dim` elements each).
    /// Returns the position written.
    pub fn append(&mut self, key: &[f32], value: &[f32]) -> Result<usize, ForwardError> {
        let operation = "KvCache::append";
        if key.len() != self.width {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: self.width,
                actual: key.len(),
            });
        }
        if value.len() != self.width {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: self.width,
                actual: value.len(),
            });
        }
        if self.len == self.max_seq_len {
            return Err(ForwardError::CacheFull {
                capacity: self.max_seq_len,
            });
        }
        let position = self.len;
        let start = position * self.width;
        self.keys[start..start + self.width].copy_from_slice(key);
        self.values[start..start + self.width].copy_from_slice(value);
        self.len += 1;
        Ok(position)
    }

    /// Drop positions `new_len..len`, allowing rollback to an earlier prefix.
    pub fn truncate(&mut self, new_len: usize) -> Result<(), ForwardError> {
        if new_len > self.len {
            return Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::truncate",
                index: new_len,
                len: self.len,
            });
        }
        self.len = new_len;
        Ok(())
    }

    /// Drop all positions while keeping the allocated capacity.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// Single-head scaled dot-product attention over row-major matrices.
///
/// `query` is `[q_len, head_dim]`, `key`/`value` are `[kv_len, head_dim]`, and the
/// result is `[q_len, head_dim]`. The scale is `1 / sqrt(head_dim)`.
///
/// With `causal = true`, query row `i` attends to key positions
/// `0..=(kv_len - q_len + i)` (lower-triangular when `q_len == kv_len`; all keys
/// for a single decode query). Causal mode requires `q_len <= kv_len`.
pub fn scaled_dot_product_attention(
    query: &Matrix,
    key: &Matrix,
    value: &Matrix,
    causal: bool,
) -> Result<Matrix, ForwardError> {
    let scale = 1.0 / (query.cols() as f32).sqrt();
    sdpa_impl(
        query,
        key,
        value,
        causal,
        scale,
        "scaled_dot_product_attention",
    )
}

/// [`scaled_dot_product_attention`] with an explicit finite positive `scale`.
pub fn scaled_dot_product_attention_with_scale(
    query: &Matrix,
    key: &Matrix,
    value: &Matrix,
    causal: bool,
    scale: f32,
) -> Result<Matrix, ForwardError> {
    sdpa_impl(
        query,
        key,
        value,
        causal,
        scale,
        "scaled_dot_product_attention_with_scale",
    )
}

fn sdpa_impl(
    query: &Matrix,
    key: &Matrix,
    value: &Matrix,
    causal: bool,
    scale: f32,
    operation: &'static str,
) -> Result<Matrix, ForwardError> {
    let head_dim = query.cols();
    if key.cols() != head_dim {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: head_dim,
            actual: key.cols(),
        });
    }
    if value.cols() != head_dim {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: head_dim,
            actual: value.cols(),
        });
    }
    if key.rows() != value.rows() {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: key.rows(),
            actual: value.rows(),
        });
    }
    let q_len = query.rows();
    let kv_len = key.rows();
    if causal && q_len > kv_len {
        return Err(invalid(
            operation,
            format!("causal attention needs q_len <= kv_len, got {q_len} > {kv_len}"),
        ));
    }
    validate_positive_scalar(operation, "scale", scale)?;

    let past = if causal { kv_len - q_len } else { 0 };
    let mut out = vec![0.0; q_len * head_dim];
    let mut logits = Vec::with_capacity(kv_len);
    for i in 0..q_len {
        let q = &query.data[i * head_dim..(i + 1) * head_dim];
        let allowed = if causal { past + i + 1 } else { kv_len };
        logits.clear();
        for j in 0..allowed {
            let k = &key.data[j * head_dim..(j + 1) * head_dim];
            let mut acc = 0.0f32;
            for (&q_value, &k_value) in q.iter().zip(k) {
                acc += q_value * k_value;
            }
            logits.push(acc * scale);
        }
        let probabilities = softmax(&logits)?;
        let out_row = &mut out[i * head_dim..(i + 1) * head_dim];
        for (j, &probability) in probabilities.iter().enumerate() {
            let v = &value.data[j * head_dim..(j + 1) * head_dim];
            for (slot, &v_value) in out_row.iter_mut().zip(v) {
                *slot += probability * v_value;
            }
        }
    }
    Matrix::new(q_len, head_dim, out)
}

/// Multi-head scaled dot-product attention with grouped KV heads and a dense KV
/// cache.
///
/// Query heads are grouped contiguously over KV heads: query head `h` reads KV
/// head `h / (num_heads / num_kv_heads)`. `num_heads` must be divisible by
/// `num_kv_heads`; equal head counts are standard multi-head attention and
/// `num_kv_heads == 1` is MQA.
#[derive(Debug, Clone, PartialEq)]
pub struct Attention {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Attention {
    /// Validate head counts and use `scale = 1 / sqrt(head_dim)`.
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "Attention::new";
        validate_attention_dims(operation, num_heads, num_kv_heads, head_dim)?;
        Ok(Self {
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

    /// Validate head counts and use an explicit finite positive `scale`.
    pub fn with_scale(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<Self, ForwardError> {
        let operation = "Attention::with_scale";
        validate_attention_dims(operation, num_heads, num_kv_heads, head_dim)?;
        validate_positive_scalar(operation, "scale", scale)?;
        Ok(Self {
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        })
    }

    /// Number of query heads.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Number of KV heads.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Elements per head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Logit scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    fn validate_cache(&self, operation: &'static str, cache: &KvCache) -> Result<(), ForwardError> {
        if cache.num_kv_heads() != self.num_kv_heads || cache.head_dim() != self.head_dim {
            return Err(invalid(
                operation,
                format!(
                    "KV cache shape {}x{} does not match attention {}x{}",
                    cache.num_kv_heads(),
                    cache.head_dim(),
                    self.num_kv_heads,
                    self.head_dim
                ),
            ));
        }
        Ok(())
    }

    /// Append one token's K/V to `cache` and attend over every cached position.
    ///
    /// `query`, `key`, and `value` are flattened as
    /// `[num_heads, head_dim]`, `[num_kv_heads, head_dim]`, and
    /// `[num_kv_heads, head_dim]`. The returned vector is
    /// `[num_heads, head_dim]`. K/V are appended before scoring, so the current
    /// token is always visible and all returned outputs are causal. If an error
    /// occurs after the append (for example a non-finite softmax input), the
    /// appended slot remains active until [`KvCache::truncate`] or
    /// [`KvCache::clear`].
    pub fn forward_step(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, ForwardError> {
        let operation = "Attention::forward_step";
        self.validate_cache(operation, cache)?;
        let query_len = self.num_heads * self.head_dim;
        if query.len() != query_len {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: query_len,
                actual: query.len(),
            });
        }
        let kv_len = self.num_kv_heads * self.head_dim;
        if key.len() != kv_len {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: kv_len,
                actual: key.len(),
            });
        }
        if value.len() != kv_len {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: kv_len,
                actual: value.len(),
            });
        }

        cache.append(key, value)?;
        let history_len = cache.len();
        let kv_width = self.num_kv_heads * self.head_dim;
        if let Some(out) = crate::metal_backend::metal_forward_gqa_attention(
            query,
            &cache.keys()[..history_len * kv_width],
            &cache.values()[..history_len * kv_width],
            1,
            history_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            true,
            self.scale,
        ) {
            return Ok(out);
        }
        let group_size = self.num_heads / self.num_kv_heads;
        let mut out = vec![0.0; query_len];
        let mut logits = Vec::with_capacity(history_len);
        for (head, q_head) in query.chunks_exact(self.head_dim).enumerate() {
            let kv_head = head / group_size;
            logits.clear();
            for position in 0..history_len {
                let k_head = cache.key(position, kv_head)?;
                let mut acc = 0.0f32;
                for (&q_value, &k_value) in q_head.iter().zip(k_head) {
                    acc += q_value * k_value;
                }
                logits.push(acc * self.scale);
            }
            let probabilities = softmax(&logits)?;
            let out_head = &mut out[head * self.head_dim..(head + 1) * self.head_dim];
            for (position, &probability) in probabilities.iter().enumerate() {
                let v_head = cache.value(position, kv_head)?;
                for (slot, &v_value) in out_head.iter_mut().zip(v_head) {
                    *slot += probability * v_value;
                }
            }
        }
        Ok(out)
    }

    /// Run `seq_len` tokens through [`Attention::forward_step`] in order.
    ///
    /// `query` has shape `[seq_len, num_heads * head_dim]`; `key` and `value`
    /// have shape `[seq_len, num_kv_heads * head_dim]`. Output has shape
    /// `[seq_len, num_heads * head_dim]`. Existing cache entries are attended to
    /// by every new token; each token then attends to itself and earlier tokens
    /// because it is appended before scoring. On a mid-sequence error (for
    /// example [`ForwardError::CacheFull`]), tokens processed before the failure
    /// stay appended.
    pub fn forward(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, ForwardError> {
        let operation = "Attention::forward";
        self.validate_cache(operation, cache)?;
        let query_width = self.num_heads * self.head_dim;
        let kv_width = self.num_kv_heads * self.head_dim;
        let query_len = seq_len
            .checked_mul(query_width)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let kv_total = seq_len
            .checked_mul(kv_width)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if query.len() != query_len {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: query_len,
                actual: query.len(),
            });
        }
        if key.len() != kv_total {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: kv_total,
                actual: key.len(),
            });
        }
        if value.len() != kv_total {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected: kv_total,
                actual: value.len(),
            });
        }
        let mut out = Vec::with_capacity(query_len);
        for token in 0..seq_len {
            let q_row = &query[token * query_width..(token + 1) * query_width];
            let k_row = &key[token * kv_width..(token + 1) * kv_width];
            let v_row = &value[token * kv_width..(token + 1) * kv_width];
            out.extend(self.forward_step(q_row, k_row, v_row, cache)?);
        }
        Ok(out)
    }
}

fn validate_attention_dims(
    operation: &'static str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(), ForwardError> {
    validate_positive(operation, "num_heads", num_heads)?;
    validate_positive(operation, "num_kv_heads", num_kv_heads)?;
    validate_positive(operation, "head_dim", head_dim)?;
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(invalid(
            operation,
            format!("num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"),
        ));
    }
    num_heads
        .checked_mul(head_dim)
        .ok_or(ForwardError::ShapeOverflow { operation })?;
    num_kv_heads
        .checked_mul(head_dim)
        .ok_or(ForwardError::ShapeOverflow { operation })?;
    Ok(())
}

/// Pointwise activation for feed-forward blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `max(0, x)`.
    Relu,
    /// Tanh-approximate GELU:
    /// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    Gelu,
    /// SiLU / swish: `x * sigmoid(x)`.
    Silu,
}

impl Activation {
    /// Apply the activation to one scalar.
    pub fn apply(self, value: f32) -> f32 {
        match self {
            Self::Relu => value.max(0.0),
            Self::Gelu => {
                let inner = 0.797_884_6f32 * (value + 0.044_715 * value * value * value);
                0.5 * value * (1.0 + inner.tanh())
            }
            Self::Silu => value / (1.0 + (-value).exp()),
        }
    }

    /// Apply this activation to every element of a slice in place.
    ///
    /// Large SiLU slices may run on the Metal element-wise SiLU kernel when
    /// acceleration is enabled and available; other activations and smaller
    /// slices use the scalar [`Activation::apply`] loop.
    pub fn apply_slice(self, values: &mut [f32]) {
        if matches!(self, Self::Silu) {
            if let Some(out) = crate::metal_backend::metal_forward_silu(values) {
                values.copy_from_slice(&out);
                return;
            }
        }
        for value in values {
            *value = self.apply(*value);
        }
    }
}

/// IQ4NL lookup table shared by canonical packed decode paths.
pub(crate) const IQ4NL_CODEBOOK: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Canonical pack kind-0 quantized planes plus row-decoding metadata.
///
/// The `codes`, `scales`, and `offsets` buffers use the pack engine form:
/// codes are packed LSB-first (2/4/8-bit), and scales/offsets are F32 planes
/// (fp16 source planes are widened when the pack tensor is read). Decoding a
/// row or row range uses global element indices so group scales match the
/// whole-tensor decode exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalPackedData {
    pub shape: Vec<usize>,
    pub code_bits: u8,
    pub code_bias: i64,
    pub group_elems: usize,
    pub codebook: u8,
    pub has_offset: bool,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub offsets: Vec<u8>,
}

impl CanonicalPackedData {
    /// Build canonical plane data from contiguous engine-form bytes.
    pub fn new(
        shape: Vec<usize>,
        code_bits: u8,
        code_bias: i64,
        group_elems: usize,
        codebook: u8,
        has_offset: bool,
        bytes: Vec<u8>,
    ) -> Result<Self, ForwardError> {
        let operation = "CanonicalPackedData::new";
        if shape.is_empty() {
            return Err(invalid(operation, "empty canonical shape".to_string()));
        }
        let elements = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or(ForwardError::ShapeOverflow { operation })
        })?;
        if elements == 0 {
            return Err(invalid(
                operation,
                "zero-element canonical shape".to_string(),
            ));
        }
        if !matches!(code_bits, 2 | 4 | 8) {
            return Err(invalid(
                operation,
                format!("unsupported canonical code_bits {code_bits}"),
            ));
        }
        if group_elems == 0 || !elements.is_multiple_of(group_elems) {
            return Err(invalid(
                operation,
                format!("group_elems {group_elems} does not divide {elements} elements"),
            ));
        }
        if codebook > 1 {
            return Err(invalid(
                operation,
                format!("unsupported canonical codebook id {codebook}"),
            ));
        }
        let code_bit_count = elements
            .checked_mul(usize::from(code_bits))
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if !code_bit_count.is_multiple_of(8) {
            return Err(invalid(
                operation,
                "canonical codes bit count is not whole bytes".to_string(),
            ));
        }
        let codes_len = code_bit_count / 8;
        let groups = elements / group_elems;
        let scales_len = groups
            .checked_mul(4)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let offsets_len = if has_offset { scales_len } else { 0 };
        let total_len = codes_len
            .checked_add(scales_len)
            .and_then(|value| value.checked_add(offsets_len))
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if bytes.len() != total_len {
            return Err(ForwardError::InvalidArgument {
                operation,
                message: format!(
                    "canonical bytes length {} does not match expected {total_len} ({codes_len}+{scales_len}+{offsets_len})",
                    bytes.len()
                ),
            });
        }
        let mut bytes = bytes;
        let mut tail = bytes.split_off(codes_len);
        let offsets = tail.split_off(scales_len);
        let scales = tail;
        Ok(Self {
            shape,
            code_bits,
            code_bias,
            group_elems,
            codebook,
            has_offset,
            codes: bytes,
            scales,
            offsets,
        })
    }

    /// Total logical element count across all dimensions.
    pub fn element_count(&self) -> Result<usize, ForwardError> {
        self.shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or(ForwardError::ShapeOverflow {
                operation: "CanonicalPackedData::element_count",
            })
        })
    }

    /// Representative storage dtype for structural diagnostics.
    pub fn representative_dtype(&self) -> DType {
        if self.codebook == 1 {
            DType::IQ4_NL
        } else {
            match self.code_bits {
                2 => DType::Q2_0,
                4 => DType::Q4_0,
                8 => DType::Q8_0,
                _ => DType::F32,
            }
        }
    }

    /// Decode a contiguous logical element range exactly like the existing
    /// whole-tensor canonical decoder.
    pub fn decode_range(
        &self,
        element_offset: usize,
        element_count: usize,
    ) -> Result<Vec<f32>, ForwardError> {
        let operation = "CanonicalPackedData::decode_range";
        let elements = self.element_count()?;
        let end = element_offset
            .checked_add(element_count)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if end > elements {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: end,
                len: elements,
            });
        }
        if !matches!(self.code_bits, 2 | 4 | 8) {
            return Err(invalid(
                operation,
                format!("unsupported canonical code_bits {}", self.code_bits),
            ));
        }
        if self.group_elems == 0 || !elements.is_multiple_of(self.group_elems) {
            return Err(invalid(
                operation,
                format!(
                    "group_elems {} does not divide {elements} elements",
                    self.group_elems
                ),
            ));
        }
        if self.codebook > 1 {
            return Err(invalid(
                operation,
                format!("unsupported codebook id {}", self.codebook),
            ));
        }
        let code_bits = usize::from(self.code_bits);
        let groups = elements / self.group_elems;
        if self.scales.len() != groups * 4
            || self.offsets.len() != if self.has_offset { groups * 4 } else { 0 }
        {
            return Err(invalid(
                operation,
                "canonical scales/offsets plane length mismatch".to_string(),
            ));
        }
        let mut values = Vec::with_capacity(element_count);
        for index in element_offset..end {
            let bit_offset = index
                .checked_mul(code_bits)
                .ok_or(ForwardError::ShapeOverflow { operation })?;
            let byte = *self.codes.get(bit_offset / 8).ok_or_else(|| {
                invalid(operation, "canonical codes index out of range".to_string())
            })?;
            let code = if code_bits == 8 {
                byte as usize
            } else {
                let mask = (1usize << code_bits) - 1;
                ((byte as usize) >> (bit_offset % 8)) & mask
            };
            let number = if self.codebook == 1 {
                *IQ4NL_CODEBOOK
                    .get(code)
                    .ok_or_else(|| invalid(operation, "codebook index out of range".to_string()))?
            } else {
                (code as i64 + self.code_bias) as f32
            };
            let group_index = index / self.group_elems;
            let scale_start = group_index * 4;
            let scale = f32::from_le_bytes(
                self.scales[scale_start..scale_start + 4]
                    .try_into()
                    .map_err(|_| invalid(operation, "canonical scale read failed".to_string()))?,
            );
            let offset = if self.has_offset {
                let offset_start = group_index * 4;
                f32::from_le_bytes(
                    self.offsets[offset_start..offset_start + 4]
                        .try_into()
                        .map_err(|_| {
                            invalid(operation, "canonical offset read failed".to_string())
                        })?,
                )
            } else {
                0.0
            };
            if !scale.is_finite() || !offset.is_finite() {
                return Err(invalid(
                    operation,
                    "packed canonical scale/offset is not finite".to_string(),
                ));
            }
            let value = number * scale + offset;
            if !value.is_finite() {
                return Err(invalid(
                    operation,
                    "decoded packed value is not finite".to_string(),
                ));
            }
            values.push(value);
        }
        Ok(values)
    }
}

/// File-backed canonical pack kind-0 planes plus row-decoding metadata.
///
/// Offsets are absolute byte offsets in `path`; plane lengths are source byte
/// lengths. `scales_fp16`/`offsets_fp16` mark source planes of 2-byte halves
/// that are widened to F32 while reading. No plane payload is read at
/// construction; `decode_range` performs positional reads for only the
/// requested elements and their groups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalPackedFileData {
    pub shape: Vec<usize>,
    pub code_bits: u8,
    pub code_bias: i64,
    pub group_elems: usize,
    pub codebook: u8,
    pub has_offset: bool,
    pub scales_fp16: bool,
    pub offsets_fp16: bool,
    pub path: PathBuf,
    pub codes_offset: u64,
    pub codes_bytes: usize,
    pub scales_offset: u64,
    pub scales_bytes: usize,
    pub offsets_offset: u64,
    pub offsets_bytes: usize,
}

/// Open canonical pack files are reused across row lookups. The file pointer
/// is protected by a mutex because seek+read must be atomic; callers that hold
/// the guard only for one plane window never race on the cursor. A cached
/// handle is discarded when length or mtime changes, so replacing a pack at
/// runtime follows the reference's non-caching semantics.
struct CachedCanonicalFile {
    file: Arc<Mutex<File>>,
    len: u64,
    modified: Option<std::time::SystemTime>,
}

static CANONICAL_FILE_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedCanonicalFile>>> =
    OnceLock::new();

fn cached_canonical_file(path: &std::path::Path) -> std::io::Result<Arc<Mutex<File>>> {
    let metadata = std::fs::metadata(path)?;
    let len = metadata.len();
    let modified = metadata.modified().ok();
    let cache = CANONICAL_FILE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .map_err(|_| std::io::Error::other("canonical file cache lock poisoned"))?;
    if let Some(entry) = cache.get(path) {
        if entry.len == len && entry.modified == modified {
            return Ok(Arc::clone(&entry.file));
        }
    }
    let file = Arc::new(Mutex::new(
        std::fs::OpenOptions::new().read(true).open(path)?,
    ));
    cache.insert(
        path.to_path_buf(),
        CachedCanonicalFile {
            file: Arc::clone(&file),
            len,
            modified,
        },
    );
    Ok(file)
}

impl CanonicalPackedFileData {
    /// Validate canonical metadata and file-plane ranges without reading payload.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shape: Vec<usize>,
        code_bits: u8,
        code_bias: i64,
        group_elems: usize,
        codebook: u8,
        has_offset: bool,
        scales_fp16: bool,
        offsets_fp16: bool,
        path: PathBuf,
        codes_offset: u64,
        codes_bytes: usize,
        scales_offset: u64,
        scales_bytes: usize,
        offsets_offset: u64,
        offsets_bytes: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "CanonicalPackedFileData::new";
        if shape.is_empty() {
            return Err(invalid(operation, "empty canonical shape".to_string()));
        }
        let elements = shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or(ForwardError::ShapeOverflow { operation })
        })?;
        if elements == 0 {
            return Err(invalid(
                operation,
                "zero-element canonical shape".to_string(),
            ));
        }
        if !matches!(code_bits, 2 | 4 | 8) {
            return Err(invalid(
                operation,
                format!("unsupported canonical code_bits {code_bits}"),
            ));
        }
        if group_elems == 0 || !elements.is_multiple_of(group_elems) {
            return Err(invalid(
                operation,
                format!("group_elems {group_elems} does not divide {elements} elements"),
            ));
        }
        if codebook > 1 {
            return Err(invalid(
                operation,
                format!("unsupported canonical codebook id {codebook}"),
            ));
        }
        let code_bit_count = elements
            .checked_mul(usize::from(code_bits))
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if !code_bit_count.is_multiple_of(8) {
            return Err(invalid(
                operation,
                "canonical codes bit count is not whole bytes".to_string(),
            ));
        }
        let expected_codes = code_bit_count / 8;
        let groups = elements / group_elems;
        let expected_scales = groups
            .checked_mul(if scales_fp16 { 2 } else { 4 })
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let expected_offsets = if has_offset {
            groups
                .checked_mul(if offsets_fp16 { 2 } else { 4 })
                .ok_or(ForwardError::ShapeOverflow { operation })?
        } else {
            0
        };
        if offsets_fp16 && !has_offset {
            return Err(invalid(
                operation,
                "offsets_fp16 is set without an offsets plane".to_string(),
            ));
        }
        if codes_bytes != expected_codes {
            return Err(invalid(
                operation,
                format!("codes plane length {codes_bytes} does not match {expected_codes}"),
            ));
        }
        if scales_bytes != expected_scales {
            return Err(invalid(
                operation,
                format!("scales plane length {scales_bytes} does not match {expected_scales}"),
            ));
        }
        if offsets_bytes != expected_offsets {
            return Err(invalid(
                operation,
                format!("offsets plane length {offsets_bytes} does not match {expected_offsets}"),
            ));
        }
        for (offset, length) in [(codes_offset, codes_bytes), (scales_offset, scales_bytes)] {
            offset
                .checked_add(
                    u64::try_from(length).map_err(|_| ForwardError::ShapeOverflow { operation })?,
                )
                .ok_or(ForwardError::ShapeOverflow { operation })?;
        }
        if has_offset {
            offsets_offset
                .checked_add(
                    u64::try_from(offsets_bytes)
                        .map_err(|_| ForwardError::ShapeOverflow { operation })?,
                )
                .ok_or(ForwardError::ShapeOverflow { operation })?;
        }
        Ok(Self {
            shape,
            code_bits,
            code_bias,
            group_elems,
            codebook,
            has_offset,
            scales_fp16,
            offsets_fp16,
            path,
            codes_offset,
            codes_bytes,
            scales_offset,
            scales_bytes,
            offsets_offset,
            offsets_bytes,
        })
    }

    pub fn element_count(&self) -> Result<usize, ForwardError> {
        self.shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or(ForwardError::ShapeOverflow {
                operation: "CanonicalPackedFileData::element_count",
            })
        })
    }

    pub fn representative_dtype(&self) -> DType {
        if self.codebook == 1 {
            DType::IQ4_NL
        } else {
            match self.code_bits {
                2 => DType::Q2_0,
                4 => DType::Q4_0,
                8 => DType::Q8_0,
                _ => DType::F32,
            }
        }
    }

    fn read_window(
        &self,
        file: &mut File,
        plane_offset: u64,
        plane_len: usize,
        relative: usize,
        length: usize,
        what: &str,
    ) -> Result<Vec<u8>, ForwardError> {
        let operation = "CanonicalPackedFileData::decode_range";
        let plane_len_u64 =
            u64::try_from(plane_len).map_err(|_| ForwardError::ShapeOverflow { operation })?;
        let relative_u64 =
            u64::try_from(relative).map_err(|_| ForwardError::ShapeOverflow { operation })?;
        let length_u64 =
            u64::try_from(length).map_err(|_| ForwardError::ShapeOverflow { operation })?;
        relative_u64
            .checked_add(length_u64)
            .filter(|end| *end <= plane_len_u64)
            .ok_or_else(|| {
                invalid(
                    operation,
                    format!("{what} plane read exceeds plane length {plane_len}"),
                )
            })?;
        let absolute = plane_offset
            .checked_add(relative_u64)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        file.seek(SeekFrom::Start(absolute)).map_err(|error| {
            invalid(
                operation,
                format!("seek canonical {what} in {}: {error}", self.path.display()),
            )
        })?;
        let mut bytes = vec![0u8; length];
        file.read_exact(&mut bytes).map_err(|error| {
            invalid(
                operation,
                format!("read canonical {what} in {}: {error}", self.path.display()),
            )
        })?;
        Ok(bytes)
    }

    /// Decode a contiguous logical element range using positional plane reads.
    pub fn decode_range(
        &self,
        element_offset: usize,
        element_count: usize,
    ) -> Result<Vec<f32>, ForwardError> {
        let operation = "CanonicalPackedFileData::decode_range";
        let elements = self.element_count()?;
        let end = element_offset
            .checked_add(element_count)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        if end > elements {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: end,
                len: elements,
            });
        }
        if !matches!(self.code_bits, 2 | 4 | 8) {
            return Err(invalid(
                operation,
                format!("unsupported canonical code_bits {}", self.code_bits),
            ));
        }
        if self.group_elems == 0 || !elements.is_multiple_of(self.group_elems) {
            return Err(invalid(
                operation,
                format!(
                    "group_elems {} does not divide {elements} elements",
                    self.group_elems
                ),
            ));
        }
        if self.codebook > 1 {
            return Err(invalid(
                operation,
                format!("unsupported codebook id {}", self.codebook),
            ));
        }
        if element_count == 0 {
            return Ok(Vec::new());
        }
        let groups = elements / self.group_elems;
        let expected_codes = elements * usize::from(self.code_bits) / 8;
        let expected_scales = groups * if self.scales_fp16 { 2 } else { 4 };
        let expected_offsets = if self.has_offset {
            groups * if self.offsets_fp16 { 2 } else { 4 }
        } else {
            0
        };
        if self.codes_bytes != expected_codes
            || self.scales_bytes != expected_scales
            || self.offsets_bytes != expected_offsets
        {
            return Err(invalid(
                operation,
                "canonical file plane length mismatch".to_string(),
            ));
        }
        let code_bits = usize::from(self.code_bits);
        let first_group = element_offset / self.group_elems;
        let last_group = (end - 1) / self.group_elems;
        let group_count = last_group - first_group + 1;
        let scale_entry = if self.scales_fp16 { 2 } else { 4 };
        let offset_entry = if self.offsets_fp16 { 2 } else { 4 };
        let bit_start = element_offset
            .checked_mul(code_bits)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let bit_end = end
            .checked_mul(code_bits)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let byte_start = bit_start / 8;
        let byte_end = bit_end.div_ceil(8);
        let code_window_len = byte_end
            .checked_sub(byte_start)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let scale_relative = first_group
            .checked_mul(scale_entry)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let scale_window_len = group_count
            .checked_mul(scale_entry)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let offset_relative = first_group
            .checked_mul(offset_entry)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let offset_window_len = group_count
            .checked_mul(offset_entry)
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let file = cached_canonical_file(&self.path).map_err(|error| {
            invalid(
                operation,
                format!("open canonical planes {}: {error}", self.path.display()),
            )
        })?;
        let mut file = file
            .lock()
            .map_err(|_| invalid(operation, "canonical planes file lock poisoned".to_string()))?;
        let codes = self.read_window(
            &mut file,
            self.codes_offset,
            self.codes_bytes,
            byte_start,
            code_window_len,
            "codes",
        )?;
        let scales_raw = self.read_window(
            &mut file,
            self.scales_offset,
            self.scales_bytes,
            scale_relative,
            scale_window_len,
            "scales",
        )?;
        let scales: Vec<f32> = scales_raw
            .chunks_exact(scale_entry)
            .map(|chunk| {
                if self.scales_fp16 {
                    crate::tensors::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                } else {
                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                }
            })
            .collect();
        let offsets: Vec<f32> = if self.has_offset {
            let raw = self.read_window(
                &mut file,
                self.offsets_offset,
                self.offsets_bytes,
                offset_relative,
                offset_window_len,
                "offsets",
            )?;
            raw.chunks_exact(offset_entry)
                .map(|chunk| {
                    if self.offsets_fp16 {
                        crate::tensors::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                    } else {
                        f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut values = Vec::with_capacity(element_count);
        for index in element_offset..end {
            let bit_offset = index
                .checked_mul(code_bits)
                .ok_or(ForwardError::ShapeOverflow { operation })?;
            let byte_index = bit_offset / 8 - byte_start;
            let byte = *codes.get(byte_index).ok_or_else(|| {
                invalid(operation, "canonical codes window out of range".to_string())
            })?;
            let code = if code_bits == 8 {
                byte as usize
            } else {
                let mask = (1usize << code_bits) - 1;
                ((byte as usize) >> (bit_offset % 8)) & mask
            };
            let number = if self.codebook == 1 {
                *IQ4NL_CODEBOOK
                    .get(code)
                    .ok_or_else(|| invalid(operation, "codebook index out of range".to_string()))?
            } else {
                (code as i64 + self.code_bias) as f32
            };
            let group_index = index / self.group_elems - first_group;
            let scale = *scales.get(group_index).ok_or_else(|| {
                invalid(operation, "canonical scale index out of range".to_string())
            })?;
            let offset = if self.has_offset {
                *offsets.get(group_index).ok_or_else(|| {
                    invalid(operation, "canonical offset index out of range".to_string())
                })?
            } else {
                0.0
            };
            if !scale.is_finite() || !offset.is_finite() {
                return Err(invalid(
                    operation,
                    "packed canonical scale/offset is not finite".to_string(),
                ));
            }
            let value = number * scale + offset;
            if !value.is_finite() {
                return Err(invalid(
                    operation,
                    "decoded packed value is not finite".to_string(),
                ));
            }
            values.push(value);
        }
        Ok(values)
    }
}

/// Storage for a linear layer's `[out, in]` weight matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearRawData {
    /// Complete packed byte matrix owned in memory.
    Owned(Vec<u8>),
    /// Positional file-backed raw matrix; rows are read on demand.
    FileBacked { path: PathBuf, offset: u64 },
    /// Canonical pack kind-0 planes with an element offset for row/stack views.
    CanonicalPacked {
        data: Arc<CanonicalPackedData>,
        element_offset: usize,
    },
    /// File-backed canonical pack kind-0 planes.
    CanonicalPackedFile {
        data: Arc<CanonicalPackedFileData>,
        element_offset: usize,
    },
}

/// Linear weight storage: dense F32 matrix or still-packed raw matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearWeight {
    /// Dense F32 row-major matrix.
    Dense(Matrix),
    /// Packed raw matrix in `dtype` (quantized, BF16, F16 or F32) with
    /// `rows * cols` logical elements and GGUF/GGML row geometry.
    Raw {
        dtype: DType,
        rows: usize,
        cols: usize,
        data: LinearRawData,
    },
}

/// Linear layer with GGUF orientation: `weight` is `[out, in]` and
/// `forward(x) = weight * x (+ bias)`, with `bias` of length `out`.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: LinearWeight,
    bias: Option<Vec<f32>>,
    dense_cache: Arc<Mutex<Option<Arc<Matrix>>>>,
    gpu_handle: Arc<Mutex<Option<u64>>>,
    gpu_failed: Arc<AtomicBool>,
}

impl PartialEq for Linear {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight && self.bias == other.bias
    }
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|value| !matches!(value.trim(), "0" | "false" | "False" | "off" | "OFF"))
        .unwrap_or(true)
}

fn gpu_dense_min_elements() -> usize {
    static MIN_ELEMENTS: OnceLock<usize> = OnceLock::new();
    *MIN_ELEMENTS.get_or_init(|| {
        std::env::var("BITINF_GPU_DENSE_MIN_ELEMENTS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(262_144)
    })
}

fn dense_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_enabled("BITINF_DENSE_CACHE"))
}

thread_local! {
    static LINEAR_THREAD_LIMIT: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn with_linear_thread_limit<R>(limit: usize, f: impl FnOnce() -> R) -> R {
    LINEAR_THREAD_LIMIT.with(|cell| {
        let previous = cell.replace(limit);
        let result = f();
        cell.set(previous);
        result
    })
}

pub(crate) fn with_linear_sequential<R>(f: impl FnOnce() -> R) -> R {
    with_linear_thread_limit(1, f)
}

fn linear_thread_limit() -> usize {
    LINEAR_THREAD_LIMIT.with(Cell::get)
}

pub(crate) fn linear_cpu_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(value) = std::env::var("BITINF_CPU_THREADS") {
            if let Ok(threads) = value.trim().parse::<usize>() {
                if threads > 0 {
                    return threads;
                }
            }
        }
        std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(1)
            .min(16)
    })
}

fn simd_dot_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_enabled("BITINF_SIMD"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_fma(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut index = 0usize;
    let len = left.len().min(right.len());
    while index + 16 <= len {
        let a0 = _mm256_loadu_ps(left.as_ptr().add(index));
        let b0 = _mm256_loadu_ps(right.as_ptr().add(index));
        let a1 = _mm256_loadu_ps(left.as_ptr().add(index + 8));
        let b1 = _mm256_loadu_ps(right.as_ptr().add(index + 8));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        index += 16;
    }
    if index + 8 <= len {
        let a0 = _mm256_loadu_ps(left.as_ptr().add(index));
        let b0 = _mm256_loadu_ps(right.as_ptr().add(index));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        index += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(acc0, acc1));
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

fn dot_row_f32(left: &[f32], right: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if left.len() >= 512
            && simd_dot_enabled()
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime feature checks above prove AVX2+FMA support.
            return unsafe { dot_avx2_fma(left, right) };
        }
    }
    let mut acc = 0.0f32;
    for (&weight, &value) in left.iter().zip(right) {
        acc += weight * value;
    }
    acc
}

fn linear_forward_dense(matrix: &Matrix, input: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    let elements = rows.saturating_mul(cols);
    let thread_limit = LINEAR_THREAD_LIMIT.with(Cell::get);
    let available_threads = linear_cpu_threads();
    let requested_threads = if thread_limit > 0 {
        available_threads.min(thread_limit)
    } else {
        available_threads
    };
    let threads = if elements >= 262_144 {
        requested_threads.min(rows).max(1)
    } else {
        1
    };
    if threads <= 1 {
        let mut out = Vec::with_capacity(rows);
        for (row_index, row) in matrix.data.chunks_exact(cols).enumerate() {
            let mut acc = dot_row_f32(row, input);
            if let Some(bias) = bias {
                acc += bias[row_index];
            }
            out.push(acc);
        }
        return out;
    }
    let chunk_rows = rows.div_ceil(threads);
    let mut out = vec![0.0f32; rows];
    std::thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let row_start = chunk_index * chunk_rows;
            let row_count = out_chunk.len();
            let data_start = row_start * cols;
            let data_end = data_start + row_count * cols;
            let rows_data = &matrix.data[data_start..data_end];
            let bias_chunk = bias.map(|bias| &bias[row_start..row_start + row_count]);
            scope.spawn(move || {
                for (local_row, out_row) in out_chunk.iter_mut().enumerate() {
                    let row = &rows_data[local_row * cols..(local_row + 1) * cols];
                    let mut acc = dot_row_f32(row, input);
                    if let Some(bias) = bias_chunk {
                        acc += bias[local_row];
                    }
                    *out_row = acc;
                }
            });
        }
    });
    out
}

impl Linear {
    fn cached_raw_dense(&self) -> Result<Option<Arc<Matrix>>, ForwardError> {
        let LinearWeight::Raw { .. } = &self.weight else {
            return Ok(None);
        };
        if !dense_cache_enabled() {
            return Ok(None);
        }
        {
            let cache = self
                .dense_cache
                .lock()
                .map_err(|_| invalid("Linear::forward", "dense cache lock poisoned".to_string()))?;
            if let Some(matrix) = cache.as_ref() {
                return Ok(Some(Arc::clone(matrix)));
            }
        }
        let matrix = Arc::new(self.to_dense_matrix()?);
        let mut cache = self
            .dense_cache
            .lock()
            .map_err(|_| invalid("Linear::forward", "dense cache lock poisoned".to_string()))?;
        *cache = Some(Arc::clone(&matrix));
        Ok(Some(matrix))
    }

    pub fn new(weight: Matrix, bias: Option<Vec<f32>>) -> Result<Self, ForwardError> {
        let operation = "Linear::new";
        validate_bias(operation, weight.rows(), bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Dense(weight),
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a raw (still packed) linear weight from owned bytes.
    ///
    /// `data` must contain exactly `expected_bytes(dtype, [rows, cols])` bytes;
    /// quantized dtypes require `cols` to contain whole storage blocks.
    pub fn new_raw(
        dtype: DType,
        rows: usize,
        cols: usize,
        data: Vec<u8>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_raw";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let expected = expected_bytes(dtype, &[rows, cols])?;
        if data.len() != expected {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected,
                actual: data.len(),
            });
        }
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::Owned(data),
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a raw linear weight backed by a file range.
    ///
    /// The file must contain the complete packed matrix at `offset`; individual
    /// rows are read positionally during forward and dequantized one row at a
    /// time. Construction validates dtype row geometry but does not read payload.
    pub fn new_raw_file(
        path: impl Into<PathBuf>,
        offset: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_raw_file";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        dtype.row_size(cols)?;
        let expected = expected_bytes(dtype, &[rows, cols])?;
        offset
            .checked_add(
                u64::try_from(expected).map_err(|_| ForwardError::ShapeOverflow { operation })?,
            )
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::FileBacked {
                    path: path.into(),
                    offset,
                },
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a raw linear weight from canonical pack kind-0 plane data.
    pub fn new_canonical_packed(
        data: CanonicalPackedData,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_canonical_packed";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        if data.shape.as_slice() != [rows, cols] {
            return Err(invalid(
                operation,
                format!(
                    "canonical shape {:?} does not match [{rows}, {cols}]",
                    data.shape
                ),
            ));
        }
        let dtype = data.representative_dtype();
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::CanonicalPacked {
                    data: Arc::new(data),
                    element_offset: 0,
                },
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a linear view over a canonical plane range (shared planes).
    pub(crate) fn new_canonical_packed_view(
        data: Arc<CanonicalPackedData>,
        element_offset: usize,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_canonical_packed_view";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let end = element_offset
            .checked_add(
                rows.checked_mul(cols)
                    .ok_or(ForwardError::ShapeOverflow { operation })?,
            )
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let elements = data.element_count()?;
        if end > elements {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: end,
                len: elements,
            });
        }
        let dtype = data.representative_dtype();
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::CanonicalPacked {
                    data,
                    element_offset,
                },
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a raw linear weight from file-backed canonical plane data.
    pub fn new_canonical_packed_file(
        data: CanonicalPackedFileData,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_canonical_packed_file";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        if data.shape.as_slice() != [rows, cols] {
            return Err(invalid(
                operation,
                format!(
                    "canonical shape {:?} does not match [{rows}, {cols}]",
                    data.shape
                ),
            ));
        }
        let dtype = data.representative_dtype();
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::CanonicalPackedFile {
                    data: Arc::new(data),
                    element_offset: 0,
                },
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Build a linear view over a file-backed canonical plane range.
    pub(crate) fn new_canonical_packed_file_view(
        data: Arc<CanonicalPackedFileData>,
        element_offset: usize,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ForwardError> {
        let operation = "Linear::new_canonical_packed_file_view";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let end = element_offset
            .checked_add(
                rows.checked_mul(cols)
                    .ok_or(ForwardError::ShapeOverflow { operation })?,
            )
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let elements = data.element_count()?;
        if end > elements {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: end,
                len: elements,
            });
        }
        let dtype = data.representative_dtype();
        validate_bias(operation, rows, bias.as_deref())?;
        Ok(Self {
            weight: LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data: LinearRawData::CanonicalPackedFile {
                    data,
                    element_offset,
                },
            },
            bias,
            dense_cache: Arc::new(Mutex::new(None)),
            gpu_handle: Arc::new(Mutex::new(None)),
            gpu_failed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Storage form of this linear weight.
    pub fn weight_storage(&self) -> &LinearWeight {
        &self.weight
    }

    /// Whether this linear weight is still in raw packed form.
    pub fn is_raw(&self) -> bool {
        matches!(self.weight, LinearWeight::Raw { .. })
    }

    /// Dtype of the stored weight (`F32` for a dense matrix).
    pub fn weight_dtype(&self) -> DType {
        match &self.weight {
            LinearWeight::Dense(_) => DType::F32,
            LinearWeight::Raw { dtype, .. } => *dtype,
        }
    }

    /// Raw weight description when stored raw.
    pub fn raw_weight(&self) -> Option<(DType, usize, usize, &LinearRawData)> {
        match &self.weight {
            LinearWeight::Dense(_) => None,
            LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data,
            } => Some((*dtype, *rows, *cols, data)),
        }
    }

    /// `[out, in]` weight matrix for dense layers.
    ///
    /// Panics when the layer is raw; use [`Self::dense_weight`] for an optional
    /// borrow or [`Self::to_dense_matrix`] to materialize raw weights on demand.
    pub fn weight(&self) -> &Matrix {
        self.dense_weight()
            .expect("Linear weight is raw; use dense_weight() or to_dense_matrix()")
    }

    /// Borrow the dense weight matrix when this layer is stored dense.
    pub fn dense_weight(&self) -> Option<&Matrix> {
        match &self.weight {
            LinearWeight::Dense(matrix) => Some(matrix),
            LinearWeight::Raw { .. } => None,
        }
    }

    /// Materialize a dense F32 matrix from raw storage.
    ///
    /// This intentionally dequantizes the complete matrix and should be reserved
    /// for callers that require dense slices (for example the QSA kernel path).
    pub fn to_dense_matrix(&self) -> Result<Matrix, ForwardError> {
        match &self.weight {
            LinearWeight::Dense(matrix) => Ok(matrix.clone()),
            LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data,
            } => {
                let mut values = Vec::with_capacity(rows.saturating_mul(*cols));
                match data {
                    LinearRawData::Owned(bytes) => {
                        let row_bytes = dtype.row_size(*cols)?;
                        for row in 0..*rows {
                            let start = row * row_bytes;
                            let end = start + row_bytes;
                            values.extend(dequantize_row_bytes(*dtype, *cols, &bytes[start..end])?);
                        }
                    }
                    LinearRawData::FileBacked { path, offset } => {
                        let row_bytes = dtype.row_size(*cols)?;
                        let mut file = File::open(path).map_err(|error| {
                            invalid(
                                "Linear::to_dense_matrix",
                                format!("open raw weight {}: {error}", path.display()),
                            )
                        })?;
                        let mut row_buffer = vec![0u8; row_bytes];
                        for row in 0..*rows {
                            let position = offset
                                .checked_add(u64::try_from(row * row_bytes).map_err(|_| {
                                    ForwardError::ShapeOverflow {
                                        operation: "Linear::to_dense_matrix",
                                    }
                                })?)
                                .ok_or(ForwardError::ShapeOverflow {
                                    operation: "Linear::to_dense_matrix",
                                })?;
                            file.seek(SeekFrom::Start(position)).map_err(|error| {
                                invalid(
                                    "Linear::to_dense_matrix",
                                    format!("seek raw weight {}: {error}", path.display()),
                                )
                            })?;
                            file.read_exact(&mut row_buffer).map_err(|error| {
                                invalid(
                                    "Linear::to_dense_matrix",
                                    format!("read raw weight {}: {error}", path.display()),
                                )
                            })?;
                            values.extend(dequantize_row_bytes(*dtype, *cols, &row_buffer)?);
                        }
                    }
                    LinearRawData::CanonicalPacked {
                        data,
                        element_offset,
                    } => {
                        for row in 0..*rows {
                            let start = element_offset
                                .checked_add(row.checked_mul(*cols).ok_or(
                                    ForwardError::ShapeOverflow {
                                        operation: "Linear::to_dense_matrix",
                                    },
                                )?)
                                .ok_or(ForwardError::ShapeOverflow {
                                    operation: "Linear::to_dense_matrix",
                                })?;
                            values.extend(data.decode_range(start, *cols)?);
                        }
                    }
                    LinearRawData::CanonicalPackedFile {
                        data,
                        element_offset,
                    } => {
                        for row in 0..*rows {
                            let start = element_offset
                                .checked_add(row.checked_mul(*cols).ok_or(
                                    ForwardError::ShapeOverflow {
                                        operation: "Linear::to_dense_matrix",
                                    },
                                )?)
                                .ok_or(ForwardError::ShapeOverflow {
                                    operation: "Linear::to_dense_matrix",
                                })?;
                            values.extend(data.decode_range(start, *cols)?);
                        }
                    }
                }
                Matrix::new(*rows, *cols, values)
            }
        }
    }

    /// Optional output bias.
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Number of output features.
    pub fn out_features(&self) -> usize {
        match &self.weight {
            LinearWeight::Dense(matrix) => matrix.rows(),
            LinearWeight::Raw { rows, .. } => *rows,
        }
    }

    /// Number of input features.
    pub fn in_features(&self) -> usize {
        match &self.weight {
            LinearWeight::Dense(matrix) => matrix.cols(),
            LinearWeight::Raw { cols, .. } => *cols,
        }
    }

    /// Apply to one input vector of length `in_features`.
    ///
    /// Dense layers use the existing scalar accumulation. Raw layers read and
    /// dequantize one row at a time (or seek/read one row from a file-backed
    /// weight), then accumulate in the same ascending column order.
    fn gpu_dense_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("BITINF_GPU_DENSE")
                .map(|value| !matches!(value.trim(), "0" | "false" | "False" | "off" | "OFF"))
                .unwrap_or(true)
        })
    }

    fn log_gpu_dense_active(rows: usize, cols: usize) {
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() {
            eprintln!("bitinf: GPU dense path active ({rows}x{cols} matrix)");
        }
    }

    fn log_gpu_dense_fallback(reason: &str) {
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() {
            eprintln!("bitinf: GPU dense fallback, using CPU: {reason}");
        }
    }

    /// Optional per-output bias of a dense linear layer, as applied on the
    /// host by [`Self::forward`].
    pub(crate) fn bias_values(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Ensure the dense weight matrix lives on the device and return its
    /// handle plus `[rows, cols]`. `None` when GPU dense execution is disabled
    /// or the matrix is below the dense threshold.
    pub(crate) fn gpu_handle_ready(
        &self,
        gpu: &mut crate::cuda_backend::CudaBackend,
    ) -> Option<(u64, usize, usize)> {
        if !Self::gpu_dense_enabled() || self.gpu_failed.load(Ordering::Relaxed) {
            return None;
        }
        let cached: Option<Arc<Matrix>>;
        let matrix: &Matrix = match &self.weight {
            LinearWeight::Dense(matrix) => {
                cached = None;
                matrix
            }
            LinearWeight::Raw { .. } => {
                cached = self.cached_raw_dense().ok()?;
                cached.as_ref()?
            }
        };
        let rows = matrix.rows();
        let cols = matrix.cols();
        if rows.saturating_mul(cols) < gpu_dense_min_elements() {
            return None;
        }
        let mut handle_guard = self.gpu_handle.lock().ok()?;
        if let Some(handle) = *handle_guard {
            return Some((handle, rows, cols));
        }
        let data = matrix.as_slice();
        let byte_len = data.len().checked_mul(std::mem::size_of::<f32>())?;
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        let handle = match gpu.upload_raw(bytes) {
            Ok(handle) => handle,
            Err(error) => {
                self.gpu_failed.store(true, Ordering::Relaxed);
                Self::log_gpu_dense_fallback(&error.to_string());
                return None;
            }
        };
        *handle_guard = Some(handle);
        Some((handle, rows, cols))
    }

    /// Run this layer and up to three more layers that share `input` as one
    /// multi-matrix device GEMV (`bi_gemv_f32_quad`). Outputs are returned in
    /// `[self, others...]` order with biases added on the host exactly as in
    /// [`Self::gpu_forward_dense`]. Every matrix must use the GPU dense path;
    /// any unavailable handle or shape mismatch returns `None` so the caller
    /// keeps its original per-layer fallback and numerics.
    pub(crate) fn gpu_forward_dense_group(
        &self,
        others: &[&Linear],
        input: &[f32],
    ) -> Option<Vec<Vec<f32>>> {
        let count = others.len() + 1;
        if !Self::gpu_dense_enabled() || !(2..=4).contains(&count) {
            return None;
        }
        let backend = crate::cuda_backend::global_gpu_backend()?;
        let mut gpu = backend.lock().ok()?;
        let (handle, rows, cols) = self.gpu_handle_ready(&mut gpu)?;
        if cols != input.len() {
            return None;
        }
        let mut handles = [0u64; 4];
        let mut all_rows = [0usize; 4];
        handles[0] = handle;
        all_rows[0] = rows;
        for (slot, other) in others.iter().enumerate() {
            let (handle, rows, other_cols) = other.gpu_handle_ready(&mut gpu)?;
            if other_cols != cols {
                return None;
            }
            handles[slot + 1] = handle;
            all_rows[slot + 1] = rows;
        }
        let flat = gpu
            .gemv_f32_quad_device(handles, all_rows, input, cols)
            .ok()?;
        let mut result = Vec::with_capacity(count);
        let mut offset = 0usize;
        for (index, &len) in all_rows.iter().take(count).enumerate() {
            let end = offset.checked_add(len)?;
            let mut out = flat.get(offset..end)?.to_vec();
            offset = end;
            let bias = if index == 0 {
                self.bias.as_deref()
            } else {
                others[index - 1].bias.as_deref()
            };
            if let Some(bias) = bias {
                for (slot, &bias) in out.iter_mut().zip(bias) {
                    *slot += bias;
                }
            }
            result.push(out);
        }
        if offset != flat.len() {
            return None;
        }
        Self::log_gpu_dense_active(all_rows[0], cols);
        Some(result)
    }

    pub(crate) fn gpu_forward_dense_pair(
        &self,
        other: &Linear,
        input: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let mut outputs = self.gpu_forward_dense_group(&[other], input)?;
        let out_b = outputs.pop()?;
        let out_a = outputs.pop()?;
        Some((out_a, out_b))
    }

    /// Run one dense linear layer against `inputs.len()` input vectors in a
    /// single multi-token device GEMV (prefill batching). Returns `None` when
    /// the GPU path is unavailable so callers fall back to per-token forward.
    pub(crate) fn gpu_forward_dense_multi(&self, inputs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        let tokens = inputs.len();
        if tokens == 0 || !Self::gpu_dense_enabled() {
            return None;
        }
        let expected_cols = self.in_features();
        if inputs.iter().any(|input| input.len() != expected_cols) {
            return None;
        }
        let backend = crate::cuda_backend::global_gpu_backend()?;
        let mut gpu = backend.lock().ok()?;
        let (handle, rows, cols) = self.gpu_handle_ready(&mut gpu)?;
        if cols != expected_cols {
            return None;
        }
        let mut flat = Vec::with_capacity(tokens * cols);
        for input in inputs {
            flat.extend_from_slice(input);
        }
        let out = gpu
            .gemv_f32_multi_device(handle, &flat, tokens, rows, cols)
            .ok()?;
        let bias = self.bias.as_deref();
        let mut result = Vec::with_capacity(tokens);
        for chunk in out.chunks_exact(rows) {
            let mut row = chunk.to_vec();
            if let Some(bias) = bias {
                for (slot, &bias) in row.iter_mut().zip(bias) {
                    *slot += bias;
                }
            }
            result.push(row);
        }
        Self::log_gpu_dense_active(rows, cols);
        Some(result)
    }

    fn gpu_forward_dense(
        &self,
        matrix: &Matrix,
        input: &[f32],
        bias: Option<&[f32]>,
    ) -> Option<Vec<f32>> {
        if !Self::gpu_dense_enabled()
            || self.gpu_failed.load(Ordering::Relaxed)
            || matrix.rows().saturating_mul(matrix.cols()) < gpu_dense_min_elements()
        {
            return None;
        }
        let backend = crate::cuda_backend::global_gpu_backend()?;
        let mut handle_guard = self.gpu_handle.lock().ok()?;
        let handle = if let Some(handle) = *handle_guard {
            handle
        } else {
            let mut gpu = backend.lock().ok()?;
            let data = matrix.as_slice();
            let byte_len = data.len().checked_mul(std::mem::size_of::<f32>())?;
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            let handle = match gpu.upload_raw(bytes) {
                Ok(handle) => handle,
                Err(error) => {
                    self.gpu_failed.store(true, Ordering::Relaxed);
                    Self::log_gpu_dense_fallback(&error.to_string());
                    return None;
                }
            };
            *handle_guard = Some(handle);
            handle
        };
        let mut gpu = backend.lock().ok()?;
        let mut out = match gpu.gemv_f32_device(handle, input, matrix.rows(), matrix.cols()) {
            Ok(out) => out,
            Err(error) => {
                self.gpu_failed.store(true, Ordering::Relaxed);
                Self::log_gpu_dense_fallback(&error.to_string());
                return None;
            }
        };
        if let Some(bias) = bias {
            for (slot, &bias) in out.iter_mut().zip(bias) {
                *slot += bias;
            }
        }
        Self::log_gpu_dense_active(matrix.rows(), matrix.cols());
        Some(out)
    }

    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        let operation = "Linear::forward";
        let in_features = self.in_features();
        if input.len() != in_features {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: in_features,
                actual: input.len(),
            });
        }
        match &self.weight {
            LinearWeight::Dense(matrix) => {
                if let Some(out) = self.gpu_forward_dense(matrix, input, self.bias.as_deref()) {
                    return Ok(out);
                }
                Ok(linear_forward_dense(matrix, input, self.bias.as_deref()))
            }
            LinearWeight::Raw {
                dtype,
                rows,
                cols,
                data,
            } => {
                if let Some(matrix) = self.cached_raw_dense()? {
                    if let Some(out) = self.gpu_forward_dense(&matrix, input, self.bias.as_deref())
                    {
                        return Ok(out);
                    }
                    return Ok(linear_forward_dense(&matrix, input, self.bias.as_deref()));
                }
                let mut out = Vec::with_capacity(*rows);
                match data {
                    LinearRawData::Owned(bytes) => {
                        let row_bytes = dtype.row_size(*cols)?;
                        for row_index in 0..*rows {
                            let start = row_index * row_bytes;
                            let values = dequantize_row_bytes(
                                *dtype,
                                *cols,
                                &bytes[start..start + row_bytes],
                            )?;
                            let mut acc = 0.0f32;
                            for (&weight, &value) in values.iter().zip(input) {
                                acc += weight * value;
                            }
                            if let Some(bias) = &self.bias {
                                acc += bias[row_index];
                            }
                            out.push(acc);
                        }
                    }
                    LinearRawData::FileBacked { path, offset } => {
                        let row_bytes = dtype.row_size(*cols)?;
                        let mut file = File::open(path).map_err(|error| {
                            invalid(
                                operation,
                                format!("open raw weight {}: {error}", path.display()),
                            )
                        })?;
                        let mut row_buffer = vec![0u8; row_bytes];
                        for row_index in 0..*rows {
                            let delta = u64::try_from(row_index * row_bytes)
                                .map_err(|_| ForwardError::ShapeOverflow { operation })?;
                            let position = offset
                                .checked_add(delta)
                                .ok_or(ForwardError::ShapeOverflow { operation })?;
                            file.seek(SeekFrom::Start(position)).map_err(|error| {
                                invalid(
                                    operation,
                                    format!("seek raw weight {}: {error}", path.display()),
                                )
                            })?;
                            file.read_exact(&mut row_buffer).map_err(|error| {
                                invalid(
                                    operation,
                                    format!("read raw weight {}: {error}", path.display()),
                                )
                            })?;
                            let values = dequantize_row_bytes(*dtype, *cols, &row_buffer)?;
                            let mut acc = 0.0f32;
                            for (&weight, &value) in values.iter().zip(input) {
                                acc += weight * value;
                            }
                            if let Some(bias) = &self.bias {
                                acc += bias[row_index];
                            }
                            out.push(acc);
                        }
                    }
                    LinearRawData::CanonicalPacked {
                        data,
                        element_offset,
                    } => {
                        for row_index in 0..*rows {
                            let start = element_offset
                                .checked_add(
                                    row_index
                                        .checked_mul(*cols)
                                        .ok_or(ForwardError::ShapeOverflow { operation })?,
                                )
                                .ok_or(ForwardError::ShapeOverflow { operation })?;
                            let values = data.decode_range(start, *cols)?;
                            let mut acc = 0.0f32;
                            for (&weight, &value) in values.iter().zip(input) {
                                acc += weight * value;
                            }
                            if let Some(bias) = &self.bias {
                                acc += bias[row_index];
                            }
                            out.push(acc);
                        }
                    }
                    LinearRawData::CanonicalPackedFile {
                        data,
                        element_offset,
                    } => {
                        for row_index in 0..*rows {
                            let start = element_offset
                                .checked_add(
                                    row_index
                                        .checked_mul(*cols)
                                        .ok_or(ForwardError::ShapeOverflow { operation })?,
                                )
                                .ok_or(ForwardError::ShapeOverflow { operation })?;
                            let values = data.decode_range(start, *cols)?;
                            let mut acc = 0.0f32;
                            for (&weight, &value) in values.iter().zip(input) {
                                acc += weight * value;
                            }
                            if let Some(bias) = &self.bias {
                                acc += bias[row_index];
                            }
                            out.push(acc);
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Apply to every row (token) of a `[tokens, in_features]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        let operation = "Linear::forward_matrix";
        if input.cols() != self.in_features() {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: self.in_features(),
                actual: input.cols(),
            });
        }
        let out_len = input
            .rows()
            .checked_mul(self.out_features())
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let mut out = Vec::with_capacity(out_len);
        for row in input.as_slice().chunks_exact(input.cols()) {
            out.extend(self.forward(row)?);
        }
        Matrix::new(input.rows(), self.out_features(), out)
    }
}

/// Token embedding table `[vocab, hidden]` stored dense F32 or as raw packed data.
///
/// Dense tables preserve the previous row-major `Matrix` behavior. Raw tables
/// reuse [`LinearRawData`] and dequantize only the requested row via
/// [`EmbeddingTable::row`], so a file-backed embedding table never expands to a
/// full F32 matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddingTable {
    Dense(Matrix),
    Raw {
        dtype: DType,
        rows: usize,
        cols: usize,
        data: LinearRawData,
    },
}

impl EmbeddingTable {
    /// Wrap an existing dense embedding matrix.
    pub fn new(matrix: Matrix) -> Self {
        Self::Dense(matrix)
    }

    /// Build a raw embedding table from owned packed bytes.
    pub fn new_raw(
        dtype: DType,
        rows: usize,
        cols: usize,
        data: Vec<u8>,
    ) -> Result<Self, ForwardError> {
        let operation = "EmbeddingTable::new_raw";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        let expected = expected_bytes(dtype, &[rows, cols])?;
        if data.len() != expected {
            return Err(ForwardError::BufferLengthMismatch {
                operation,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self::Raw {
            dtype,
            rows,
            cols,
            data: LinearRawData::Owned(data),
        })
    }

    /// Build a file-backed raw embedding table without reading its payload.
    pub fn new_raw_file(
        path: impl Into<PathBuf>,
        offset: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "EmbeddingTable::new_raw_file";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        dtype.row_size(cols)?;
        let expected = expected_bytes(dtype, &[rows, cols])?;
        offset
            .checked_add(
                u64::try_from(expected).map_err(|_| ForwardError::ShapeOverflow { operation })?,
            )
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        Ok(Self::Raw {
            dtype,
            rows,
            cols,
            data: LinearRawData::FileBacked {
                path: path.into(),
                offset,
            },
        })
    }

    /// Build a canonical-packed embedding table from engine-form plane bytes.
    pub fn new_canonical_packed(
        data: CanonicalPackedData,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ForwardError> {
        Self::new_canonical_packed_shared(Arc::new(data), rows, cols)
    }

    /// Build a canonical-packed embedding table sharing plane storage.
    pub fn new_canonical_packed_shared(
        data: Arc<CanonicalPackedData>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "EmbeddingTable::new_canonical_packed";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        if data.shape.as_slice() != [rows, cols] {
            return Err(invalid(
                operation,
                format!(
                    "canonical embedding shape {:?} does not match [{rows}, {cols}]",
                    data.shape
                ),
            ));
        }
        let dtype = data.representative_dtype();
        Ok(Self::Raw {
            dtype,
            rows,
            cols,
            data: LinearRawData::CanonicalPacked {
                data,
                element_offset: 0,
            },
        })
    }

    /// Build a file-backed canonical-packed embedding table.
    pub fn new_canonical_packed_file(
        data: CanonicalPackedFileData,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ForwardError> {
        Self::new_canonical_packed_file_shared(Arc::new(data), rows, cols)
    }

    /// Build a file-backed canonical-packed embedding table sharing metadata.
    pub fn new_canonical_packed_file_shared(
        data: Arc<CanonicalPackedFileData>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ForwardError> {
        let operation = "EmbeddingTable::new_canonical_packed_file";
        validate_positive(operation, "rows", rows)?;
        validate_positive(operation, "cols", cols)?;
        if data.shape.as_slice() != [rows, cols] {
            return Err(invalid(
                operation,
                format!(
                    "canonical embedding shape {:?} does not match [{rows}, {cols}]",
                    data.shape
                ),
            ));
        }
        let dtype = data.representative_dtype();
        Ok(Self::Raw {
            dtype,
            rows,
            cols,
            data: LinearRawData::CanonicalPackedFile {
                data,
                element_offset: 0,
            },
        })
    }

    /// Number of vocabulary rows.
    pub fn rows(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.rows(),
            Self::Raw { rows, .. } => *rows,
        }
    }

    /// Hidden width (columns per row).
    pub fn cols(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.cols(),
            Self::Raw { cols, .. } => *cols,
        }
    }

    /// `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows(), self.cols())
    }

    /// Whether the table is stored in raw packed form.
    pub fn is_raw(&self) -> bool {
        matches!(self, Self::Raw { .. })
    }

    /// Storage dtype (`F32` for dense tables).
    pub fn weight_dtype(&self) -> DType {
        match self {
            Self::Dense(_) => DType::F32,
            Self::Raw { dtype, .. } => *dtype,
        }
    }

    /// Borrow the dense matrix when stored dense.
    pub fn dense_matrix(&self) -> Option<&Matrix> {
        match self {
            Self::Dense(matrix) => Some(matrix),
            Self::Raw { .. } => None,
        }
    }

    /// Raw table description when stored raw.
    pub fn raw_table(&self) -> Option<(DType, usize, usize, &LinearRawData)> {
        match self {
            Self::Dense(_) => None,
            Self::Raw {
                dtype,
                rows,
                cols,
                data,
            } => Some((*dtype, *rows, *cols, data)),
        }
    }

    /// Read/dequantize exactly one token row.
    pub fn row(&self, token_id: usize) -> Result<Vec<f32>, ForwardError> {
        let operation = "embedding_lookup";
        let rows = self.rows();
        if token_id >= rows {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: token_id,
                len: rows,
            });
        }
        match self {
            Self::Dense(matrix) => {
                let start = token_id * matrix.cols();
                Ok(matrix.data[start..start + matrix.cols()].to_vec())
            }
            Self::Raw {
                dtype,
                rows: _,
                cols,
                data,
            } => match data {
                LinearRawData::Owned(bytes) => {
                    let row_bytes = dtype.row_size(*cols)?;
                    let start = token_id * row_bytes;
                    dequantize_row_bytes(*dtype, *cols, &bytes[start..start + row_bytes])
                }
                LinearRawData::FileBacked { path, offset } => {
                    let row_bytes = dtype.row_size(*cols)?;
                    let mut file = File::open(path).map_err(|error| {
                        invalid(
                            operation,
                            format!("open raw embedding {}: {error}", path.display()),
                        )
                    })?;
                    let delta = u64::try_from(token_id * row_bytes)
                        .map_err(|_| ForwardError::ShapeOverflow { operation })?;
                    let position = offset
                        .checked_add(delta)
                        .ok_or(ForwardError::ShapeOverflow { operation })?;
                    file.seek(SeekFrom::Start(position)).map_err(|error| {
                        invalid(
                            operation,
                            format!("seek raw embedding {}: {error}", path.display()),
                        )
                    })?;
                    let mut row = vec![0u8; row_bytes];
                    file.read_exact(&mut row).map_err(|error| {
                        invalid(
                            operation,
                            format!("read raw embedding {}: {error}", path.display()),
                        )
                    })?;
                    dequantize_row_bytes(*dtype, *cols, &row)
                }
                LinearRawData::CanonicalPacked {
                    data,
                    element_offset,
                } => {
                    let start = element_offset
                        .checked_add(
                            token_id
                                .checked_mul(*cols)
                                .ok_or(ForwardError::ShapeOverflow { operation })?,
                        )
                        .ok_or(ForwardError::ShapeOverflow { operation })?;
                    data.decode_range(start, *cols)
                }
                LinearRawData::CanonicalPackedFile {
                    data,
                    element_offset,
                } => {
                    let start = element_offset
                        .checked_add(
                            token_id
                                .checked_mul(*cols)
                                .ok_or(ForwardError::ShapeOverflow { operation })?,
                        )
                        .ok_or(ForwardError::ShapeOverflow { operation })?;
                    data.decode_range(start, *cols)
                }
            },
        }
    }

    /// Gather several token rows into a `[tokens, hidden]` matrix.
    pub fn lookup_sequence(&self, token_ids: &[usize]) -> Result<Matrix, ForwardError> {
        let operation = "embedding_lookup_sequence";
        if token_ids.is_empty() {
            return Err(ForwardError::EmptyInput { operation });
        }
        let total = token_ids
            .len()
            .checked_mul(self.cols())
            .ok_or(ForwardError::ShapeOverflow { operation })?;
        let mut data = Vec::with_capacity(total);
        for &token_id in token_ids {
            data.extend_from_slice(&self.row(token_id)?);
        }
        Matrix::new(token_ids.len(), self.cols(), data)
    }

    /// Build the tied output linear layer using the same dense/raw storage.
    pub fn to_linear(&self, bias: Option<Vec<f32>>) -> Result<Linear, ForwardError> {
        match self {
            Self::Dense(matrix) => Linear::new(matrix.clone(), bias),
            Self::Raw {
                dtype,
                rows,
                cols,
                data,
            } => match data {
                LinearRawData::Owned(bytes) => {
                    Linear::new_raw(*dtype, *rows, *cols, bytes.clone(), bias)
                }
                LinearRawData::FileBacked { path, offset } => {
                    Linear::new_raw_file(path.clone(), *offset, *dtype, *rows, *cols, bias)
                }
                LinearRawData::CanonicalPacked {
                    data,
                    element_offset,
                } => Linear::new_canonical_packed_view(
                    data.clone(),
                    *element_offset,
                    *rows,
                    *cols,
                    bias,
                ),
                LinearRawData::CanonicalPackedFile {
                    data,
                    element_offset,
                } => Linear::new_canonical_packed_file_view(
                    data.clone(),
                    *element_offset,
                    *rows,
                    *cols,
                    bias,
                ),
            },
        }
    }

    /// Materialize a dense F32 table (intended for diagnostics or dense-only
    /// consumers; raw row lookups should use [`Self::row`]).
    pub fn to_dense_matrix(&self) -> Result<Matrix, ForwardError> {
        match self {
            Self::Dense(matrix) => Ok(matrix.clone()),
            Self::Raw { .. } => {
                let mut data = Vec::with_capacity(self.rows().saturating_mul(self.cols()));
                for token_id in 0..self.rows() {
                    data.extend_from_slice(&self.row(token_id)?);
                }
                Matrix::new(self.rows(), self.cols(), data)
            }
        }
    }
}

fn validate_bias(
    operation: &'static str,
    rows: usize,
    bias: Option<&[f32]>,
) -> Result<(), ForwardError> {
    if let Some(bias) = bias {
        if bias.len() != rows {
            return Err(ForwardError::DimensionMismatch {
                operation,
                expected: rows,
                actual: bias.len(),
            });
        }
    }
    Ok(())
}

fn dequantize_row_bytes(dtype: DType, cols: usize, row: &[u8]) -> Result<Vec<f32>, ForwardError> {
    let tensor = Tensor::new(dtype, [1, cols], row.to_vec())?;
    Ok(tensor.dequantize_to_f32()?.into_vec())
}

#[allow(clippy::too_many_arguments)]
fn fused_raw_row(
    dtype: DType,
    blocks: usize,
    block_elements: usize,
    block_bytes: usize,
    row: &[u8],
    input: &[f32],
    bias: Option<&[f32]>,
    row_index: usize,
    fused: bool,
    values: &mut [f32],
    operation: &'static str,
) -> Result<f32, ForwardError> {
    let mut acc = 0.0f32;
    for block in 0..blocks {
        let source = &row[block * block_bytes..(block + 1) * block_bytes];
        let input_block = &input[block * block_elements..(block + 1) * block_elements];
        if fused {
            acc += match dtype {
                DType::IQ3_S => crate::tensors::fused_iq3_s_block_dot(source, input_block),
                DType::Q8_0 => crate::tensors::fused_q8_0_block_dot(source, input_block),
                DType::IQ2_S => crate::tensors::fused_iq2_s_block_dot(source, input_block),
                DType::Q2_0 => crate::tensors::fused_q2_0_block_dot(source, input_block),
                DType::IQ3_XXS => crate::tensors::fused_iq3_xxs_block_dot(source, input_block),
                DType::IQ4_NL => crate::tensors::fused_iq4_nl_block_dot(source, input_block),
                DType::IQ4_XS => crate::tensors::fused_iq4_xs_block_dot(source, input_block),
                _ => unreachable!(),
            }
            .map_err(ForwardError::Tensor)?;
        } else {
            let destination = &mut values[block * block_elements..(block + 1) * block_elements];
            dequantize_block(dtype, source, destination).map_err(ForwardError::Tensor)?;
        }
    }
    if !fused {
        acc = dot_row_f32(values, input);
    }
    if let Some(bias) = bias {
        acc += bias[row_index];
    }
    let _ = operation;
    Ok(acc)
}

/// Fused raw matvec: dequantize one stored row, immediately dot it with
/// `dot_row_f32`, and keep only one dequantized row live at a time.
///
/// `bytes` is the complete packed `[rows, cols]` row-major matrix in `dtype`
/// (any dtype accepted by [`dequantize_row_bytes`]). This avoids materializing
/// the full F32 matrix and uses the same row accumulation/SIMD path as dense
/// `Linear::forward`.
pub(crate) fn fused_raw_matvec_bytes(
    dtype: DType,
    rows: usize,
    cols: usize,
    bytes: &[u8],
    input: &[f32],
    bias: Option<&[f32]>,
    operation: &'static str,
) -> Result<Vec<f32>, ForwardError> {
    validate_positive(operation, "rows", rows)?;
    validate_positive(operation, "cols", cols)?;
    if input.len() != cols {
        return Err(ForwardError::DimensionMismatch {
            operation,
            expected: cols,
            actual: input.len(),
        });
    }
    validate_bias(operation, rows, bias)?;
    let row_bytes = dtype.row_size(cols)?;
    let expected = expected_bytes(dtype, &[rows, cols])?;
    if bytes.len() != expected {
        return Err(ForwardError::BufferLengthMismatch {
            operation,
            expected,
            actual: bytes.len(),
        });
    }
    let block_elements = dtype.block_elements();
    let block_bytes = dtype.block_bytes();
    if cols % block_elements != 0 {
        return Err(ForwardError::ShapeOverflow { operation });
    }
    let blocks = cols / block_elements;
    let fused = matches!(
        dtype,
        DType::IQ3_S
            | DType::Q8_0
            | DType::IQ2_S
            | DType::IQ3_XXS
            | DType::IQ4_NL
            | DType::IQ4_XS
            | DType::Q2_0
    );
    let elements = rows.saturating_mul(cols);
    let available = linear_cpu_threads();
    let limit = linear_thread_limit();
    let requested = if limit > 0 {
        available.min(limit)
    } else {
        available
    };
    let threads = if elements >= 262_144 {
        requested.min(rows).max(1)
    } else {
        1
    };
    if threads <= 1 {
        let mut values = if fused {
            Vec::new()
        } else {
            vec![0.0f32; cols]
        };
        let mut out = Vec::with_capacity(rows);
        for row_index in 0..rows {
            let start = row_index
                .checked_mul(row_bytes)
                .ok_or(ForwardError::ShapeOverflow { operation })?;
            let end = start
                .checked_add(row_bytes)
                .ok_or(ForwardError::ShapeOverflow { operation })?;
            let row = &bytes[start..end];
            let mut acc = 0.0f32;
            for block in 0..blocks {
                let source = &row[block * block_bytes..(block + 1) * block_bytes];
                let input_block = &input[block * block_elements..(block + 1) * block_elements];
                if fused {
                    acc += match dtype {
                        DType::IQ3_S => crate::tensors::fused_iq3_s_block_dot(source, input_block),
                        DType::Q8_0 => crate::tensors::fused_q8_0_block_dot(source, input_block),
                        DType::IQ2_S => crate::tensors::fused_iq2_s_block_dot(source, input_block),
                        DType::Q2_0 => crate::tensors::fused_q2_0_block_dot(source, input_block),
                        DType::IQ3_XXS => {
                            crate::tensors::fused_iq3_xxs_block_dot(source, input_block)
                        }
                        DType::IQ4_NL => {
                            crate::tensors::fused_iq4_nl_block_dot(source, input_block)
                        }
                        DType::IQ4_XS => {
                            crate::tensors::fused_iq4_xs_block_dot(source, input_block)
                        }
                        _ => unreachable!(),
                    }
                    .map_err(ForwardError::Tensor)?;
                } else {
                    let destination =
                        &mut values[block * block_elements..(block + 1) * block_elements];
                    dequantize_block(dtype, source, destination).map_err(ForwardError::Tensor)?;
                }
            }
            if !fused {
                acc = dot_row_f32(&values, input);
            }
            if let Some(bias) = bias {
                acc += bias[row_index];
            }
            out.push(acc);
        }
        return Ok(out);
    }
    let mut out = vec![0.0f32; rows];
    let rows_per_thread = rows.div_ceil(threads);
    std::thread::scope(|scope| -> Result<(), ForwardError> {
        let mut handles = Vec::new();
        for (chunk_index, out_chunk) in out.chunks_mut(rows_per_thread).enumerate() {
            let start_row = chunk_index * rows_per_thread;
            let bytes = &bytes;
            let input = &input;
            let bias = bias;
            handles.push(scope.spawn(move || -> Result<(), ForwardError> {
                let mut values = if fused {
                    Vec::new()
                } else {
                    vec![0.0f32; cols]
                };
                for (local_index, slot) in out_chunk.iter_mut().enumerate() {
                    let row_index = start_row + local_index;
                    let start = row_index
                        .checked_mul(row_bytes)
                        .ok_or(ForwardError::ShapeOverflow { operation })?;
                    let end = start
                        .checked_add(row_bytes)
                        .ok_or(ForwardError::ShapeOverflow { operation })?;
                    *slot = fused_raw_row(
                        dtype,
                        blocks,
                        block_elements,
                        block_bytes,
                        &bytes[start..end],
                        input,
                        bias,
                        row_index,
                        fused,
                        &mut values,
                        operation,
                    )?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| ForwardError::ShapeOverflow { operation })??;
        }
        Ok(())
    })?;
    Ok(out)
}

/// Dense two-layer MLP: `down(activation(up(x)))`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mlp {
    up: Linear,
    down: Linear,
    activation: Activation,
}

impl Mlp {
    /// Validate that `up`'s output width matches `down`'s input width.
    pub fn new(up: Linear, down: Linear, activation: Activation) -> Result<Self, ForwardError> {
        if up.out_features() != down.in_features() {
            return Err(invalid(
                "Mlp::new",
                format!(
                    "up out_features ({}) must equal down in_features ({})",
                    up.out_features(),
                    down.in_features()
                ),
            ));
        }
        Ok(Self {
            up,
            down,
            activation,
        })
    }

    /// Input feature count.
    pub fn input_dim(&self) -> usize {
        self.up.in_features()
    }

    /// Output feature count.
    pub fn output_dim(&self) -> usize {
        self.down.out_features()
    }

    /// Hidden width.
    pub fn hidden_dim(&self) -> usize {
        self.up.out_features()
    }

    /// Activation used between the two linear layers.
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Apply to one input vector.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        let mut hidden = self.up.forward(input)?;
        self.activation.apply_slice(&mut hidden);
        self.down.forward(&hidden)
    }

    /// Apply to every row (token) of a `[tokens, input_dim]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        let mut hidden = self.up.forward_matrix(input)?;
        self.activation.apply_slice(hidden.as_mut_slice());
        self.down.forward_matrix(&hidden)
    }
}

/// Gated feed-forward block: `down(activation(gate(x)) * up(x))`.
///
/// `gate` and `up` share `[hidden, input]` dimensions; `down` is
/// `[output, hidden]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedFfn {
    gate: Linear,
    up: Linear,
    down: Linear,
    activation: Activation,
}

impl GatedFfn {
    /// Validate the shared hidden/input widths and the down projection.
    pub fn new(
        gate: Linear,
        up: Linear,
        down: Linear,
        activation: Activation,
    ) -> Result<Self, ForwardError> {
        let operation = "GatedFfn::new";
        if gate.in_features() != up.in_features() {
            return Err(invalid(
                operation,
                format!(
                    "gate in_features ({}) must equal up in_features ({})",
                    gate.in_features(),
                    up.in_features()
                ),
            ));
        }
        if gate.out_features() != up.out_features() {
            return Err(invalid(
                operation,
                format!(
                    "gate out_features ({}) must equal up out_features ({})",
                    gate.out_features(),
                    up.out_features()
                ),
            ));
        }
        if gate.out_features() != down.in_features() {
            return Err(invalid(
                operation,
                format!(
                    "gate out_features ({}) must equal down in_features ({})",
                    gate.out_features(),
                    down.in_features()
                ),
            ));
        }
        Ok(Self {
            gate,
            up,
            down,
            activation,
        })
    }

    /// Input feature count.
    pub fn input_dim(&self) -> usize {
        self.up.in_features()
    }

    /// Output feature count.
    pub fn output_dim(&self) -> usize {
        self.down.out_features()
    }

    /// Hidden width (`gate`/`up` output features).
    pub fn hidden_dim(&self) -> usize {
        self.up.out_features()
    }

    /// Activation applied to the gate branch before multiplying with `up`.
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Apply to one input vector.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        let gate = self.gate.forward(input)?;
        let up = self.up.forward(input)?;
        let hidden: Vec<f32> = if self.activation == Activation::Silu {
            if let Some(fused) = crate::metal_backend::metal_forward_silu_mul(&gate, &up) {
                fused
            } else {
                gate.iter()
                    .zip(up.iter())
                    .map(|(&gate_value, &up_value)| self.activation.apply(gate_value) * up_value)
                    .collect()
            }
        } else {
            gate.iter()
                .zip(up.iter())
                .map(|(&gate_value, &up_value)| self.activation.apply(gate_value) * up_value)
                .collect()
        };
        self.down.forward(&hidden)
    }

    /// Apply to every row (token) of a `[tokens, input_dim]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        let gate = self.gate.forward_matrix(input)?;
        let up = self.up.forward_matrix(input)?;
        let hidden = if self.activation == Activation::Silu {
            match crate::metal_backend::metal_forward_silu_mul(gate.as_slice(), up.as_slice()) {
                Some(fused) => Matrix::new(input.rows(), gate.cols(), fused)?,
                None => {
                    let mut gated = gate;
                    for (gate_value, &up_value) in
                        gated.as_mut_slice().iter_mut().zip(up.as_slice())
                    {
                        *gate_value = self.activation.apply(*gate_value) * up_value;
                    }
                    gated
                }
            }
        } else {
            let mut gated = gate;
            for (gate_value, &up_value) in gated.as_mut_slice().iter_mut().zip(up.as_slice()) {
                *gate_value = self.activation.apply(*gate_value) * up_value;
            }
            gated
        };
        self.down.forward_matrix(&hidden)
    }
}

/// Gather one token row from a `[vocab, hidden]` embedding matrix.
pub fn embedding_lookup(table: &Matrix, token_id: usize) -> Result<Vec<f32>, ForwardError> {
    let operation = "embedding_lookup";
    if token_id >= table.rows() {
        return Err(ForwardError::IndexOutOfBounds {
            operation,
            index: token_id,
            len: table.rows(),
        });
    }
    let start = token_id * table.cols();
    Ok(table.data[start..start + table.cols()].to_vec())
}

/// Gather multiple token rows into a `[tokens, hidden]` matrix. Token sequences
/// must be non-empty because matrices have no zero-row representation.
pub fn embedding_lookup_sequence(
    table: &Matrix,
    token_ids: &[usize],
) -> Result<Matrix, ForwardError> {
    let operation = "embedding_lookup_sequence";
    if token_ids.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    let total = token_ids
        .len()
        .checked_mul(table.cols())
        .ok_or(ForwardError::ShapeOverflow { operation })?;
    let mut data = Vec::with_capacity(total);
    for &token_id in token_ids {
        if token_id >= table.rows() {
            return Err(ForwardError::IndexOutOfBounds {
                operation,
                index: token_id,
                len: table.rows(),
            });
        }
        let start = token_id * table.cols();
        data.extend_from_slice(&table.data[start..start + table.cols()]);
    }
    Matrix::new(token_ids.len(), table.cols(), data)
}

/// Result of top-k MoE routing: selected expert indices and normalized weights.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeRoute {
    /// Selected expert indices, ordered by descending logit with ties broken by
    /// lower expert index.
    pub experts: Vec<usize>,
    /// Softmax over the selected logits; same length/order as `experts` and sums
    /// to one.
    pub weights: Vec<f32>,
}

/// Scalar top-k MoE routing over `num_experts` router logits.
///
/// Ties are resolved toward the lower expert index; the selected logits are
/// renormalized with a softmax (equivalent to top-k probabilities renormalized).
/// Empty input, non-finite logits, `top_k == 0`, and `top_k > num_experts` are
/// errors.
pub fn moe_top_k_route(router_logits: &[f32], top_k: usize) -> Result<MoeRoute, ForwardError> {
    let operation = "moe_top_k_route";
    if router_logits.is_empty() {
        return Err(ForwardError::EmptyInput { operation });
    }
    if top_k == 0 {
        return Err(invalid(operation, "top_k must be at least 1"));
    }
    if top_k > router_logits.len() {
        return Err(invalid(
            operation,
            format!(
                "top_k ({top_k}) exceeds number of experts ({})",
                router_logits.len()
            ),
        ));
    }
    if router_logits.iter().any(|value| !value.is_finite()) {
        return Err(invalid(operation, "router logits must be finite"));
    }
    let mut order: Vec<usize> = (0..router_logits.len()).collect();
    order.sort_by(|&a, &b| {
        router_logits[b]
            .total_cmp(&router_logits[a])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(top_k);
    let selected: Vec<f32> = order.iter().map(|&expert| router_logits[expert]).collect();
    let weights = softmax(&selected)?;
    Ok(MoeRoute {
        experts: order,
        weights,
    })
}

/// Typed MoE router configuration: fixed expert count and top-k.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeRouter {
    num_experts: usize,
    top_k: usize,
}

impl MoeRouter {
    /// Validate `num_experts > 0` and `1 <= top_k <= num_experts`.
    pub fn new(num_experts: usize, top_k: usize) -> Result<Self, ForwardError> {
        let operation = "MoeRouter::new";
        validate_positive(operation, "num_experts", num_experts)?;
        if top_k == 0 || top_k > num_experts {
            return Err(invalid(
                operation,
                format!("top_k ({top_k}) must be in 1..={num_experts}"),
            ));
        }
        Ok(Self { num_experts, top_k })
    }

    /// Number of experts.
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Number of selected experts per token.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Route one token, requiring exactly `num_experts` logits.
    pub fn route(&self, router_logits: &[f32]) -> Result<MoeRoute, ForwardError> {
        if router_logits.len() != self.num_experts {
            return Err(ForwardError::DimensionMismatch {
                operation: "MoeRouter::route",
                expected: self.num_experts,
                actual: router_logits.len(),
            });
        }
        moe_top_k_route(router_logits, self.top_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::Tensor;

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "length mismatch: {actual:?} vs {expected:?}"
        );
        for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual_value - expected_value).abs() <= tolerance,
                "index {index}: actual {actual_value}, expected {expected_value}, tolerance {tolerance}"
            );
        }
    }

    #[test]
    fn matrix_helpers_cover_row_major_math_and_bounds() {
        let matrix = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
        assert_eq!(matrix.shape(), (2, 3));
        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.cols(), 3);
        assert_eq!(matrix.len(), 6);
        assert_eq!(matrix.row(1).unwrap(), &[4.0, 5.0, 6.0][..]);
        assert_eq!(matrix.get(1, 2).unwrap(), 6.0);

        let mut matrix_mut = matrix.clone();
        matrix_mut.set(0, 1, 9.0).unwrap();
        assert_eq!(matrix_mut.get(0, 1).unwrap(), 9.0);
        matrix_mut.row_mut(1).unwrap()[0] = -4.0;
        assert_eq!(matrix_mut.get(1, 0).unwrap(), -4.0);

        let transposed = matrix.transpose();
        assert_eq!(transposed.shape(), (3, 2));
        assert_eq!(transposed.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..]);

        assert_close(
            &matrix.matvec(&[1.0, 0.0, -1.0]).unwrap(),
            &[-2.0, -2.0],
            1e-6,
        );
        let rhs = Matrix::from_rows(&[vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]).unwrap();
        let product = matrix.matmul(&rhs).unwrap();
        assert_eq!(product.shape(), (2, 2));
        assert_eq!(product.as_slice(), &[4.0, 5.0, 10.0, 11.0][..]);
        assert_eq!(Matrix::zeros(2, 2).unwrap().as_slice(), &[0.0; 4][..]);
        assert_close(
            &[dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap()],
            &[32.0],
            1e-6,
        );

        assert!(matches!(
            Matrix::new(2, 2, vec![1.0; 3]),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Matrix::new",
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            Matrix::new(0, 2, Vec::new()),
            Err(ForwardError::ZeroDimension {
                operation: "Matrix::new",
                name: "rows"
            })
        ));
        assert!(matches!(
            Matrix::new(2, 0, Vec::new()),
            Err(ForwardError::ZeroDimension {
                operation: "Matrix::new",
                name: "cols"
            })
        ));
        assert!(matches!(
            Matrix::new(usize::MAX, 2, Vec::new()),
            Err(ForwardError::ShapeOverflow {
                operation: "Matrix::new"
            })
        ));
        assert!(matches!(
            Matrix::from_rows(&[]),
            Err(ForwardError::EmptyInput {
                operation: "Matrix::from_rows"
            })
        ));
        assert!(matches!(
            Matrix::from_rows(&[vec![1.0], vec![1.0, 2.0]]),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Matrix::from_rows",
                expected: 1,
                actual: 2
            })
        ));
        assert!(matches!(
            matrix.get(2, 0),
            Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::get",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            matrix.get(0, 3),
            Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::get",
                index: 3,
                len: 3
            })
        ));
        assert!(matches!(
            matrix_mut.set(5, 0, 1.0),
            Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::set",
                index: 5,
                len: 2
            })
        ));
        assert!(matches!(
            matrix.row(2),
            Err(ForwardError::IndexOutOfBounds {
                operation: "Matrix::row",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            matrix.matvec(&[1.0, 2.0]),
            Err(ForwardError::DimensionMismatch {
                operation: "Matrix::matvec",
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            matrix.matmul(&Matrix::zeros(2, 2).unwrap()),
            Err(ForwardError::DimensionMismatch {
                operation: "Matrix::matmul",
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            dot(&[1.0, 2.0], &[1.0]),
            Err(ForwardError::DimensionMismatch {
                operation: "dot",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            dot(&[], &[]),
            Err(ForwardError::EmptyInput { operation: "dot" })
        ));
    }

    #[test]
    fn matrix_tensor_interop_checks_rank() {
        let tensor = Tensor::from_f32([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let matrix = Matrix::from_tensor(&tensor).unwrap();
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.as_slice(), &[1.0, 2.0, 3.0, 4.0][..]);
        let back = matrix.to_tensor().unwrap();
        assert_eq!(back.shape(), [2, 2].as_slice());
        assert_eq!(back.dtype(), crate::tensors::DType::F32);
        assert_eq!(back, tensor);
        assert!(matches!(
            Matrix::from_tensor(&Tensor::from_f32([4], vec![1.0, 2.0, 3.0, 4.0]).unwrap()),
            Err(ForwardError::DimensionMismatch {
                operation: "Matrix::from_tensor",
                expected: 2,
                actual: 1
            })
        ));
    }

    #[test]
    fn rms_norm_matches_scalar_reference() {
        let input = [1.0, 2.0, 3.0, 4.0];
        let weight = [1.0, 0.5, -1.0, 2.0];
        let eps = 1e-5;
        let expected = [0.365_148_13, 0.365_148_13, -1.095_444_4, 2.921_185];
        assert_close(&rms_norm(&input, &weight, eps).unwrap(), &expected, 1e-5);

        let norm = RmsNorm::new(weight.to_vec(), eps).unwrap();
        assert_eq!(norm.dim(), 4);
        assert_eq!(norm.eps(), eps);
        assert_eq!(norm.weight(), &weight[..]);
        assert_close(&norm.forward(&input).unwrap(), &expected, 1e-5);

        let matrix =
            Matrix::from_rows(&[vec![1.0, 2.0, 3.0, 4.0], vec![4.0, 3.0, 2.0, 1.0]]).unwrap();
        let normalized = norm.forward_matrix(&matrix).unwrap();
        assert_eq!(normalized.shape(), (2, 4));
        assert_close(normalized.row(0).unwrap(), &expected, 1e-5);
        assert_close(
            normalized.row(1).unwrap(),
            &rms_norm(&[4.0, 3.0, 2.0, 1.0], &weight, eps).unwrap(),
            1e-5,
        );

        assert!(matches!(
            rms_norm(&[1.0], &weight, eps),
            Err(ForwardError::DimensionMismatch {
                operation: "rms_norm",
                expected: 1,
                actual: 4
            })
        ));
        assert!(matches!(
            rms_norm(&[], &[], eps),
            Err(ForwardError::EmptyInput {
                operation: "rms_norm"
            })
        ));
        assert!(matches!(
            RmsNorm::new(weight.to_vec(), 0.0),
            Err(ForwardError::InvalidArgument {
                operation: "RmsNorm::new",
                ..
            })
        ));
        assert!(matches!(
            RmsNorm::new(weight.to_vec(), f32::NAN),
            Err(ForwardError::InvalidArgument {
                operation: "RmsNorm::new",
                ..
            })
        ));
        assert!(matches!(
            RmsNorm::new(Vec::new(), eps),
            Err(ForwardError::EmptyInput {
                operation: "RmsNorm::new"
            })
        ));
        assert!(matches!(
            norm.forward_matrix(&Matrix::zeros(2, 2).unwrap()),
            Err(ForwardError::DimensionMismatch {
                operation: "RmsNorm::forward_matrix",
                expected: 4,
                actual: 2
            })
        ));
    }

    #[test]
    fn layer_norm_matches_scalar_reference() {
        let input = [1.0, 2.0, 3.0, 4.0];
        let weight = [1.0, 2.0, 0.5, -1.0];
        let bias = [0.1, -0.2, 0.3, 0.4];
        let eps = 1e-5;
        let expected = [-1.241_635_4, -1.094_423_6, 0.523_605_9, -0.941_635_4];
        assert_close(
            &layer_norm(&input, &weight, &bias, eps).unwrap(),
            &expected,
            1e-5,
        );

        let norm = LayerNorm::new(weight.to_vec(), bias.to_vec(), eps).unwrap();
        assert_eq!(norm.dim(), 4);
        assert_eq!(norm.eps(), eps);
        assert_eq!(norm.weight(), &weight[..]);
        assert_eq!(norm.bias(), &bias[..]);
        assert_close(&norm.forward(&input).unwrap(), &expected, 1e-5);

        let matrix =
            Matrix::from_rows(&[vec![1.0, 2.0, 3.0, 4.0], vec![4.0, 3.0, 2.0, 1.0]]).unwrap();
        let normalized = norm.forward_matrix(&matrix).unwrap();
        assert_eq!(normalized.shape(), (2, 4));
        assert_close(normalized.row(0).unwrap(), &expected, 1e-5);
        assert_close(
            normalized.row(1).unwrap(),
            &layer_norm(&[4.0, 3.0, 2.0, 1.0], &weight, &bias, eps).unwrap(),
            1e-5,
        );

        assert!(matches!(
            layer_norm(&input, &weight, &[0.0; 2], eps),
            Err(ForwardError::DimensionMismatch {
                operation: "layer_norm",
                expected: 4,
                actual: 2
            })
        ));
        assert!(matches!(
            layer_norm(&[], &[], &[], eps),
            Err(ForwardError::EmptyInput {
                operation: "layer_norm"
            })
        ));
        assert!(matches!(
            LayerNorm::new(weight.to_vec(), vec![0.0; 2], eps),
            Err(ForwardError::DimensionMismatch {
                operation: "LayerNorm::new",
                expected: 4,
                actual: 2
            })
        ));
        assert!(matches!(
            LayerNorm::new(weight.to_vec(), bias.to_vec(), -1.0),
            Err(ForwardError::InvalidArgument {
                operation: "LayerNorm::new",
                ..
            })
        ));
        assert!(matches!(
            norm.forward_matrix(&Matrix::zeros(1, 2).unwrap()),
            Err(ForwardError::DimensionMismatch {
                operation: "LayerNorm::forward_matrix",
                expected: 4,
                actual: 2
            })
        ));
    }

    #[test]
    fn softmax_is_stable_and_validated() {
        let actual = softmax(&[1.0, 2.0, 3.0]).unwrap();
        assert_close(&actual, &[0.090_030_57, 0.244_728_47, 0.665_240_96], 1e-6);
        let uniform = softmax(&[0.0, 0.0, 0.0]).unwrap();
        assert_close(&uniform, &[1.0 / 3.0; 3], 1e-6);
        let shifted = softmax(&[1000.0, 1001.0, 1002.0]).unwrap();
        assert_close(&shifted, &actual, 1e-6);
        assert!(matches!(
            softmax(&[]),
            Err(ForwardError::EmptyInput {
                operation: "softmax"
            })
        ));
        assert!(matches!(
            softmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Err(ForwardError::InvalidArgument {
                operation: "softmax",
                ..
            })
        ));
        assert!(matches!(
            softmax(&[f32::NAN]),
            Err(ForwardError::InvalidArgument {
                operation: "softmax",
                ..
            })
        ));
    }

    #[test]
    fn rope_rotates_pairs_by_position_and_pairing() {
        let (sin_one, cos_one) = 1.0f32.sin_cos();

        // Half-split, partial rotary: pairs (0, 2) and (1, 3); index 4 passes through.
        let rope = Rope::new(5, 4, 10_000.0).unwrap();
        assert_eq!(rope.head_dim(), 5);
        assert_eq!(rope.rotary_dim(), 4);
        assert_eq!(rope.base(), 10_000.0);
        assert_eq!(rope.pairing(), RopePairing::HalfSplit);
        let mut head = [1.0, 0.0, 0.0, 0.0, 7.0];
        rope.apply_head(&mut head, 1).unwrap();
        assert_close(&head, &[cos_one, 0.0, sin_one, 0.0, 7.0], 1e-6);

        // Position zero is identity.
        let mut unchanged = [1.0, 2.0, 3.0, 4.0, 5.0];
        rope.apply_head(&mut unchanged, 0).unwrap();
        assert_close(&unchanged, &[1.0, 2.0, 3.0, 4.0, 5.0], 1e-6);

        // Adjacent pairing on the same rank.
        let adjacent = Rope::with_pairing(4, 4, 10_000.0, RopePairing::Adjacent).unwrap();
        let mut adjacent_head = [1.0, 0.0, 0.0, 0.0];
        adjacent.apply_head(&mut adjacent_head, 1).unwrap();
        assert_close(&adjacent_head, &[cos_one, sin_one, 0.0, 0.0], 1e-6);

        // All heads at one position.
        let full = Rope::new(4, 4, 10_000.0).unwrap();
        let mut heads = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        full.apply_heads(&mut heads, 2, 1).unwrap();
        assert_close(
            &heads,
            &[cos_one, 0.0, sin_one, 0.0, cos_one, 0.0, sin_one, 0.0],
            1e-6,
        );

        // Sequences advance the position once per token.
        let mut sequence = vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ];
        full.apply_sequence(&mut sequence, 2, 2, 1).unwrap();
        let (sin_two, cos_two) = 2.0f32.sin_cos();
        assert_close(
            &sequence,
            &[
                cos_one, 0.0, sin_one, 0.0, cos_one, 0.0, sin_one, 0.0, cos_two, 0.0, sin_two, 0.0,
                cos_two, 0.0, sin_two, 0.0,
            ],
            1e-5,
        );

        assert!(matches!(
            Rope::with_pairing(4, 3, 10_000.0, RopePairing::HalfSplit),
            Err(ForwardError::InvalidArgument {
                operation: "Rope::with_pairing",
                ..
            })
        ));
        assert!(matches!(
            Rope::new(4, 6, 10_000.0),
            Err(ForwardError::InvalidArgument {
                operation: "Rope::with_pairing",
                ..
            })
        ));
        assert!(matches!(
            Rope::new(0, 0, 10_000.0),
            Err(ForwardError::ZeroDimension {
                operation: "Rope::with_pairing",
                name: "head_dim"
            })
        ));
        assert!(matches!(
            Rope::new(4, 4, 0.0),
            Err(ForwardError::InvalidArgument {
                operation: "Rope::with_pairing",
                ..
            })
        ));
        let mut short = [1.0, 0.0];
        assert!(matches!(
            rope.apply_head(&mut short, 1),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Rope::apply_head",
                expected: 5,
                actual: 2
            })
        ));
        assert!(matches!(
            rope.apply_heads(&mut [0.0; 4], 1, 1),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Rope::apply_heads",
                expected: 5,
                actual: 4
            })
        ));
        assert!(matches!(
            rope.apply_heads(&mut [], 0, 1),
            Err(ForwardError::ZeroDimension {
                operation: "Rope::apply_heads",
                name: "num_heads"
            })
        ));
        assert!(matches!(
            rope.apply_sequence(&mut [0.0; 4], 1, 1, 0),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Rope::apply_sequence",
                expected: 5,
                actual: 4
            })
        ));
    }

    #[test]
    fn kv_cache_appends_reads_and_rejects_overflow() {
        let mut cache = KvCache::new(2, 2, 2).unwrap();
        assert_eq!(cache.max_seq_len(), 2);
        assert_eq!(cache.num_kv_heads(), 2);
        assert_eq!(cache.head_dim(), 2);
        assert_eq!(cache.row_len(), 4);
        assert_eq!(cache.remaining(), 2);
        assert!(cache.is_empty());
        assert!(!cache.is_full());
        assert!(cache.keys().is_empty());
        assert!(cache.values().is_empty());

        let position = cache
            .append(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0])
            .unwrap();
        assert_eq!(position, 0);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.remaining(), 1);
        assert_eq!(cache.keys(), &[1.0, 2.0, 3.0, 4.0][..]);
        assert_eq!(cache.values(), &[10.0, 20.0, 30.0, 40.0][..]);
        assert_eq!(cache.keys_at(0).unwrap(), &[1.0, 2.0, 3.0, 4.0][..]);
        assert_eq!(cache.values_at(0).unwrap(), &[10.0, 20.0, 30.0, 40.0][..]);
        assert_eq!(cache.key(0, 1).unwrap(), &[3.0, 4.0][..]);
        assert_eq!(cache.value(0, 0).unwrap(), &[10.0, 20.0][..]);

        let second = cache
            .append(&[5.0, 6.0, 7.0, 8.0], &[50.0, 60.0, 70.0, 80.0])
            .unwrap();
        assert_eq!(second, 1);
        assert_eq!(cache.len(), 2);
        assert!(cache.is_full());
        assert_eq!(cache.keys().len(), 8);
        assert_eq!(cache.keys_at(1).unwrap(), &[5.0, 6.0, 7.0, 8.0][..]);
        assert_eq!(cache.key(1, 1).unwrap(), &[7.0, 8.0][..]);
        assert_eq!(cache.value(1, 1).unwrap(), &[70.0, 80.0][..]);

        assert!(matches!(
            cache.append(&[0.0; 4], &[0.0; 4]),
            Err(ForwardError::CacheFull { capacity: 2 })
        ));
        assert!(matches!(
            cache.append(&[0.0; 3], &[0.0; 4]),
            Err(ForwardError::BufferLengthMismatch {
                operation: "KvCache::append",
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            cache.append(&[0.0; 4], &[0.0; 3]),
            Err(ForwardError::BufferLengthMismatch {
                operation: "KvCache::append",
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            cache.keys_at(2),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::keys_at",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            cache.values_at(2),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::values_at",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            cache.key(0, 2),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::key",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            cache.key(2, 0),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::key",
                index: 2,
                len: 2
            })
        ));
        assert!(matches!(
            cache.value(2, 0),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::value",
                index: 2,
                len: 2
            })
        ));

        cache.truncate(1).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.keys(), &[1.0, 2.0, 3.0, 4.0][..]);
        assert!(matches!(
            cache.keys_at(1),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::keys_at",
                index: 1,
                len: 1
            })
        ));
        assert!(matches!(
            cache.truncate(5),
            Err(ForwardError::IndexOutOfBounds {
                operation: "KvCache::truncate",
                index: 5,
                len: 1
            })
        ));

        cache.clear();
        assert!(cache.is_empty());
        assert!(cache.keys().is_empty());
        let reused = cache.append(&[9.0; 4], &[8.0; 4]).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(cache.keys_at(0).unwrap(), &[9.0; 4][..]);

        assert!(matches!(
            KvCache::new(0, 1, 1),
            Err(ForwardError::ZeroDimension {
                operation: "KvCache::new",
                name: "max_seq_len"
            })
        ));
        assert!(matches!(
            KvCache::new(1, 0, 1),
            Err(ForwardError::ZeroDimension {
                operation: "KvCache::new",
                name: "num_kv_heads"
            })
        ));
        assert!(matches!(
            KvCache::new(1, 1, 0),
            Err(ForwardError::ZeroDimension {
                operation: "KvCache::new",
                name: "head_dim"
            })
        ));
        assert!(matches!(
            KvCache::new(usize::MAX, 2, 2),
            Err(ForwardError::ShapeOverflow {
                operation: "KvCache::new"
            })
        ));
    }

    #[test]
    fn scaled_dot_product_attention_matches_reference_and_causal_mask() {
        // Non-causal, head_dim = 2, scale = 1/sqrt(2):
        // logits [1/sqrt(2), 0], weights [0.66976155, 0.33023845].
        let query = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap();
        let key = Matrix::from_rows(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        let value = Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let out = scaled_dot_product_attention(&query, &key, &value, false).unwrap();
        assert_eq!(out.shape(), (1, 2));
        assert_close(out.as_slice(), &[1.660_476_9, 2.660_477], 1e-5);

        // Explicit scale = 1.0 changes the softmax temperature.
        let scaled =
            scaled_dot_product_attention_with_scale(&query, &key, &value, false, 1.0).unwrap();
        assert_close(scaled.as_slice(), &[1.537_882_9, 2.537_882_9], 1e-5);

        // Causal head_dim = 1: row 0 sees only key 0; row 1 sees both equal keys.
        let causal_q = Matrix::new(2, 1, vec![1.0, 0.0]).unwrap();
        let causal_k = Matrix::new(2, 1, vec![1.0, 1.0]).unwrap();
        let causal_v = Matrix::new(2, 1, vec![10.0, 20.0]).unwrap();
        let causal_out =
            scaled_dot_product_attention(&causal_q, &causal_k, &causal_v, true).unwrap();
        assert_close(causal_out.as_slice(), &[10.0, 15.0], 1e-6);

        // A single decode query with causal=true attends to the whole past.
        let decode_q = Matrix::new(1, 1, vec![1.0]).unwrap();
        let decode_out =
            scaled_dot_product_attention(&decode_q, &causal_k, &causal_v, true).unwrap();
        assert_close(decode_out.as_slice(), &[15.0], 1e-6);

        assert!(matches!(
            scaled_dot_product_attention(&Matrix::zeros(3, 1).unwrap(), &causal_k, &causal_v, true),
            Err(ForwardError::InvalidArgument {
                operation: "scaled_dot_product_attention",
                ..
            })
        ));
        assert!(matches!(
            scaled_dot_product_attention(&query, &Matrix::zeros(2, 3).unwrap(), &value, false),
            Err(ForwardError::DimensionMismatch {
                operation: "scaled_dot_product_attention",
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            scaled_dot_product_attention(
                &query,
                &key,
                &Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap(),
                false
            ),
            Err(ForwardError::DimensionMismatch {
                operation: "scaled_dot_product_attention",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            scaled_dot_product_attention_with_scale(&query, &key, &value, false, 0.0),
            Err(ForwardError::InvalidArgument {
                operation: "scaled_dot_product_attention_with_scale",
                ..
            })
        ));
    }

    #[test]
    fn attention_with_cache_supports_gqa_and_decode() {
        let attention = Attention::new(2, 1, 2).unwrap();
        assert_eq!(attention.num_heads(), 2);
        assert_eq!(attention.num_kv_heads(), 1);
        assert_eq!(attention.head_dim(), 2);
        assert_close(&[attention.scale()], &[0.5f32.sqrt()], 1e-6);

        let mut cache = KvCache::new(3, 1, 2).unwrap();
        let first = attention
            .forward_step(&[1.0, 0.0, 0.0, 1.0], &[1.0, 0.0], &[1.0, 2.0], &mut cache)
            .unwrap();
        assert_eq!(cache.len(), 1);
        assert_close(&first, &[1.0, 2.0, 1.0, 2.0], 1e-6);

        // Token 1: key/query pairing gives sigmoid(1/sqrt(2)) as the second weight
        // for head 0 and the first weight for head 1.
        let second = attention
            .forward_step(&[0.0, 1.0, 1.0, 0.0], &[0.0, 1.0], &[3.0, 4.0], &mut cache)
            .unwrap();
        assert_eq!(cache.len(), 2);
        assert_close(&second, &[2.339_523, 3.339_523, 1.660_477, 2.660_477], 1e-5);

        // Buffer bounds and cache-shape mismatch.
        assert!(matches!(
            attention.forward_step(&[0.0; 3], &[0.0; 2], &[0.0; 2], &mut cache),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Attention::forward_step",
                expected: 4,
                actual: 3
            })
        ));
        let mut wrong_cache = KvCache::new(2, 2, 2).unwrap();
        assert!(matches!(
            attention.forward_step(&[0.0; 4], &[0.0; 2], &[0.0; 2], &mut wrong_cache),
            Err(ForwardError::InvalidArgument {
                operation: "Attention::forward_step",
                ..
            })
        ));

        assert!(matches!(
            Attention::new(0, 1, 2),
            Err(ForwardError::ZeroDimension {
                operation: "Attention::new",
                name: "num_heads"
            })
        ));
        assert!(matches!(
            Attention::new(2, 0, 2),
            Err(ForwardError::ZeroDimension {
                operation: "Attention::new",
                name: "num_kv_heads"
            })
        ));
        assert!(matches!(
            Attention::new(2, 1, 0),
            Err(ForwardError::ZeroDimension {
                operation: "Attention::new",
                name: "head_dim"
            })
        ));
        assert!(matches!(
            Attention::new(3, 2, 1),
            Err(ForwardError::InvalidArgument {
                operation: "Attention::new",
                ..
            })
        ));
        assert!(matches!(
            Attention::with_scale(1, 1, 1, 0.0),
            Err(ForwardError::InvalidArgument {
                operation: "Attention::with_scale",
                ..
            })
        ));
        assert!(matches!(
            Attention::with_scale(1, 1, 1, f32::NAN),
            Err(ForwardError::InvalidArgument {
                operation: "Attention::with_scale",
                ..
            })
        ));
    }

    #[test]
    fn attention_forward_sequence_matches_stepwise_decode() {
        let attention = Attention::new(1, 1, 2).unwrap();
        let query = [1.0, 0.0, 0.0, 1.0];
        let key = [1.0, 0.0, 0.0, 1.0];
        let value = [1.0, 2.0, 3.0, 4.0];

        let mut cache = KvCache::new(2, 1, 2).unwrap();
        let sequence = attention
            .forward(&query, &key, &value, 2, &mut cache)
            .unwrap();
        assert_eq!(sequence.len(), 4);
        assert_eq!(cache.len(), 2);
        assert_close(&sequence[..2], &[1.0, 2.0], 1e-6);
        assert_close(&sequence[2..], &[2.339_523, 3.339_523], 1e-5);

        // The same outputs come from explicit per-token decode calls.
        let mut step_cache = KvCache::new(2, 1, 2).unwrap();
        let mut stepwise = Vec::new();
        for token in 0..2 {
            stepwise.extend(
                attention
                    .forward_step(
                        &query[token * 2..(token + 1) * 2],
                        &key[token * 2..(token + 1) * 2],
                        &value[token * 2..(token + 1) * 2],
                        &mut step_cache,
                    )
                    .unwrap(),
            );
        }
        assert_close(&sequence, &stepwise, 1e-6);

        let mut short_cache = KvCache::new(2, 1, 2).unwrap();
        assert!(matches!(
            attention.forward(&query, &key, &value, 3, &mut short_cache),
            Err(ForwardError::BufferLengthMismatch {
                operation: "Attention::forward",
                expected: 6,
                actual: 4
            })
        ));
        let mut wrong_cache = KvCache::new(2, 2, 2).unwrap();
        assert!(matches!(
            attention.forward(&query, &key, &value, 2, &mut wrong_cache),
            Err(ForwardError::InvalidArgument {
                operation: "Attention::forward",
                ..
            })
        ));

        // Capacity exhaustion surfaces from the append inside decode.
        let mut tiny = KvCache::new(1, 1, 2).unwrap();
        assert!(matches!(
            attention.forward(&query, &key, &value, 2, &mut tiny),
            Err(ForwardError::CacheFull { capacity: 1 })
        ));
        assert_eq!(tiny.len(), 1);
    }

    #[test]
    fn linear_and_mlp_match_reference() {
        let weight = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let linear = Linear::new(weight, Some(vec![10.0, 20.0])).unwrap();
        assert_eq!(linear.in_features(), 2);
        assert_eq!(linear.out_features(), 2);
        assert_eq!(linear.bias(), Some(&[10.0, 20.0][..]));
        assert_close(&linear.forward(&[1.0, 1.0]).unwrap(), &[13.0, 27.0], 1e-6);

        let tokens = Matrix::from_rows(&[vec![1.0, 1.0], vec![2.0, 0.0]]).unwrap();
        let projected = linear.forward_matrix(&tokens).unwrap();
        assert_eq!(projected.shape(), (2, 2));
        assert_close(projected.as_slice(), &[13.0, 27.0, 12.0, 26.0], 1e-6);

        let without_bias = Linear::new(linear.weight().clone(), None).unwrap();
        assert_close(
            &without_bias.forward(&[1.0, 1.0]).unwrap(),
            &[3.0, 7.0],
            1e-6,
        );

        let up = Linear::new(Matrix::new(2, 2, vec![1.0, -1.0, 0.0, 2.0]).unwrap(), None).unwrap();
        let down = Linear::new(Matrix::new(2, 2, vec![1.0, 1.0, 2.0, 0.0]).unwrap(), None).unwrap();
        let mlp = Mlp::new(up, down, Activation::Relu).unwrap();
        assert_eq!(mlp.input_dim(), 2);
        assert_eq!(mlp.output_dim(), 2);
        assert_eq!(mlp.hidden_dim(), 2);
        assert_eq!(mlp.activation(), Activation::Relu);
        assert_close(&mlp.forward(&[2.0, -1.0]).unwrap(), &[3.0, 6.0], 1e-6);

        let mlp_tokens = Matrix::from_rows(&[vec![2.0, -1.0], vec![1.0, 1.0]]).unwrap();
        let mlp_out = mlp.forward_matrix(&mlp_tokens).unwrap();
        assert_eq!(mlp_out.shape(), (2, 2));
        assert_close(mlp_out.as_slice(), &[3.0, 6.0, 2.0, 0.0], 1e-6);

        assert!(matches!(
            Linear::new(Matrix::zeros(2, 2).unwrap(), Some(vec![0.0; 3])),
            Err(ForwardError::DimensionMismatch {
                operation: "Linear::new",
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            linear.forward(&[1.0]),
            Err(ForwardError::DimensionMismatch {
                operation: "Linear::forward",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            linear.forward_matrix(&Matrix::zeros(1, 3).unwrap()),
            Err(ForwardError::DimensionMismatch {
                operation: "Linear::forward_matrix",
                expected: 2,
                actual: 3
            })
        ));

        let up_again = Linear::new(Matrix::zeros(2, 2).unwrap(), None).unwrap();
        let bad_down = Linear::new(Matrix::zeros(3, 3).unwrap(), None).unwrap();
        assert!(matches!(
            Mlp::new(up_again, bad_down, Activation::Relu),
            Err(ForwardError::InvalidArgument {
                operation: "Mlp::new",
                ..
            })
        ));
    }

    #[test]
    fn gated_ffn_matches_swiglu_reference() {
        let gate = Linear::new(Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap(), None).unwrap();
        let up = Linear::new(Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 2.0]).unwrap(), None).unwrap();
        let down =
            Linear::new(Matrix::new(2, 2, vec![1.0, 1.0, 1.0, -1.0]).unwrap(), None).unwrap();
        let ffn = GatedFfn::new(gate, up, down, Activation::Silu).unwrap();
        assert_eq!(ffn.input_dim(), 2);
        assert_eq!(ffn.output_dim(), 2);
        assert_eq!(ffn.hidden_dim(), 2);
        assert_eq!(ffn.activation(), Activation::Silu);

        assert_close(
            &ffn.forward(&[1.0, -1.0]).unwrap(),
            &[2.0, 0.924_234_3],
            1e-5,
        );

        let tokens = Matrix::from_rows(&[vec![1.0, -1.0], vec![-1.0, 1.0]]).unwrap();
        let out = ffn.forward_matrix(&tokens).unwrap();
        assert_eq!(out.shape(), (2, 2));
        assert_close(out.as_slice(), &[2.0, 0.924_234_3, 2.0, -0.924_234_3], 1e-5);

        let bad_up = Linear::new(Matrix::zeros(2, 3).unwrap(), None).unwrap();
        let identity =
            Linear::new(Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap(), None).unwrap();
        let down =
            Linear::new(Matrix::new(2, 2, vec![1.0, 1.0, 1.0, -1.0]).unwrap(), None).unwrap();
        assert!(matches!(
            GatedFfn::new(identity.clone(), bad_up, down.clone(), Activation::Silu),
            Err(ForwardError::InvalidArgument {
                operation: "GatedFfn::new",
                ..
            })
        ));
        let wide = Linear::new(Matrix::zeros(3, 2).unwrap(), None).unwrap();
        assert!(matches!(
            GatedFfn::new(wide, identity.clone(), down, Activation::Silu),
            Err(ForwardError::InvalidArgument {
                operation: "GatedFfn::new",
                ..
            })
        ));
        let bad_down = Linear::new(Matrix::zeros(2, 3).unwrap(), None).unwrap();
        assert!(matches!(
            GatedFfn::new(identity.clone(), identity, bad_down, Activation::Silu),
            Err(ForwardError::InvalidArgument {
                operation: "GatedFfn::new",
                ..
            })
        ));
    }

    #[test]
    fn activations_match_reference_points() {
        assert_eq!(Activation::Relu.apply(-2.0), 0.0);
        assert_eq!(Activation::Relu.apply(3.0), 3.0);
        assert_close(&[Activation::Relu.apply(0.0)], &[0.0], 1e-6);
        assert_close(
            &[Activation::Silu.apply(1.0), Activation::Silu.apply(-1.0)],
            &[0.731_058_6, -0.268_941_4],
            1e-6,
        );
        assert_close(
            &[
                Activation::Gelu.apply(1.0),
                Activation::Gelu.apply(-1.0),
                Activation::Gelu.apply(0.5),
            ],
            &[0.841_192, -0.158_808_01, 0.345_714_02],
            1e-5,
        );
        assert_close(&[Activation::Gelu.apply(0.0)], &[0.0], 1e-6);
    }

    #[test]
    fn embedding_lookup_gathers_rows_and_checks_bounds() {
        let table = Matrix::from_rows(&[vec![0.0, 1.0], vec![2.0, 3.0], vec![4.0, 5.0]]).unwrap();
        assert_eq!(embedding_lookup(&table, 1).unwrap(), vec![2.0, 3.0]);
        assert!(matches!(
            embedding_lookup(&table, 3),
            Err(ForwardError::IndexOutOfBounds {
                operation: "embedding_lookup",
                index: 3,
                len: 3
            })
        ));

        let sequence = embedding_lookup_sequence(&table, &[2, 0, 2]).unwrap();
        assert_eq!(sequence.shape(), (3, 2));
        assert_eq!(sequence.as_slice(), &[4.0, 5.0, 0.0, 1.0, 4.0, 5.0][..]);
        assert!(matches!(
            embedding_lookup_sequence(&table, &[]),
            Err(ForwardError::EmptyInput {
                operation: "embedding_lookup_sequence"
            })
        ));
        assert!(matches!(
            embedding_lookup_sequence(&table, &[0, 9]),
            Err(ForwardError::IndexOutOfBounds {
                operation: "embedding_lookup_sequence",
                index: 9,
                len: 3
            })
        ));
    }

    #[test]
    fn moe_top_k_route_selects_ties_and_renormalizes() {
        let route = moe_top_k_route(&[0.5, 2.0, 1.5, -1.0], 2).unwrap();
        assert_eq!(route.experts, vec![1, 2]);
        assert_close(&route.weights, &[0.622_459_3, 0.377_540_7], 1e-6);
        assert_close(&[route.weights.iter().sum::<f32>()], &[1.0], 1e-6);

        // Equal logits break ties toward lower expert indices.
        let tie = moe_top_k_route(&[1.0, 3.0, 2.0, 3.0], 2).unwrap();
        assert_eq!(tie.experts, vec![1, 3]);
        assert_close(&tie.weights, &[0.5, 0.5], 1e-6);
        let all_equal = moe_top_k_route(&[5.0, 5.0, 5.0], 2).unwrap();
        assert_eq!(all_equal.experts, vec![0, 1]);

        let top_one = moe_top_k_route(&[0.5, 2.0, 1.5, -1.0], 1).unwrap();
        assert_eq!(top_one.experts, vec![1]);
        assert_close(&top_one.weights, &[1.0], 1e-6);

        let router = MoeRouter::new(4, 2).unwrap();
        assert_eq!(router.num_experts(), 4);
        assert_eq!(router.top_k(), 2);
        let typed = router.route(&[0.5, 2.0, 1.5, -1.0]).unwrap();
        assert_eq!(typed, route);
        assert!(matches!(
            router.route(&[0.0, 0.0]),
            Err(ForwardError::DimensionMismatch {
                operation: "MoeRouter::route",
                expected: 4,
                actual: 2
            })
        ));

        assert!(matches!(
            moe_top_k_route(&[], 1),
            Err(ForwardError::EmptyInput {
                operation: "moe_top_k_route"
            })
        ));
        assert!(matches!(
            moe_top_k_route(&[1.0, 2.0], 0),
            Err(ForwardError::InvalidArgument {
                operation: "moe_top_k_route",
                ..
            })
        ));
        assert!(matches!(
            moe_top_k_route(&[1.0, 2.0], 3),
            Err(ForwardError::InvalidArgument {
                operation: "moe_top_k_route",
                ..
            })
        ));
        assert!(matches!(
            moe_top_k_route(&[f32::NAN, 1.0], 1),
            Err(ForwardError::InvalidArgument {
                operation: "moe_top_k_route",
                ..
            })
        ));
        assert!(matches!(
            MoeRouter::new(0, 1),
            Err(ForwardError::ZeroDimension {
                operation: "MoeRouter::new",
                name: "num_experts"
            })
        ));
        assert!(matches!(
            MoeRouter::new(2, 0),
            Err(ForwardError::InvalidArgument {
                operation: "MoeRouter::new",
                ..
            })
        ));
        assert!(matches!(
            MoeRouter::new(2, 3),
            Err(ForwardError::InvalidArgument {
                operation: "MoeRouter::new",
                ..
            })
        ));
    }

    fn seeded_forward_values(seed: u64, len: usize) -> Vec<f32> {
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

    fn assert_close_with_tolerance(
        actual: &[f32],
        expected: &[f32],
        atol: f32,
        rtol: f32,
        what: &str,
    ) -> f32 {
        assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
        let mut max_diff = 0.0f32;
        for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual_value - expected_value).abs();
            max_diff = max_diff.max(diff);
            let tolerance = atol + rtol * expected_value.abs();
            assert!(
                actual_value.is_finite(),
                "{what}[{index}] produced non-finite output {actual_value}"
            );
            assert!(
                diff <= tolerance,
                "{what}[{index}]: metal={actual_value} cpu={expected_value} diff={diff:e} tolerance={tolerance:e} (atol={atol:e}, rtol={rtol:e})"
            );
        }
        max_diff
    }

    fn cpu_matvec_reference(matrix: &Matrix, vector: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(matrix.rows());
        for row in matrix.as_slice().chunks_exact(matrix.cols()) {
            let mut acc = 0.0f32;
            for (weight, input) in row.iter().zip(vector) {
                acc += weight * input;
            }
            out.push(acc);
        }
        out
    }

    fn cpu_matmul_reference(lhs: &Matrix, rhs: &Matrix) -> Vec<f32> {
        let (rows, inner) = lhs.shape();
        let cols = rhs.cols();
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            let left = &lhs.as_slice()[row * inner..(row + 1) * inner];
            for col in 0..cols {
                let mut acc = 0.0f32;
                for (k, &left_value) in left.iter().enumerate() {
                    acc += left_value * rhs.as_slice()[k * cols + col];
                }
                out[row * cols + col] = acc;
            }
        }
        out
    }

    fn cpu_softmax_reference(input: &[f32]) -> Vec<f32> {
        let max = input.iter().skip(1).fold(
            input[0],
            |max, &value| {
                if value > max {
                    value
                } else {
                    max
                }
            },
        );
        let mut out = Vec::with_capacity(input.len());
        let mut sum = 0.0f32;
        for &value in input {
            let exp = (value - max).exp();
            sum += exp;
            out.push(exp);
        }
        for value in &mut out {
            *value /= sum;
        }
        out
    }

    #[test]
    fn small_forward_ops_stay_on_cpu_and_keep_exact_results() {
        use crate::metal_backend::{
            forward_metal_stats, reset_forward_metal_state, set_metal_acceleration,
            MetalAcceleration,
        };
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);

        let lhs = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let rhs = Matrix::new(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let product = lhs.matmul(&rhs).unwrap();
        assert_eq!(product.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
        let vector = [0.5, -1.0, 2.0];
        assert_eq!(lhs.matvec(&vector).unwrap(), vec![4.5, 9.0]);
        let probabilities = softmax(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(probabilities, cpu_softmax_reference(&[1.0, 2.0, 3.0]));

        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 0, "small shapes must not dispatch Metal");
        assert_eq!(stats.cpu_small, 3);
        assert_eq!(stats.cpu_disabled, 0);
        assert_eq!(stats.cpu_unavailable, 0);
        assert_eq!(stats.cpu_fallback, 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn large_forward_ops_use_metal_and_match_cpu_within_tolerance() {
        use crate::metal_backend::{
            forward_metal_stats, last_forward_metal_error, metal_acceleration,
            reset_forward_metal_state, set_metal_acceleration, ForwardMetalStats,
            MetalAcceleration,
        };

        let lhs = Matrix::new(128, 64, seeded_forward_values(0x1001, 128 * 64)).unwrap();
        let rhs = Matrix::new(64, 128, seeded_forward_values(0x1002, 64 * 128)).unwrap();
        let matrix = Matrix::new(1024, 1024, seeded_forward_values(0x1003, 1024 * 1024)).unwrap();
        let vector = seeded_forward_values(0x1004, 1024);
        let input: Vec<f32> = seeded_forward_values(0x1005, 4096)
            .into_iter()
            .enumerate()
            .map(|(index, value)| value * 7.0 + (index % 13) as f32 * 3.0 - 18.0)
            .collect();

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let cpu_matmul = lhs.matmul(&rhs).unwrap();
        let cpu_matvec = matrix.matvec(&vector).unwrap();
        let cpu_softmax = softmax(&input).unwrap();
        assert_eq!(
            forward_metal_stats(),
            ForwardMetalStats {
                cpu_disabled: 3,
                ..ForwardMetalStats::default()
            }
        );

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(
            metal_acceleration(),
            MetalAcceleration::Auto,
            "unset BITINF_METAL for this Metal evidence test"
        );
        let metal_matmul = lhs.matmul(&rhs).unwrap();
        let metal_matvec = matrix.matvec(&vector).unwrap();
        let metal_softmax = softmax(&input).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(
            stats.metal,
            3,
            "expected three Metal dispatches, got {stats:?}; last error: {:?}",
            last_forward_metal_error()
        );
        assert_eq!(stats.cpu_fallback, 0);
        assert_eq!(stats.cpu_unavailable, 0);

        let matmul_diff = assert_close_with_tolerance(
            metal_matmul.as_slice(),
            cpu_matmul.as_slice(),
            1e-4,
            1e-4,
            "forward matmul 128x64x128",
        );
        let matvec_diff = assert_close_with_tolerance(
            &metal_matvec,
            &cpu_matvec,
            1e-4,
            1e-4,
            "forward matvec 1024x1024",
        );
        let softmax_diff = assert_close_with_tolerance(
            &metal_softmax,
            &cpu_softmax,
            1e-5,
            1e-4,
            "forward softmax 4096",
        );
        println!(
            "forward Metal stats={stats:?} matmul_max_abs_diff={matmul_diff:e} matvec_max_abs_diff={matvec_diff:e} softmax_max_abs_diff={softmax_diff:e}"
        );

        assert_eq!(
            lhs.matmul(&rhs).unwrap(),
            metal_matmul,
            "Metal matmul must be deterministic"
        );
        assert_eq!(
            matrix.matvec(&vector).unwrap(),
            metal_matvec,
            "Metal matvec must be deterministic"
        );
        assert_eq!(
            softmax(&input).unwrap(),
            metal_softmax,
            "Metal softmax must be deterministic"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cached_attention_uses_metal_for_large_history_and_matches_cpu() {
        use crate::metal_backend::{
            forward_metal_stats, last_forward_metal_error, reset_forward_metal_state,
            set_metal_acceleration, MetalAcceleration,
        };
        const HISTORY: usize = 2048;
        let attention = Attention::new(8, 2, 64).unwrap();
        let kv_width = 2 * 64;
        let query = seeded_forward_values(0x3001, 8 * 64);
        let probe_key = seeded_forward_values(0x3002, kv_width);
        let probe_value = seeded_forward_values(0x3003, kv_width);
        let mut history_keys = Vec::with_capacity(HISTORY * kv_width);
        let mut history_values = Vec::with_capacity(HISTORY * kv_width);
        for index in 0..HISTORY {
            history_keys.extend(seeded_forward_values(0x4000 + index as u64, kv_width));
            history_values.extend(seeded_forward_values(0x5000 + index as u64, kv_width));
        }
        let build_cache = || {
            let mut cache = KvCache::new(HISTORY + 1, 2, 64).unwrap();
            for index in 0..HISTORY {
                let start = index * kv_width;
                cache
                    .append(
                        &history_keys[start..start + kv_width],
                        &history_values[start..start + kv_width],
                    )
                    .unwrap();
            }
            cache
        };

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let mut cpu_cache = build_cache();
        let expected = attention
            .forward_step(&query, &probe_key, &probe_value, &mut cpu_cache)
            .unwrap();

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        let mut metal_cache = build_cache();
        let actual = attention
            .forward_step(&query, &probe_key, &probe_value, &mut metal_cache)
            .unwrap();
        let stats = forward_metal_stats();
        assert_eq!(
            stats.metal,
            1,
            "expected one Metal attention dispatch, got {stats:?}; last error: {:?}",
            last_forward_metal_error()
        );
        assert_eq!(stats.cpu_fallback, 0);
        let max_diff = assert_close_with_tolerance(
            &actual,
            &expected,
            1e-4,
            1e-4,
            "cached GQA attention decode history=2049",
        );
        println!(
            "forward cached attention stats={stats:?} max_abs_diff={max_diff:e} history={}",
            HISTORY + 1
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_rms_norm_and_layer_norm_match_cpu() {
        use crate::metal_backend::{
            forward_metal_stats, last_forward_metal_error, metal_acceleration,
            reset_forward_metal_state, set_metal_acceleration, MetalAcceleration,
        };
        for len in [1024usize, 4097] {
            let input = seeded_forward_values(0xf001 + len as u64, len);
            let weight: Vec<f32> = seeded_forward_values(0xf101 + len as u64, len)
                .into_iter()
                .map(|value| 1.0 + 0.25 * value)
                .collect();
            let bias = seeded_forward_values(0xf201 + len as u64, len);
            reset_forward_metal_state();
            set_metal_acceleration(MetalAcceleration::CpuOnly);
            let cpu_rms = rms_norm(&input, &weight, 1e-5).unwrap();
            let cpu_layer = layer_norm(&input, &weight, &bias, 1e-5).unwrap();
            reset_forward_metal_state();
            set_metal_acceleration(MetalAcceleration::Auto);
            assert_eq!(
                metal_acceleration(),
                MetalAcceleration::Auto,
                "unset BITINF_METAL for this Metal evidence test"
            );
            let metal_rms = rms_norm(&input, &weight, 1e-5).unwrap();
            let metal_layer = layer_norm(&input, &weight, &bias, 1e-5).unwrap();
            let stats = forward_metal_stats();
            assert_eq!(
                stats.metal,
                2,
                "stats: {stats:?}; last error: {:?}",
                last_forward_metal_error()
            );
            let rms_diff = assert_close_with_tolerance(
                &metal_rms,
                &cpu_rms,
                1e-4,
                1e-4,
                &format!("metal rms_norm len={len}"),
            );
            let layer_diff = assert_close_with_tolerance(
                &metal_layer,
                &cpu_layer,
                1e-4,
                1e-4,
                &format!("metal layer_norm len={len}"),
            );
            println!(
                "forward norms len={len}: stats={stats:?} rms_max_abs_diff={rms_diff:e} layer_norm_max_abs_diff={layer_diff:e}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_rope_matches_cpu_for_pairings_and_partial_rotary() {
        use crate::metal_backend::{
            forward_metal_stats, last_forward_metal_error, metal_acceleration,
            reset_forward_metal_state, set_metal_acceleration, MetalAcceleration,
        };
        let cases = [
            (
                RopePairing::HalfSplit,
                8usize,
                64usize,
                64usize,
                4usize,
                3usize,
            ),
            (RopePairing::Adjacent, 8, 64, 64, 4, 5),
            (RopePairing::HalfSplit, 16, 64, 32, 4, 7),
        ];
        for (case, (pairing, num_heads, head_dim, rotary_dim, seq_len, start)) in
            cases.into_iter().enumerate()
        {
            let rope = Rope::with_pairing(head_dim, rotary_dim, 10_000.0, pairing).unwrap();
            let input = seeded_forward_values(0xf300 + case as u64, seq_len * num_heads * head_dim);
            reset_forward_metal_state();
            set_metal_acceleration(MetalAcceleration::CpuOnly);
            let mut expected = input.clone();
            rope.apply_sequence(&mut expected, seq_len, num_heads, start)
                .unwrap();
            reset_forward_metal_state();
            set_metal_acceleration(MetalAcceleration::Auto);
            assert_eq!(
                metal_acceleration(),
                MetalAcceleration::Auto,
                "unset BITINF_METAL for this Metal evidence test"
            );
            let mut actual = input.clone();
            rope.apply_sequence(&mut actual, seq_len, num_heads, start)
                .unwrap();
            let stats = forward_metal_stats();
            assert_eq!(
                stats.metal,
                1,
                "stats: {stats:?}; last error: {:?}",
                last_forward_metal_error()
            );
            let diff = assert_close_with_tolerance(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("metal rope case {case}"),
            );
            println!(
                "forward rope case={case} pairing={pairing:?} heads={num_heads} head_dim={head_dim} rotary_dim={rotary_dim} seq_len={seq_len} stats={stats:?} max_abs_diff={diff:e}"
            );
        }

        // Single-token `apply_heads` with 64 heads * 16 pairs = 1024 pairs.
        let rope = Rope::new(32, 32, 10_000.0).unwrap();
        let input = seeded_forward_values(0xf400, 64 * 32);
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let mut expected = input.clone();
        rope.apply_heads(&mut expected, 64, 11).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(metal_acceleration(), MetalAcceleration::Auto);
        let mut actual = input.clone();
        rope.apply_heads(&mut actual, 64, 11).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        assert_close_with_tolerance(&actual, &expected, 1e-4, 1e-4, "metal rope apply_heads");
        println!("forward rope apply_heads stats={stats:?}");

        // Single-head `apply_head` with 2048/2 = 1024 pairs.
        let rope = Rope::new(2048, 2048, 10_000.0).unwrap();
        let input = seeded_forward_values(0xf401, 2048);
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let mut expected = input.clone();
        rope.apply_head(&mut expected, 13).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        let mut actual = input.clone();
        rope.apply_head(&mut actual, 13).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        assert_close_with_tolerance(&actual, &expected, 1e-4, 1e-4, "metal rope apply_head");
        println!("forward rope apply_head stats={stats:?}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_silu_mlp_and_gated_ffn_match_cpu() {
        use crate::metal_backend::{
            forward_metal_stats, last_forward_metal_error, metal_acceleration,
            reset_forward_metal_state, set_metal_acceleration, MetalAcceleration,
        };
        const HIDDEN: usize = 4096;
        const IN: usize = 4;
        const OUT: usize = 3;

        // Element-wise SiLU activation primitive.
        let input = seeded_forward_values(0xf500, HIDDEN);
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let mut expected = input.clone();
        Activation::Silu.apply_slice(&mut expected);
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(
            metal_acceleration(),
            MetalAcceleration::Auto,
            "unset BITINF_METAL for this Metal evidence test"
        );
        let mut actual = input.clone();
        Activation::Silu.apply_slice(&mut actual);
        let stats = forward_metal_stats();
        assert_eq!(
            stats.metal,
            1,
            "stats: {stats:?}; last error: {:?}",
            last_forward_metal_error()
        );
        let silu_diff =
            assert_close_with_tolerance(&actual, &expected, 1e-4, 1e-4, "metal silu slice");
        println!("forward silu len={HIDDEN}: stats={stats:?} max_abs_diff={silu_diff:e}");

        let scale = 0.05f32;
        let up_weight = Matrix::new(
            HIDDEN,
            IN,
            seeded_forward_values(0xf501, HIDDEN * IN)
                .into_iter()
                .map(|value| value * scale)
                .collect(),
        )
        .unwrap();
        let down_weight = Matrix::new(
            OUT,
            HIDDEN,
            seeded_forward_values(0xf502, OUT * HIDDEN)
                .into_iter()
                .map(|value| value * scale)
                .collect(),
        )
        .unwrap();
        let mlp = Mlp::new(
            Linear::new(up_weight, None).unwrap(),
            Linear::new(down_weight.clone(), None).unwrap(),
            Activation::Silu,
        )
        .unwrap();
        let x = seeded_forward_values(0xf503, IN);
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let expected_mlp = mlp.forward(&x).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(metal_acceleration(), MetalAcceleration::Auto);
        let actual_mlp = mlp.forward(&x).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        let mlp_diff = assert_close_with_tolerance(
            &actual_mlp,
            &expected_mlp,
            1e-4,
            1e-4,
            "metal mlp forward",
        );
        println!("forward mlp: stats={stats:?} max_abs_diff={mlp_diff:e}");

        let tokens = 2usize;
        let input_matrix =
            Matrix::new(tokens, IN, seeded_forward_values(0xf504, tokens * IN)).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let expected_matrix = mlp.forward_matrix(&input_matrix).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        let actual_matrix = mlp.forward_matrix(&input_matrix).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        assert_close_with_tolerance(
            actual_matrix.as_slice(),
            expected_matrix.as_slice(),
            1e-4,
            1e-4,
            "metal mlp forward_matrix",
        );
        println!("forward mlp matrix: stats={stats:?}");

        let gate_weight = Matrix::new(
            HIDDEN,
            IN,
            seeded_forward_values(0xf505, HIDDEN * IN)
                .into_iter()
                .map(|value| value * scale)
                .collect(),
        )
        .unwrap();
        let gated_up_weight = Matrix::new(
            HIDDEN,
            IN,
            seeded_forward_values(0xf506, HIDDEN * IN)
                .into_iter()
                .map(|value| value * scale)
                .collect(),
        )
        .unwrap();
        let gated = GatedFfn::new(
            Linear::new(gate_weight, None).unwrap(),
            Linear::new(gated_up_weight, None).unwrap(),
            Linear::new(down_weight, None).unwrap(),
            Activation::Silu,
        )
        .unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let expected_gated = gated.forward(&x).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        let actual_gated = gated.forward(&x).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        let gated_diff = assert_close_with_tolerance(
            &actual_gated,
            &expected_gated,
            1e-4,
            1e-4,
            "metal gated ffn forward",
        );
        println!("forward gated ffn: stats={stats:?} max_abs_diff={gated_diff:e}");

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let expected_gated_matrix = gated.forward_matrix(&input_matrix).unwrap();
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        let actual_gated_matrix = gated.forward_matrix(&input_matrix).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 1, "stats: {stats:?}");
        assert_close_with_tolerance(
            actual_gated_matrix.as_slice(),
            expected_gated_matrix.as_slice(),
            1e-4,
            1e-4,
            "metal gated ffn forward_matrix",
        );
        println!("forward gated ffn matrix: stats={stats:?}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn forcing_cpu_policy_falls_back_for_large_shapes_on_this_mac() {
        use crate::metal_backend::{
            forward_metal_stats, reset_forward_metal_state, set_metal_acceleration,
            MetalAcceleration,
        };

        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::CpuOnly);
        let lhs = Matrix::new(128, 64, seeded_forward_values(0x2001, 128 * 64)).unwrap();
        let rhs = Matrix::new(64, 128, seeded_forward_values(0x2002, 64 * 128)).unwrap();
        let matrix = Matrix::new(1024, 1024, seeded_forward_values(0x2003, 1024 * 1024)).unwrap();
        let vector = seeded_forward_values(0x2004, 1024);
        let input: Vec<f32> = seeded_forward_values(0x2005, 4096)
            .into_iter()
            .enumerate()
            .map(|(index, value)| value * 7.0 + (index % 13) as f32 * 3.0 - 18.0)
            .collect();

        let product = lhs.matmul(&rhs).unwrap();
        let matvec = matrix.matvec(&vector).unwrap();
        let probabilities = softmax(&input).unwrap();
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 0);
        assert_eq!(stats.cpu_small, 0);
        assert_eq!(stats.cpu_disabled, 3);
        assert_eq!(stats.cpu_unavailable, 0);
        assert_eq!(stats.cpu_fallback, 0);
        assert_eq!(
            product.as_slice(),
            cpu_matmul_reference(&lhs, &rhs).as_slice()
        );
        assert_eq!(matvec, cpu_matvec_reference(&matrix, &vector));
        assert_eq!(probabilities, cpu_softmax_reference(&input));
        println!("forced CPU fallback stats={stats:?}");
    }

    #[test]
    fn errors_display_and_preserve_tensor_source() {
        let mismatch = ForwardError::DimensionMismatch {
            operation: "op",
            expected: 3,
            actual: 2,
        };
        assert_eq!(mismatch.to_string(), "op: expected 3, got 2");
        let full = ForwardError::CacheFull { capacity: 4 };
        assert_eq!(full.to_string(), "KV cache is full (capacity 4 tokens)");
        let wrapped = ForwardError::from(TensorError::EmptyShape);
        assert!(matches!(
            wrapped,
            ForwardError::Tensor(TensorError::EmptyShape)
        ));
        assert!(wrapped.to_string().contains("shape"));
        assert!(std::error::Error::source(&wrapped).is_some());
        assert!(std::error::Error::source(&mismatch).is_none());
    }

    fn raw_q8_0_bytes(rows: usize) -> Vec<u8> {
        assert!(rows > 0);
        let mut bytes = Vec::with_capacity(rows * 34);
        for row in 0..rows {
            let scale_bits = if row % 2 == 0 { 0x3c00u16 } else { 0x3800u16 };
            bytes.extend_from_slice(&scale_bits.to_le_bytes());
            for index in 0..32 {
                let value = if row % 2 == 0 {
                    index as i8 - 16
                } else {
                    15 - index as i8
                };
                bytes.push(value as u8);
            }
        }
        bytes
    }

    fn raw_half_bytes(dtype: DType, rows: usize, cols: usize) -> Vec<u8> {
        assert!(rows > 0 && cols > 0);
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for index in 0..rows * cols {
            let bits: u16 = match index % 4 {
                0 => 0x3c00, // 1.0 (F16) or 0x3c00 = 0.0078125 (BF16; still finite)
                1 => 0xbc00, // -1.0 (F16) or -0.0078125 (BF16)
                2 => 0x4000, // 2.0 (F16) or 0.125 (BF16)
                _ => 0xc000, // -2.0 (F16) or -0.125 (BF16)
            };
            let bits = if dtype == DType::BF16 {
                match index % 4 {
                    0 => 0x3f80u16,
                    1 => 0xbf80u16,
                    2 => 0x4000u16,
                    _ => 0xc000u16,
                }
            } else {
                bits
            };
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn raw_linear_match_dense_forward_exactly_for_q8_0_f16_bf16() {
        let cases = [
            (DType::Q8_0, 3usize, 32usize, raw_q8_0_bytes(3)),
            (DType::F16, 3usize, 5usize, raw_half_bytes(DType::F16, 3, 5)),
            (
                DType::BF16,
                3usize,
                5usize,
                raw_half_bytes(DType::BF16, 3, 5),
            ),
        ];
        for (dtype, rows, cols, data) in cases {
            let dense_values = Tensor::new(dtype, [rows, cols], data.clone())
                .unwrap()
                .dequantize_to_f32()
                .unwrap()
                .into_vec();
            let bias: Vec<f32> = (0..rows).map(|index| index as f32 * 0.25 - 0.5).collect();
            let dense = Linear::new(
                Matrix::new(rows, cols, dense_values).unwrap(),
                Some(bias.clone()),
            )
            .unwrap();
            let raw = Linear::new_raw(dtype, rows, cols, data.clone(), Some(bias.clone())).unwrap();
            assert!(raw.is_raw());
            assert_eq!(raw.weight_dtype(), dtype);
            assert!(raw.dense_weight().is_none());
            assert_eq!(raw.out_features(), rows);
            assert_eq!(raw.in_features(), cols);
            assert!(matches!(raw.weight_storage(), LinearWeight::Raw { .. }));

            let input: Vec<f32> = (0..cols)
                .map(|index| (index as f32 - 3.0) * 0.125)
                .collect();
            assert_eq!(raw.forward(&input).unwrap(), dense.forward(&input).unwrap());
            let matrix_input = Matrix::new(
                2,
                cols,
                (0..2 * cols)
                    .map(|index| (index as f32 - 5.0) * 0.0625)
                    .collect(),
            )
            .unwrap();
            assert_eq!(
                raw.forward_matrix(&matrix_input).unwrap(),
                dense.forward_matrix(&matrix_input).unwrap()
            );
            assert_eq!(
                raw.to_dense_matrix().unwrap().as_slice(),
                dense.weight().as_slice()
            );

            // File-backed raw storage must produce the same row-wise forward.
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "bitinf_raw_linear_{}_{}_{}.bin",
                std::process::id(),
                stamp,
                dtype.name()
            ));
            std::fs::write(&path, &data).unwrap();
            let file_raw = Linear::new_raw_file(&path, 0, dtype, rows, cols, Some(bias)).unwrap();
            assert_eq!(
                file_raw.forward(&input).unwrap(),
                dense.forward(&input).unwrap()
            );
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn raw_embedding_table_rows_and_lookup_match_dense() {
        let cases = [
            (DType::Q8_0, 2usize, 32usize, raw_q8_0_bytes(2)),
            (DType::F16, 3usize, 5usize, raw_half_bytes(DType::F16, 3, 5)),
            (
                DType::BF16,
                3usize,
                5usize,
                raw_half_bytes(DType::BF16, 3, 5),
            ),
        ];
        for (dtype, rows, cols, data) in cases {
            let dense_values = Tensor::new(dtype, [rows, cols], data.clone())
                .unwrap()
                .dequantize_to_f32()
                .unwrap()
                .into_vec();
            let dense = EmbeddingTable::new(Matrix::new(rows, cols, dense_values).unwrap());
            let raw = EmbeddingTable::new_raw(dtype, rows, cols, data.clone()).unwrap();
            assert!(raw.is_raw());
            assert_eq!(raw.weight_dtype(), dtype);
            assert_eq!(raw.shape(), (rows, cols));
            assert!(raw.dense_matrix().is_none());

            for token in 0..rows {
                assert_eq!(raw.row(token).unwrap(), dense.row(token).unwrap());
            }
            let ids: Vec<usize> = (0..rows).map(|row| (row * 2) % rows).collect();
            assert_eq!(
                raw.lookup_sequence(&ids).unwrap(),
                dense.lookup_sequence(&ids).unwrap()
            );
            assert_eq!(
                raw.to_dense_matrix().unwrap(),
                dense.to_dense_matrix().unwrap()
            );
            let input: Vec<f32> = (0..cols).map(|index| (index as f32 - 2.0) * 0.25).collect();
            let raw_output = raw.to_linear(None).unwrap();
            let dense_output = dense.to_linear(None).unwrap();
            assert!(raw_output.is_raw());
            assert_eq!(raw_output.weight_dtype(), dtype);
            assert_eq!(
                raw_output.forward(&input).unwrap(),
                dense_output.forward(&input).unwrap()
            );
            assert!(matches!(
                raw.row(rows),
                Err(ForwardError::IndexOutOfBounds { .. })
            ));

            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "bitinf_raw_embedding_{}_{}_{}.bin",
                std::process::id(),
                stamp,
                dtype.name()
            ));
            std::fs::write(&path, &data).unwrap();
            let file_table = EmbeddingTable::new_raw_file(&path, 0, dtype, rows, cols).unwrap();
            for token in 0..rows {
                assert_eq!(file_table.row(token).unwrap(), dense.row(token).unwrap());
            }
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn canonical_packed_linear_and_embedding_decode_rows_match_dense() {
        let rows = 2usize;
        let cols = 8usize;
        let group = 4usize;
        let elements = rows * cols;
        let mut codes = vec![0u8; elements * 2 / 8];
        for index in 0..elements {
            let code = ((index * 3 + 1) % 4) as u8;
            let bit_offset = index * 2;
            codes[bit_offset / 8] |= code << (bit_offset % 8);
        }
        let scales = [1.0f32, 2.0, 0.5, 1.5];
        let offsets = [0.25f32, -0.5, 0.0, 1.0];
        let mut bytes = codes;
        for scale in scales {
            bytes.extend_from_slice(&scale.to_le_bytes());
        }
        for offset in offsets {
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let data = CanonicalPackedData::new(vec![rows, cols], 2, 0, group, 0, true, bytes).unwrap();
        let dense_values = data.decode_range(0, elements).unwrap();
        let dense =
            Linear::new(Matrix::new(rows, cols, dense_values.clone()).unwrap(), None).unwrap();
        let raw = Linear::new_canonical_packed(data.clone(), rows, cols, None).unwrap();
        assert!(raw.is_raw());
        assert_eq!(raw.out_features(), rows);
        assert_eq!(raw.in_features(), cols);
        assert!(matches!(
            raw.weight_storage(),
            LinearWeight::Raw {
                data: LinearRawData::CanonicalPacked { .. },
                ..
            }
        ));
        let input: Vec<f32> = (0..cols)
            .map(|index| (index as f32 - 3.0) * 0.125)
            .collect();
        assert_eq!(raw.forward(&input).unwrap(), dense.forward(&input).unwrap());
        assert_eq!(
            raw.to_dense_matrix().unwrap().as_slice(),
            dense.weight().as_slice()
        );

        let table = EmbeddingTable::new_canonical_packed(data, rows, cols).unwrap();
        assert!(table.is_raw());
        assert!(matches!(
            table.raw_table(),
            Some((_, _, _, LinearRawData::CanonicalPacked { .. }))
        ));
        assert_eq!(table.row(0).unwrap(), dense_values[..cols]);
        assert_eq!(table.row(1).unwrap(), dense_values[cols..]);
        let tied = table.to_linear(None).unwrap();
        assert!(tied.is_raw());
        assert_eq!(
            tied.forward(&input).unwrap(),
            dense.forward(&input).unwrap()
        );
        assert_eq!(
            table.to_dense_matrix().unwrap().as_slice(),
            dense.weight().as_slice()
        );
    }

    #[test]
    fn fused_quantized_block_dot_matches_dequantize_block() {
        let q8: Vec<u8> = {
            let mut block = vec![0u8; 34];
            block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for i in 0..32usize {
                block[2 + i] = ((i as i32 - 16) as i8) as u8;
            }
            block
        };
        let q2: Vec<u8> = {
            let mut block = vec![0u8; 18];
            block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
            for i in 0..16usize {
                block[2 + i] = ((i * 37 + 11) & 0xff) as u8;
            }
            block
        };
        let iq3: Vec<u8> = {
            let mut block = vec![0u8; 110];
            block[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for i in 2..110usize {
                block[i] = ((i * 29 + 7) & 0xff) as u8;
            }
            block
        };
        let iq2s: Vec<u8> = {
            let mut block = vec![0u8; 82];
            block[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for i in 2..82usize {
                block[i] = ((i * 17 + 5) & 0xff) as u8;
            }
            block
        };
        let iq3xxs: Vec<u8> = {
            let mut block = vec![0u8; 98];
            block[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for i in 2..98usize {
                block[i] = ((i * 23 + 9) & 0xff) as u8;
            }
            block
        };
        let iq4nl: Vec<u8> = {
            let mut block = vec![0u8; 18];
            block[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for i in 2..18usize {
                block[i] = ((i * 31 + 3) & 0xff) as u8;
            }
            block
        };
        let iq4xs: Vec<u8> = {
            let mut block = vec![0u8; 136];
            block[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for i in 2..136usize {
                block[i] = ((i * 37 + 11) & 0xff) as u8;
            }
            block
        };
        for (dtype, block) in [
            (DType::Q8_0, q8.as_slice()),
            (DType::Q2_0, q2.as_slice()),
            (DType::IQ3_S, iq3.as_slice()),
            (DType::IQ2_S, iq2s.as_slice()),
            (DType::IQ3_XXS, iq3xxs.as_slice()),
            (DType::IQ4_NL, iq4nl.as_slice()),
            (DType::IQ4_XS, iq4xs.as_slice()),
        ] {
            let cols = dtype.block_elements();
            let input: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013) - 0.7).collect();
            let fused =
                crate::forward::fused_raw_matvec_bytes(dtype, 1, cols, block, &input, None, "test")
                    .expect("fused matvec");
            let mut dense = vec![0.0f32; cols];
            crate::tensors::dequantize_block(dtype, block, &mut dense).expect("dequant");
            let expected: f32 = dense.iter().zip(&input).map(|(a, b)| a * b).sum();
            let tolerance = if matches!(
                dtype,
                DType::IQ3_S | DType::IQ2_S | DType::IQ3_XXS | DType::IQ4_XS
            ) {
                2.0e-2
            } else {
                1.0e-4
            };
            assert!(
                (fused[0] - expected).abs() <= tolerance,
                "{:?}: {} vs {}",
                dtype,
                fused[0],
                expected
            );
        }
    }

    fn seeded_gpu_matrix(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                (unit - 0.5) * 0.2
            })
            .collect()
    }

    /// The fused multi-matrix GEMV must be bit-identical to the individual
    /// GPU dense projections it replaces (same per-row kernel math), including
    /// host-side biases. Skips when no CUDA device/launcher is available.
    #[test]
    fn gpu_dense_group_matches_individual_forward_when_cuda_available() {
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return;
        };
        if !backend
            .lock()
            .map(|gpu| gpu.is_accelerated())
            .unwrap_or(false)
        {
            return;
        }
        let rows = 320usize;
        let cols = 1024usize;
        let make = |seed: u64, bias: Option<f32>| {
            let matrix = Matrix::new(rows, cols, seeded_gpu_matrix(seed, rows * cols)).unwrap();
            let bias = bias.map(|value| vec![value; rows]);
            Linear::new(matrix, bias).unwrap()
        };
        let a = make(0x11, Some(0.01));
        let b = make(0x22, None);
        let c = make(0x33, Some(-0.02));
        let d = make(0x44, Some(0.03));
        let input = seeded_gpu_matrix(0x55, cols);
        let reference: Vec<Vec<f32>> = [&a, &b, &c, &d]
            .iter()
            .map(|linear| linear.forward(&input).unwrap())
            .collect();
        let assert_bitwise = |actual: &[Vec<f32>], expected: &[Vec<f32>]| {
            assert_eq!(actual.len(), expected.len());
            for (row_index, (actual_row, expected_row)) in
                actual.iter().zip(expected.iter()).enumerate()
            {
                assert_eq!(actual_row.len(), expected_row.len());
                for (index, (left, right)) in actual_row.iter().zip(expected_row).enumerate() {
                    assert_eq!(
                        left.to_bits(),
                        right.to_bits(),
                        "row {row_index} element {index}: {left} vs {right}"
                    );
                }
            }
        };
        let triple = a
            .gpu_forward_dense_group(&[&b, &c], &input)
            .expect("fused triple GEMV");
        assert_bitwise(&triple, &reference[..3]);
        let quad = a
            .gpu_forward_dense_group(&[&b, &c, &d], &input)
            .expect("fused quad GEMV");
        assert_bitwise(&quad, &reference[..4]);
        let pair = a
            .gpu_forward_dense_pair(&b, &input)
            .expect("fused pair GEMV");
        assert_bitwise(&[pair.0, pair.1], &reference[..2]);
    }

    #[test]
    fn gpu_dense_group_declines_matrices_below_threshold() {
        let a = Linear::new(Matrix::new(2, 3, vec![0.5; 6]).unwrap(), None).unwrap();
        let b = Linear::new(Matrix::new(2, 3, vec![-0.25; 6]).unwrap(), None).unwrap();
        let input = [1.0f32, 2.0, 3.0];
        assert!(a.gpu_forward_dense_group(&[&b], &input).is_none());
        assert!(a.gpu_forward_dense_pair(&b, &input).is_none());
    }
}
