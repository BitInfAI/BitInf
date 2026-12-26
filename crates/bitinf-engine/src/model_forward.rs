//! Dense transformer forward adapter over a loaded GGUF [`Model`].
//!
//! # Supported model layouts
//!
//! This slice connects [`crate::model::Model`] / [`crate::model::ModelArchitecture`]
//! with the scalar kernels in [`crate::forward`]. It supports dense text trunks
//! whose `general.architecture` is one of [`SUPPORTED_ARCHITECTURES`] (`llama`,
//! `qwen`, `qwen2`, `qwen3`) and whose weights use the standard GGUF names:
//!
//! * `token_embd.weight` — `[vocab, hidden]` embedding table.
//! * `blk.{i}.attn_norm.weight` — per-layer pre-attention RMSNorm.
//! * `blk.{i}.attn_q.weight`, `attn_k.weight`, `attn_v.weight`,
//!   `attn_output.weight` — `[out, in]` projections (`q` is
//!   `[num_heads * head_dim, hidden]`, `k`/`v` are
//!   `[num_kv_heads * head_dim, hidden]`, and `o` is
//!   `[hidden, num_heads * head_dim]`).
//! * Optional `attn_q.bias`, `attn_k.bias`, `attn_v.bias`, `attn_output.bias`
//!   vectors (for example Qwen2), plus optional `.bias` vectors on every other
//!   linear weight (`ffn_*`, `output`).
//! * Optional `blk.{i}.attn_q_norm.weight` / `attn_k_norm.weight` —
//!   per-head RMSNorm weights of length `head_dim`, applied after the q/k
//!   projections (Qwen3) and before RoPE.
//! * `blk.{i}.ffn_norm.weight` — per-layer pre-feed-forward RMSNorm.
//! * `blk.{i}.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` — gated
//!   SiLU FFN (`down(silu(gate(x)) * up(x))`). If `ffn_gate.weight` is absent,
//!   the adapter falls back to a two-layer SiLU MLP (`down(silu(up(x)))`),
//!   still requiring `ffn_up.weight` and `ffn_down.weight`.
//! * `output_norm.weight` — final RMSNorm.
//! * `output.weight` — `[vocab, hidden]` output head. When absent, the
//!   embedding table is reused as the output head (tied embeddings).
//!
//! Attention uses contiguous GQA head grouping (query head `h` reads KV head
//! `h / (num_heads / num_kv_heads)`), RoPE over `rope_dimension_count` (or
//! `head_dim` when absent), and a dense per-layer [`KvCache`]. RoPE pairing
//! follows the family convention used by llama.cpp and the GGUF weight layout:
//! `llama` uses the NORM/adjacent-pair rotation, while `qwen`, `qwen2` and
//! `qwen3` use NEOX/half-split rotation. Each layer does pre-norm attention plus
//! residual, then pre-norm FFN plus residual, matching the standard Llama/Qwen
//! block.
//!
//! Split GGUFs are handled by [`Model`], which merges selected shards into one
//! tensor map before this adapter runs. A loaded `mmproj` projector attached to
//! the [`Model`] is ignored by this text-only adapter; vision/projector inputs
//! are outside this slice, and a projector-role model is rejected.
//!
//! # Quantization and numeric type
//!
//! Linear projection weights use [`WeightMatrix`]: Q4_0, Q4_1, Q4_K, Q6_K, and
//! Q8_0 payloads are copied raw as GGML blocks into a [`QuantizedMatrix`] and
//! dequantized on demand by [`QuantizedMatrix::gemv`] / [`QuantizedMatrix::gemm`]
//! (Metal fused dequantize+GEMV/GEMM with a scalar CPU fallback). Other dtypes
//! supported by `crate::tensors::Tensor::dequantize_to_f32` are dequantized once
//! at construction into an F32 [`Matrix`]. The embedding table, RMSNorm weights,
//! and optional projection biases remain F32. Quantized matrices are converted
//! to F32 only for explicit parity checks ([`WeightMatrix::to_f32_matrix`]) or
//! dense fallback use. `forward_token` uses single-token GEMV; `prefill` for
//! models with quantized projections uses a batched layer-wise pass whose
//! projections call `WeightMatrix::forward_matrix` (multi-token quantized GEMM),
//! while attention still appends K/V token-by-token. There are no quantized KV
//! caches, bias/activation fusion, cross-request batching, memory-mapped
//! weights, or activation quantization. Quantized projection columns must be a
//! positive multiple of the dtype block size (32 for Q4_0/Q4_1/Q8_0, 256 for
//! Q4_K/Q6_K); other shapes are rejected at load.
//!
//! # Positions, KV cache, and prefill
//!
//! [`ModelForward::forward_token`] requires `start_pos` to equal the current
//! cache length (initially 0 after construction or [`ModelForward::reset_cache`]).
//! On success it advances the position by one. On an error after K/V append it
//! rolls every layer cache back to the previous position, so a failed token
//! does not leave partial state. [`ModelForward::prefill`] validates the whole
//! prompt first and returns the logits of the final prompt token; it is atomic
//! on failure. Dense models keep the sequential token-by-token path. Models
//! with quantized projections use a batched layer-wise path: each layer projects
//! all prompt token rows through multi-token GEMM, while attention appends K/V
//! and attends in token order so cache and position semantics are unchanged.
//!
//! # Unsupported features and known gaps
//!
//! Mixture-of-experts layers (`expert_count`/`expert_used_count`), MTP/next-N
//! heads (`nextn_predict_layers`), hybrid/partial-attention layouts
//! (`full_attention_interval != 1`), sliding-window attention, logit
//! soft-capping, non-causal attention, compressed/indexed attention metadata,
//! per-layer embeddings, custom attention scales, and non-default RoPE scaling
//! metadata (`rope.scaling.*` other than `type="none"`/`factor=1.0`, or
//! `rope.freq_scale != 1.0`) are rejected with typed errors. Dense-only variants that use a different math
//! path (for example embedding scaling, attention output gating, QK-norm with a
//! different per-head layout, or architectures beyond the supported list) are
//! not implemented. Unknown/extra tensors in the trunk are rejected instead of
//! being silently ignored. There is no cross-request batching, parallel
//! attention prefill, sampling, chat templating, tokenizer, speculative
//! decoding, LoRA/adapter loading, or multimodal encoder. Memory use is the sum
//! of all dense F32 weights, raw quantized projection copies, and dense
//! per-layer K/V caches; long contexts and large vocabularies are not optimized.

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;

use crate::forward::{
    embedding_lookup, Activation, Attention, ForwardError, KvCache, Matrix, RmsNorm, Rope,
    RopePairing,
};
use crate::metal_quant::{QuantError, QuantizedMatrix, SUPPORTED_DTYPES};
use crate::model::{Model, ModelArchitecture, ModelConfig, ModelError, ModelRole};
use crate::tensors::{DType, Tensor, TensorError};

/// `general.architecture` identifiers accepted by this dense adapter.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &["llama", "qwen", "qwen2", "qwen3"];

/// Typed model-forward loading or execution error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelForwardError {
    /// Opening a model through [`ModelForward::open`] failed.
    Model(ModelError),
    /// The model architecture is not one of [`SUPPORTED_ARCHITECTURES`].
    UnsupportedArchitecture { architecture: String },
    /// A detected model feature is outside the dense transformer adapter.
    UnsupportedFeature { feature: String },
    /// A required tensor is absent from the loaded model.
    MissingTensor { name: String },
    /// A required tensor has the wrong rank or expected shape.
    InvalidTensor { name: String, message: String },
    /// A tensor's payload could not be dequantized to F32.
    Tensor { name: String, source: TensorError },
    /// Required architecture metadata is absent.
    MissingMetadata { key: String },
    /// Architecture metadata has an invalid or unsupported value.
    InvalidMetadata { key: String, message: String },
    /// The model contains a tensor this adapter does not consume.
    UnsupportedTensor { name: String },
    /// A token id is outside the vocabulary.
    TokenOutOfRange { token_id: usize, vocab_size: usize },
    /// `start_pos` is not the next KV-cache position.
    PositionMismatch { expected: usize, actual: usize },
    /// A position or prompt would exceed the configured context length.
    ContextLengthExceeded {
        position: usize,
        context_length: usize,
    },
    /// Prefill was called with no prompt tokens.
    EmptyPrompt,
    /// Internal cache/model state is inconsistent.
    InvalidState { message: String },
    /// A [`crate::forward`] primitive returned an error.
    Forward(ForwardError),
}

impl fmt::Display for ModelForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(f, "model loader error: {error}"),
            Self::UnsupportedArchitecture { architecture } => write!(
                f,
                "unsupported model architecture {architecture:?}; dense forward supports {SUPPORTED_ARCHITECTURES:?}"
            ),
            Self::UnsupportedFeature { feature } => {
                write!(f, "unsupported model feature: {feature}")
            }
            Self::MissingTensor { name } => {
                write!(f, "required tensor {name:?} is not present in the model")
            }
            Self::InvalidTensor { name, message } => {
                write!(f, "invalid tensor {name:?}: {message}")
            }
            Self::Tensor { name, source } => {
                write!(f, "failed to read tensor {name:?}: {source}")
            }
            Self::MissingMetadata { key } => {
                write!(f, "missing required model metadata {key:?}")
            }
            Self::InvalidMetadata { key, message } => {
                write!(f, "invalid model metadata {key:?}: {message}")
            }
            Self::UnsupportedTensor { name } => write!(
                f,
                "tensor {name:?} is not supported by the dense forward adapter"
            ),
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token id {token_id} is outside the vocabulary of {vocab_size} tokens"
            ),
            Self::PositionMismatch { expected, actual } => write!(
                f,
                "start position {actual} does not match the next KV-cache position {expected}"
            ),
            Self::ContextLengthExceeded {
                position,
                context_length,
            } => write!(
                f,
                "position {position} exceeds the context length of {context_length} tokens"
            ),
            Self::EmptyPrompt => write!(f, "the prompt must contain at least one token"),
            Self::InvalidState { message } => write!(f, "invalid forward state: {message}"),
            Self::Forward(error) => write!(f, "forward primitive failed: {error}"),
        }
    }
}

impl std::error::Error for ModelForwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            Self::Tensor { source, .. } => Some(source),
            Self::Forward(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ModelError> for ModelForwardError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<ForwardError> for ModelForwardError {
    fn from(error: ForwardError) -> Self {
        Self::Forward(error)
    }
}

/// Validated geometry and RoPE/norm parameters used by [`ModelForward`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelForwardConfig {
    /// `general.architecture` from the loaded model.
    pub architecture: String,
    /// Vocabulary size (embedding and output rows).
    pub vocab_size: usize,
    /// Residual/stream width.
    pub hidden_size: usize,
    /// Number of transformer blocks executed.
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value heads (GQA/MQA when smaller than `num_heads`).
    pub num_kv_heads: usize,
    /// Width of each attention head (shared by Q, K, and V).
    pub head_dim: usize,
    /// Feed-forward hidden width.
    pub intermediate_size: usize,
    /// Maximum number of cached positions.
    pub context_length: usize,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Rotated elements per head.
    pub rope_dim: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// Whether `output.weight` was absent and the embedding table is the head.
    pub tie_word_embeddings: bool,
    /// Whether any layer loaded an optional q and/or k per-head RMSNorm.
    pub has_qk_norm: bool,
}

/// Weight storage for one linear projection.
///
/// Dense and unsupported-dtype weights are dequantized eagerly into an F32
/// [`Matrix`] (the existing behavior). Supported quantized weights (Q4_0, Q4_1,
/// Q4_K, Q6_K, Q8_0) stay as raw GGML blocks in a [`QuantizedMatrix`]; their
/// dequantization is deferred to [`WeightMatrix::gemv`] (Metal fused
/// dequantize+GEMV with CPU fallback) or to the explicit
/// [`WeightMatrix::to_f32_matrix`] parity conversion.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightMatrix {
    /// Dequantized/plain F32 row-major weight matrix.
    Dense(Matrix),
    /// Raw GGML block bytes for a supported quantized dtype.
    Quantized(QuantizedMatrix),
}

impl WeightMatrix {
    /// Convert a rank-2 tensor into a dense F32 matrix or raw quantized matrix.
    ///
    /// The quantized path copies the existing raw block bytes without
    /// dequantizing them.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self, ForwardError> {
        if SUPPORTED_DTYPES.contains(&tensor.dtype()) {
            QuantizedMatrix::from_tensor(tensor)
                .map(Self::Quantized)
                .map_err(quant_error_to_forward)
        } else {
            Matrix::from_tensor(tensor).map(Self::Dense)
        }
    }

    /// Number of output rows.
    pub fn rows(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.rows(),
            Self::Quantized(matrix) => matrix.rows(),
        }
    }

    /// Number of input columns.
    pub fn cols(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.cols(),
            Self::Quantized(matrix) => matrix.cols(),
        }
    }

    /// Stored dtype (`F32` for the dense variant).
    pub fn dtype(&self) -> DType {
        match self {
            Self::Dense(_) => DType::F32,
            Self::Quantized(matrix) => matrix.dtype(),
        }
    }

    /// Whether this weight is backed by raw quantized blocks.
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized(_))
    }

    /// Borrow the dense matrix, when this is the dense variant.
    pub fn as_dense(&self) -> Option<&Matrix> {
        match self {
            Self::Dense(matrix) => Some(matrix),
            Self::Quantized(_) => None,
        }
    }

    /// Borrow the quantized matrix, when this is the quantized variant.
    pub fn as_quantized(&self) -> Option<&QuantizedMatrix> {
        match self {
            Self::Dense(_) => None,
            Self::Quantized(matrix) => Some(matrix),
        }
    }

    /// Dequantize to an F32 [`Matrix`] for parity checks or fallback callers.
    pub fn to_f32_matrix(&self) -> Result<Matrix, ForwardError> {
        match self {
            Self::Dense(matrix) => Ok(matrix.clone()),
            Self::Quantized(matrix) => {
                let tensor = matrix.dequantize_tensor().map_err(quant_error_to_forward)?;
                Matrix::from_tensor(&tensor)
            }
        }
    }

    /// Matrix-vector product using the best available path.
    ///
    /// The dense variant uses [`Matrix::matvec`]; the quantized variant uses
    /// [`QuantizedMatrix::gemv`] (Metal fused GEMV with CPU fallback).
    pub fn gemv(&self, vector: &[f32]) -> Result<Vec<f32>, ForwardError> {
        match self {
            Self::Dense(matrix) => matrix.matvec(vector),
            Self::Quantized(matrix) => matrix.gemv(vector).map_err(quant_error_to_forward),
        }
    }

    /// Linear projection `weight * input (+ bias)`.
    pub fn forward(&self, input: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>, ForwardError> {
        let mut output = self.gemv(input)?;
        if let Some(bias) = bias {
            if bias.len() != output.len() {
                return Err(ForwardError::DimensionMismatch {
                    operation: "WeightMatrix::forward",
                    expected: output.len(),
                    actual: bias.len(),
                });
            }
            for (value, &bias_value) in output.iter_mut().zip(bias) {
                *value += bias_value;
            }
        }
        Ok(output)
    }

    /// Apply to every row (token) of a `[tokens, in_features]` matrix.
    pub fn forward_matrix(
        &self,
        input: &Matrix,
        bias: Option<&[f32]>,
    ) -> Result<Matrix, ForwardError> {
        if input.cols() != self.cols() {
            return Err(ForwardError::DimensionMismatch {
                operation: "WeightMatrix::forward_matrix",
                expected: self.cols(),
                actual: input.cols(),
            });
        }
        match self {
            Self::Dense(_) => {
                let output_len =
                    input
                        .rows()
                        .checked_mul(self.rows())
                        .ok_or(ForwardError::ShapeOverflow {
                            operation: "WeightMatrix::forward_matrix",
                        })?;
                let mut output = Vec::with_capacity(output_len);
                for row in input.as_slice().chunks_exact(input.cols()) {
                    output.extend(self.forward(row, bias)?);
                }
                Matrix::new(input.rows(), self.rows(), output)
            }
            Self::Quantized(matrix) => {
                let mut output = matrix
                    .forward_matrix(input)
                    .map_err(quant_error_to_forward)?;
                if let Some(bias) = bias {
                    if bias.len() != output.rows() {
                        return Err(ForwardError::DimensionMismatch {
                            operation: "WeightMatrix::forward_matrix",
                            expected: output.rows(),
                            actual: bias.len(),
                        });
                    }
                    for row in 0..output.rows() {
                        for (value, &bias_value) in output.row_mut(row)?.iter_mut().zip(bias) {
                            *value += bias_value;
                        }
                    }
                }
                Ok(output)
            }
        }
    }
}

/// A linear projection backed by [`WeightMatrix`] plus an optional F32 bias.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightLinear {
    weight: WeightMatrix,
    bias: Option<Vec<f32>>,
}

impl WeightLinear {
    /// Build a projection, validating the optional bias length.
    pub fn new(weight: WeightMatrix, bias: Option<Vec<f32>>) -> Result<Self, ForwardError> {
        if let Some(bias) = &bias {
            if bias.len() != weight.rows() {
                return Err(ForwardError::DimensionMismatch {
                    operation: "WeightLinear::new",
                    expected: weight.rows(),
                    actual: bias.len(),
                });
            }
        }
        Ok(Self { weight, bias })
    }

    /// Underlying weight storage.
    pub fn weight(&self) -> &WeightMatrix {
        &self.weight
    }

    /// Optional output bias.
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Whether this projection uses raw quantized weights.
    pub fn is_quantized(&self) -> bool {
        self.weight.is_quantized()
    }

    /// Input feature count.
    pub fn in_features(&self) -> usize {
        self.weight.cols()
    }

    /// Output feature count.
    pub fn out_features(&self) -> usize {
        self.weight.rows()
    }

    /// Apply to one input vector.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        if input.len() != self.in_features() {
            return Err(ForwardError::DimensionMismatch {
                operation: "WeightLinear::forward",
                expected: self.in_features(),
                actual: input.len(),
            });
        }
        self.weight.forward(input, self.bias.as_deref())
    }

    /// Apply to every row (token) of a `[tokens, in_features]` matrix.
    pub fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        if input.cols() != self.in_features() {
            return Err(ForwardError::DimensionMismatch {
                operation: "WeightLinear::forward_matrix",
                expected: self.in_features(),
                actual: input.cols(),
            });
        }
        self.weight.forward_matrix(input, self.bias.as_deref())
    }
}

fn quant_error_to_forward(error: QuantError) -> ForwardError {
    match error {
        QuantError::Tensor(source) => ForwardError::Tensor(source),
        QuantError::UnsupportedDType { dtype } => ForwardError::InvalidArgument {
            operation: "WeightMatrix",
            message: format!("unsupported quantized dtype `{}`", dtype.name()),
        },
        QuantError::Shape { operation, detail } => ForwardError::InvalidArgument {
            operation: "WeightMatrix",
            message: format!("{operation}: {detail}"),
        },
        QuantError::DimensionMismatch {
            operation,
            expected,
            actual,
        } => ForwardError::DimensionMismatch {
            operation: if operation == "QuantizedMatrix::gemv" {
                "WeightMatrix::gemv"
            } else {
                "WeightMatrix"
            },
            expected,
            actual,
        },
    }
}

#[derive(Debug, Clone, PartialEq)]
enum FeedForward {
    Gated {
        gate: WeightLinear,
        up: WeightLinear,
        down: WeightLinear,
        activation: Activation,
    },
    Plain {
        up: WeightLinear,
        down: WeightLinear,
        activation: Activation,
    },
}

impl FeedForward {
    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ForwardError> {
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let gate_values = gate.forward(input)?;
                let up_values = up.forward(input)?;
                let hidden: Vec<f32> = gate_values
                    .iter()
                    .zip(up_values)
                    .map(|(&gate_value, up_value)| activation.apply(gate_value) * up_value)
                    .collect();
                down.forward(&hidden)
            }
            Self::Plain {
                up,
                down,
                activation,
            } => {
                let up_values = up.forward(input)?;
                let hidden: Vec<f32> = up_values
                    .into_iter()
                    .map(|value| activation.apply(value))
                    .collect();
                down.forward(&hidden)
            }
        }
    }

    fn forward_matrix(&self, input: &Matrix) -> Result<Matrix, ForwardError> {
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let gate_values = gate.forward_matrix(input)?;
                let up_values = up.forward_matrix(input)?;
                let hidden: Vec<f32> = gate_values
                    .as_slice()
                    .iter()
                    .zip(up_values.as_slice())
                    .map(|(&gate_value, &up_value)| activation.apply(gate_value) * up_value)
                    .collect();
                let hidden_matrix = Matrix::new(input.rows(), gate_values.cols(), hidden)?;
                down.forward_matrix(&hidden_matrix)
            }
            Self::Plain {
                up,
                down,
                activation,
            } => {
                let up_values = up.forward_matrix(input)?;
                let hidden: Vec<f32> = up_values
                    .as_slice()
                    .iter()
                    .map(|&value| activation.apply(value))
                    .collect();
                let hidden_matrix = Matrix::new(input.rows(), up_values.cols(), hidden)?;
                down.forward_matrix(&hidden_matrix)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct TransformerLayer {
    attn_norm: RmsNorm,
    q_proj: WeightLinear,
    k_proj: WeightLinear,
    v_proj: WeightLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    o_proj: WeightLinear,
    ffn_norm: RmsNorm,
    ffn: FeedForward,
}

#[derive(Debug, Clone, Copy)]
struct ModelDims {
    hidden_size: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate_size: usize,
    rms_eps: f32,
}

/// A loaded dense transformer with F32 weights, per-layer KV caches, and a
/// next-position cursor.
///
/// Construct with [`ModelForward::from_model`] (or [`ModelForward::open`]).
/// `forward_token`/`prefill` append K/V state; call [`ModelForward::reset_cache`]
/// to start a new sequence at position 0.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelForward {
    config: ModelForwardConfig,
    embedding: Matrix,
    layers: Vec<TransformerLayer>,
    output_norm: RmsNorm,
    output: WeightLinear,
    rope: Rope,
    attention: Attention,
    caches: Vec<KvCache>,
    position: usize,
}

impl ModelForward {
    /// Open a GGUF path with default [`ModelConfig`] options and build the
    /// dense adapter. Split shards are resolved by [`Model::open`]. The default
    /// loader budget is 1 GiB of packed payload bytes; larger models need a
    /// custom [`ModelConfig`] passed to [`Model::open`] + [`ModelForward::from_model`].
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, ModelForwardError> {
        let model = Model::open(ModelConfig::new(path))?;
        Self::from_model(&model)
    }

    /// Load all dense transformer weights from a loaded [`Model`] and prepare
    /// empty per-layer KV caches.
    ///
    /// A loaded `mmproj` projector on `model` is ignored. Weights are
    /// dequantized to `f32`; every required tensor is shape-checked, and any
    /// trunk tensor that this adapter does not recognize is reported as
    /// [`ModelForwardError::UnsupportedTensor`].
    pub fn from_model(model: &Model) -> Result<Self, ModelForwardError> {
        if model.role() == ModelRole::Projector {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: "mmproj/projector model is not a text transformer trunk".to_string(),
            });
        }

        let architecture = model.architecture();
        let architecture_name = architecture.architecture.as_str();
        if !SUPPORTED_ARCHITECTURES.contains(&architecture_name) {
            return Err(ModelForwardError::UnsupportedArchitecture {
                architecture: architecture_name.to_string(),
            });
        }
        reject_unsupported_features(model, architecture)?;

        let prefix = format!("{architecture_name}.");
        let hidden_size = required_dimension(
            architecture.embedding_length,
            &format!("{prefix}embedding_length"),
        )?;
        let num_layers =
            required_dimension(architecture.block_count, &format!("{prefix}block_count"))?;
        let num_heads = required_dimension(
            architecture.head_count,
            &format!("{prefix}attention.head_count"),
        )?;
        let num_kv_heads = match architecture.head_count_kv {
            Some(value) => dimension_from_u64(value, &format!("{prefix}attention.head_count_kv"))?,
            None => num_heads,
        };
        if num_kv_heads > num_heads || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(invalid_metadata(
                &format!("{prefix}attention.head_count_kv"),
                format!("head_count_kv {num_kv_heads} must divide head_count {num_heads}"),
            ));
        }
        let head_dim = match architecture.key_length {
            Some(value) => dimension_from_u64(value, &format!("{prefix}attention.key_length"))?,
            None => {
                if !hidden_size.is_multiple_of(num_heads) {
                    return Err(invalid_metadata(
                        &format!("{prefix}attention.key_length"),
                        format!(
                            "metadata is absent and embedding_length {hidden_size} is not divisible by head_count {num_heads}"
                        ),
                    ));
                }
                hidden_size / num_heads
            }
        };
        if let Some(value) = architecture.value_length {
            let value_length =
                dimension_from_u64(value, &format!("{prefix}attention.value_length"))?;
            if value_length != head_dim {
                return Err(ModelForwardError::UnsupportedFeature {
                    feature: format!(
                        "{prefix}attention.value_length={value_length} differs from head_dim={head_dim}"
                    ),
                });
            }
        }
        if let Some(scale) = architecture.attention_scale {
            let default_scale = 1.0 / (head_dim as f64).sqrt();
            if (scale - default_scale).abs() > 1e-6 * default_scale.max(1.0) {
                return Err(ModelForwardError::UnsupportedFeature {
                    feature: format!(
                        "{prefix}attention.scale={scale} (only 1/sqrt(head_dim)={default_scale} is supported)"
                    ),
                });
            }
        }
        let q_dim = num_heads.checked_mul(head_dim).ok_or_else(|| {
            invalid_metadata(&prefix, "num_heads * head_dim overflowed usize".to_string())
        })?;
        let kv_dim = num_kv_heads.checked_mul(head_dim).ok_or_else(|| {
            invalid_metadata(
                &prefix,
                "num_kv_heads * head_dim overflowed usize".to_string(),
            )
        })?;
        let intermediate_size = required_dimension(
            architecture.feed_forward_length,
            &format!("{prefix}feed_forward_length"),
        )?;
        let context_length = required_dimension(
            architecture.context_length,
            &format!("{prefix}context_length"),
        )?;
        let rope_dim = match architecture.rope_dimension_count {
            Some(value) => dimension_from_u64(value, &format!("{prefix}rope.dimension_count"))?,
            None => head_dim,
        };
        let rope_base = architecture.rope_freq_base.unwrap_or(10_000.0) as f32;
        if !rope_base.is_finite() || rope_base <= 0.0 {
            return Err(invalid_metadata(
                &format!("{prefix}rope.freq_base"),
                format!("value must be a finite positive f32, got {rope_base}"),
            ));
        }
        let rms_eps = architecture.rms_eps.unwrap_or(1e-5) as f32;
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(invalid_metadata(
                &format!("{prefix}attention.layer_norm_rms_epsilon"),
                format!("value must be a finite positive f32, got {rms_eps}"),
            ));
        }

        // llama.cpp selects NORM (adjacent-pair) RoPE for `llama` models and
        // NEOX (half-split) RoPE for the Qwen families; GGUF q/k weights carry
        // the layout each convention expects.
        let pairing = if architecture_name == "llama" {
            RopePairing::Adjacent
        } else {
            RopePairing::HalfSplit
        };
        let rope = Rope::with_pairing(head_dim, rope_dim, rope_base, pairing)?;
        let attention = Attention::new(num_heads, num_kv_heads, head_dim)?;

        let mut consumed = BTreeSet::new();
        let embedding_tensor = model
            .tensor("token_embd.weight")
            .ok_or_else(|| missing_tensor("token_embd.weight"))?;
        let embedding_shape = embedding_tensor.shape();
        if embedding_shape.len() != 2 {
            return Err(invalid_tensor(
                "token_embd.weight",
                format!("expected rank-2 [vocab, {hidden_size}], got shape {embedding_shape:?}"),
            ));
        }
        let vocab_size = match architecture.vocab_size {
            Some(value) => {
                let declared = dimension_from_u64(value, &format!("{prefix}vocab_size"))?;
                if declared != embedding_shape[0] {
                    return Err(invalid_tensor(
                        "token_embd.weight",
                        format!(
                            "vocabulary size {declared} from metadata does not match embedding rows {}",
                            embedding_shape[0]
                        ),
                    ));
                }
                declared
            }
            None => embedding_shape[0],
        };
        if vocab_size == 0 {
            return Err(invalid_tensor(
                "token_embd.weight",
                "vocabulary size must be nonzero".to_string(),
            ));
        }
        let embedding = load_matrix(
            model,
            "token_embd.weight",
            &mut consumed,
            vocab_size,
            hidden_size,
        )?;

        let dims = ModelDims {
            hidden_size,
            head_dim,
            q_dim,
            kv_dim,
            intermediate_size,
            rms_eps,
        };
        let mut layers = Vec::with_capacity(num_layers);
        let mut has_qk_norm = false;
        for index in 0..num_layers {
            let layer = load_layer(model, index, &dims, &mut consumed)?;
            has_qk_norm |= layer.q_norm.is_some() || layer.k_norm.is_some();
            layers.push(layer);
        }

        let output_norm = RmsNorm::new(
            load_vector(model, "output_norm.weight", &mut consumed, hidden_size)?,
            rms_eps,
        )?;

        let tie_word_embeddings = model.tensor("output.weight").is_none();
        let output_weight = if tie_word_embeddings {
            WeightMatrix::Dense(embedding.clone())
        } else {
            load_weight_matrix(
                model,
                "output.weight",
                &mut consumed,
                vocab_size,
                hidden_size,
            )?
        };
        let output_bias = load_optional_vector(
            model,
            &bias_name("output.weight"),
            vocab_size,
            &mut consumed,
        )?;
        let output = WeightLinear::new(output_weight, output_bias)?;

        for name in model.tensor_names() {
            if !consumed.contains(name) {
                return Err(ModelForwardError::UnsupportedTensor {
                    name: name.to_string(),
                });
            }
        }

        let caches = (0..num_layers)
            .map(|_| KvCache::new(context_length, num_kv_heads, head_dim))
            .collect::<Result<Vec<_>, _>>()?;
        let config = ModelForwardConfig {
            architecture: architecture_name.to_string(),
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            context_length,
            rms_eps,
            rope_dim,
            rope_base,
            tie_word_embeddings,
            has_qk_norm,
        };
        Ok(Self {
            config,
            embedding,
            layers,
            output_norm,
            output,
            rope,
            attention,
            caches,
            position: 0,
        })
    }

    /// Validated model geometry and numeric parameters.
    pub fn config(&self) -> &ModelForwardConfig {
        &self.config
    }

    /// Next KV-cache position (number of tokens currently cached per layer).
    pub fn position(&self) -> usize {
        self.position
    }

    /// Vocabulary size of the output logits.
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Maximum number of tokens the per-layer caches accept.
    pub fn context_length(&self) -> usize {
        self.config.context_length
    }

    /// Clear every layer's KV cache and reset the next position to 0.
    pub fn reset_cache(&mut self) {
        for cache in &mut self.caches {
            cache.clear();
        }
        self.position = 0;
    }

    /// Append one token at `start_pos` and return next-token logits.
    ///
    /// `start_pos` must equal [`ModelForward::position`] and be below the
    /// context length. The token id must be below the vocabulary size. On
    /// success every layer cache grows by one and the position advances; on
    /// error all caches are rolled back to their previous length.
    pub fn forward_token(
        &mut self,
        token_id: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, ModelForwardError> {
        self.validate_token(token_id)?;
        if start_pos >= self.config.context_length {
            return Err(ModelForwardError::ContextLengthExceeded {
                position: start_pos,
                context_length: self.config.context_length,
            });
        }
        if start_pos != self.position {
            return Err(ModelForwardError::PositionMismatch {
                expected: self.position,
                actual: start_pos,
            });
        }
        self.validate_cache_state()?;

        let previous = self.position;
        match self.forward_token_inner(token_id, start_pos) {
            Ok(logits) => {
                self.position = previous + 1;
                Ok(logits)
            }
            Err(error) => {
                self.rollback(previous);
                Err(error)
            }
        }
    }

    /// Prefill a non-empty prompt starting at `start_pos` (which must equal the
    /// current cache position) and return the logits for the final prompt token.
    ///
    /// The entire prompt is validated before any token is appended. If a later
    /// token fails, caches are rolled back to the pre-call position.
    pub fn prefill(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
    ) -> Result<Vec<f32>, ModelForwardError> {
        if prompt_tokens.is_empty() {
            return Err(ModelForwardError::EmptyPrompt);
        }
        for &token_id in prompt_tokens {
            self.validate_token(token_id)?;
        }
        let end = start_pos.checked_add(prompt_tokens.len()).ok_or(
            ModelForwardError::ContextLengthExceeded {
                position: usize::MAX,
                context_length: self.config.context_length,
            },
        )?;
        if end > self.config.context_length {
            return Err(ModelForwardError::ContextLengthExceeded {
                position: end,
                context_length: self.config.context_length,
            });
        }
        if start_pos != self.position {
            return Err(ModelForwardError::PositionMismatch {
                expected: self.position,
                actual: start_pos,
            });
        }
        self.validate_cache_state()?;

        let initial = self.position;
        if self.has_quantized_projections() {
            return match self.prefill_batched_inner(prompt_tokens, start_pos) {
                Ok(logits) => {
                    self.position = start_pos + prompt_tokens.len();
                    Ok(logits)
                }
                Err(error) => {
                    self.rollback(initial);
                    Err(error)
                }
            };
        }
        let mut last_logits = Vec::new();
        for (offset, &token_id) in prompt_tokens.iter().enumerate() {
            let position = start_pos + offset;
            match self.forward_token(token_id, position) {
                Ok(logits) => last_logits = logits,
                Err(error) => {
                    self.rollback(initial);
                    return Err(error);
                }
            }
        }
        Ok(last_logits)
    }

    fn has_quantized_projections(&self) -> bool {
        if self.output.is_quantized() {
            return true;
        }
        self.layers.iter().any(|layer| {
            layer.q_proj.is_quantized()
                || layer.k_proj.is_quantized()
                || layer.v_proj.is_quantized()
                || layer.o_proj.is_quantized()
                || match &layer.ffn {
                    FeedForward::Gated { gate, up, down, .. } => {
                        gate.is_quantized() || up.is_quantized() || down.is_quantized()
                    }
                    FeedForward::Plain { up, down, .. } => up.is_quantized() || down.is_quantized(),
                }
        })
    }

    /// Batched layer-wise prefill used when projections include raw quantized
    /// weights. Projections are applied to all token rows through
    /// `WeightLinear::forward_matrix` (QuantizedMatrix batched GEMM); attention
    /// still appends K/V token-by-token to preserve cache/position semantics.
    fn prefill_batched_inner(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
    ) -> Result<Vec<f32>, ModelForwardError> {
        let tokens = prompt_tokens.len();
        let hidden_size = self.config.hidden_size;
        let hidden_capacity =
            tokens
                .checked_mul(hidden_size)
                .ok_or_else(|| ModelForwardError::InvalidState {
                    message: "prefill hidden-state size overflows usize".to_string(),
                })?;
        let attention_width = self
            .config
            .num_heads
            .checked_mul(self.config.head_dim)
            .ok_or_else(|| ModelForwardError::InvalidState {
                message: "prefill attention width overflows usize".to_string(),
            })?;
        let attention_capacity =
            tokens
                .checked_mul(attention_width)
                .ok_or_else(|| ModelForwardError::InvalidState {
                    message: "prefill attention size overflows usize".to_string(),
                })?;

        let mut hidden_values = Vec::with_capacity(hidden_capacity);
        for &token_id in prompt_tokens {
            hidden_values.extend(embedding_lookup(&self.embedding, token_id)?);
        }
        let mut hidden = Matrix::new(tokens, hidden_size, hidden_values)?;

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let mut normalized_values = Vec::with_capacity(hidden_capacity);
            for row in hidden.as_slice().chunks_exact(hidden_size) {
                normalized_values.extend(layer.attn_norm.forward(row)?);
            }
            let normalized = Matrix::new(tokens, hidden_size, normalized_values)?;
            let mut query = layer.q_proj.forward_matrix(&normalized)?;
            let mut key = layer.k_proj.forward_matrix(&normalized)?;
            let value = layer.v_proj.forward_matrix(&normalized)?;
            for offset in 0..tokens {
                let position = start_pos + offset;
                let q_row = query.row_mut(offset)?;
                if let Some(norm) = &layer.q_norm {
                    apply_head_rms_norm(q_row, self.config.num_heads, self.config.head_dim, norm)?;
                }
                self.rope
                    .apply_heads(q_row, self.config.num_heads, position)?;
                let k_row = key.row_mut(offset)?;
                if let Some(norm) = &layer.k_norm {
                    apply_head_rms_norm(
                        k_row,
                        self.config.num_kv_heads,
                        self.config.head_dim,
                        norm,
                    )?;
                }
                self.rope
                    .apply_heads(k_row, self.config.num_kv_heads, position)?;
            }

            let mut attention_values = Vec::with_capacity(attention_capacity);
            for offset in 0..tokens {
                let q_row = query.row(offset)?;
                let k_row = key.row(offset)?;
                let v_row = value.row(offset)?;
                let attention_output = self.attention.forward_step(
                    q_row,
                    k_row,
                    v_row,
                    &mut self.caches[layer_index],
                )?;
                attention_values.extend(attention_output);
            }
            let attention = Matrix::new(tokens, attention_width, attention_values)?;
            let projected = layer.o_proj.forward_matrix(&attention)?;
            let mut updated_values = Vec::with_capacity(hidden_capacity);
            for offset in 0..tokens {
                let hidden_row = hidden.row(offset)?;
                let projected_row = projected.row(offset)?;
                for (&hidden_value, &projected_value) in hidden_row.iter().zip(projected_row) {
                    updated_values.push(hidden_value + projected_value);
                }
            }

            let mut ffn_normalized_values = Vec::with_capacity(hidden_capacity);
            for row in updated_values.chunks_exact(hidden_size) {
                ffn_normalized_values.extend(layer.ffn_norm.forward(row)?);
            }
            let ffn_normalized = Matrix::new(tokens, hidden_size, ffn_normalized_values)?;
            let ffn_output = layer.ffn.forward_matrix(&ffn_normalized)?;
            let mut next_values = Vec::with_capacity(hidden_capacity);
            for offset in 0..tokens {
                let hidden_row = &updated_values[offset * hidden_size..(offset + 1) * hidden_size];
                let ffn_row = ffn_output.row(offset)?;
                for (&hidden_value, &ffn_value) in hidden_row.iter().zip(ffn_row) {
                    next_values.push(hidden_value + ffn_value);
                }
            }
            hidden = Matrix::new(tokens, hidden_size, next_values)?;
        }

        let mut output_normalized_values = Vec::with_capacity(hidden_capacity);
        for row in hidden.as_slice().chunks_exact(hidden_size) {
            output_normalized_values.extend(self.output_norm.forward(row)?);
        }
        let output_normalized = Matrix::new(tokens, hidden_size, output_normalized_values)?;
        let logits = self.output.forward_matrix(&output_normalized)?;
        Ok(logits.row(tokens - 1)?.to_vec())
    }

    fn validate_token(&self, token_id: usize) -> Result<(), ModelForwardError> {
        if token_id >= self.config.vocab_size {
            return Err(ModelForwardError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        Ok(())
    }

    fn validate_cache_state(&self) -> Result<(), ModelForwardError> {
        if self.caches.len() != self.config.num_layers {
            return Err(ModelForwardError::InvalidState {
                message: format!(
                    "have {} KV caches for {} layers",
                    self.caches.len(),
                    self.config.num_layers
                ),
            });
        }
        for (index, cache) in self.caches.iter().enumerate() {
            if cache.len() != self.position {
                return Err(ModelForwardError::InvalidState {
                    message: format!(
                        "layer {index} KV cache length {} does not match next position {}",
                        cache.len(),
                        self.position
                    ),
                });
            }
            if cache.num_kv_heads() != self.config.num_kv_heads
                || cache.head_dim() != self.config.head_dim
            {
                return Err(ModelForwardError::InvalidState {
                    message: format!(
                        "layer {index} KV cache shape {}x{} does not match config {}x{}",
                        cache.num_kv_heads(),
                        cache.head_dim(),
                        self.config.num_kv_heads,
                        self.config.head_dim
                    ),
                });
            }
        }
        Ok(())
    }

    fn rollback(&mut self, position: usize) {
        for cache in &mut self.caches {
            let _ = cache.truncate(position);
        }
        self.position = position;
    }

    fn forward_token_inner(
        &mut self,
        token_id: usize,
        position: usize,
    ) -> Result<Vec<f32>, ModelForwardError> {
        let mut hidden = embedding_lookup(&self.embedding, token_id)?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let normalized = layer.attn_norm.forward(&hidden)?;
            let mut query = layer.q_proj.forward(&normalized)?;
            let mut key = layer.k_proj.forward(&normalized)?;
            let value = layer.v_proj.forward(&normalized)?;
            if let Some(norm) = &layer.q_norm {
                apply_head_rms_norm(
                    &mut query,
                    self.config.num_heads,
                    self.config.head_dim,
                    norm,
                )?;
            }
            if let Some(norm) = &layer.k_norm {
                apply_head_rms_norm(
                    &mut key,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    norm,
                )?;
            }
            self.rope
                .apply_heads(&mut query, self.config.num_heads, position)?;
            self.rope
                .apply_heads(&mut key, self.config.num_kv_heads, position)?;

            let attention_output =
                self.attention
                    .forward_step(&query, &key, &value, &mut self.caches[layer_index])?;
            let projected = layer.o_proj.forward(&attention_output)?;
            add_in_place(&mut hidden, &projected)?;

            let normalized = layer.ffn_norm.forward(&hidden)?;
            let feed_forward_output = layer.ffn.forward(&normalized)?;
            add_in_place(&mut hidden, &feed_forward_output)?;
        }
        let normalized = self.output_norm.forward(&hidden)?;
        let logits = self.output.forward(&normalized)?;
        Ok(logits)
    }
}

impl crate::inference::TokenForwardModel for ModelForward {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn context_length(&self) -> usize {
        self.config.context_length
    }

    fn reset_cache(&mut self) {
        ModelForward::reset_cache(self);
    }

    fn forward_token(
        &mut self,
        token_id: u32,
    ) -> Result<Vec<f32>, crate::inference::InferenceError> {
        let position = self.position;
        let token_id = usize::try_from(token_id).map_err(|_| {
            crate::inference::InferenceError::InvalidTokenId {
                token_id: u32::MAX,
                vocab_size: self.config.vocab_size,
            }
        })?;
        ModelForward::forward_token(self, token_id, position).map_err(inference_error)
    }
}

fn inference_error(error: ModelForwardError) -> crate::inference::InferenceError {
    match error {
        ModelForwardError::TokenOutOfRange {
            token_id,
            vocab_size,
        } => crate::inference::InferenceError::InvalidTokenId {
            token_id: u32::try_from(token_id).unwrap_or(u32::MAX),
            vocab_size,
        },
        ModelForwardError::ContextLengthExceeded {
            position,
            context_length,
        } => crate::inference::InferenceError::ContextFull {
            position,
            context_length,
        },
        other => crate::inference::InferenceError::InvalidConfig(other.to_string()),
    }
}

fn reject_unsupported_features(
    model: &Model,
    architecture: &ModelArchitecture,
) -> Result<(), ModelForwardError> {
    if architecture.nextn_predict_layers.unwrap_or(0) > 0 {
        return Err(ModelForwardError::UnsupportedFeature {
            feature: format!(
                "nextn_predict_layers={} (MTP/next-N heads)",
                architecture.nextn_predict_layers.unwrap_or(0)
            ),
        });
    }
    let moe_metadata = architecture.expert_count.unwrap_or(0) > 0
        || architecture.expert_used_count.unwrap_or(0) > 0
        || architecture.expert_feed_forward_length.unwrap_or(0) > 0
        || architecture.expert_shared_feed_forward_length.unwrap_or(0) > 0
        || architecture.expert_shared_count.unwrap_or(0) > 0
        || architecture.expert_latent_length.unwrap_or(0) > 0
        || architecture.expert_gating_func.is_some()
        || architecture.expert_weights_scale.is_some()
        || architecture.expert_weights_norm.is_some();
    if moe_metadata {
        return Err(ModelForwardError::UnsupportedFeature {
            feature: format!(
                "mixture-of-experts metadata (expert_count={:?}, expert_used_count={:?})",
                architecture.expert_count, architecture.expert_used_count
            ),
        });
    }
    if let Some(interval) = architecture.full_attention_interval {
        if interval != 1 {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!("hybrid attention (full_attention_interval={interval})"),
            });
        }
    }
    if architecture.attention_compress_ratios.is_some()
        || architecture.attention_indexer_head_count.is_some()
        || architecture.attention_indexer_key_length.is_some()
        || architecture.attention_indexer_top_k.is_some()
    {
        return Err(ModelForwardError::UnsupportedFeature {
            feature: "compressed/indexed attention metadata".to_string(),
        });
    }
    if architecture.ple_embedding_length.is_some()
        || architecture.ple_ngram_size.is_some()
        || architecture.ple_heads_per_ngram.is_some()
        || architecture.ple_layers.is_some()
    {
        return Err(ModelForwardError::UnsupportedFeature {
            feature: "per-layer embeddings (PLE)".to_string(),
        });
    }
    if let Some(scale) = architecture.rope_freq_scale {
        if scale != 1.0 {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!(
                    "{}rope.freq_scale={scale} (only 1.0 is supported)",
                    architecture.architecture
                ),
            });
        }
    }

    let prefix = format!("{}.", architecture.architecture);
    let scaling_prefix = format!("{prefix}rope.scaling.");
    for (key, value) in &model.header().metadata {
        let Some(suffix) = key.strip_prefix(&scaling_prefix) else {
            continue;
        };
        let is_default = (suffix == "type" && value.as_str() == Some("none"))
            || (suffix == "factor" && value.as_f64() == Some(1.0));
        if !is_default {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!("RoPE scaling metadata {key:?}"),
            });
        }
    }

    let sliding_key = format!("{prefix}attention.sliding_window");
    if let Some(value) = model.header().get(&sliding_key) {
        if value.as_u64() != Some(0) {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!("sliding-window attention ({sliding_key})"),
            });
        }
    }
    let softcap_key = format!("{prefix}attention.logit_softcapping");
    if let Some(value) = model.header().get(&softcap_key) {
        if value.as_f64() != Some(0.0) {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!("logit soft-capping ({softcap_key})"),
            });
        }
    }
    let causal_key = format!("{prefix}attention.causal");
    if let Some(value) = model.header().get(&causal_key) {
        if value.as_bool() != Some(true) {
            return Err(ModelForwardError::UnsupportedFeature {
                feature: format!("non-causal attention ({causal_key})"),
            });
        }
    }
    Ok(())
}

fn dimension_from_u64(value: u64, key: &str) -> Result<usize, ModelForwardError> {
    usize::try_from(value).map_err(|_| {
        invalid_metadata(
            key,
            format!("value {value} does not fit in this platform's usize"),
        )
    })
}

fn required_dimension(value: Option<u64>, key: &str) -> Result<usize, ModelForwardError> {
    let value = value.ok_or_else(|| ModelForwardError::MissingMetadata {
        key: key.to_string(),
    })?;
    let value = dimension_from_u64(value, key)?;
    if value == 0 {
        return Err(invalid_metadata(
            key,
            "dimension must be nonzero".to_string(),
        ));
    }
    Ok(value)
}

fn missing_tensor(name: &str) -> ModelForwardError {
    ModelForwardError::MissingTensor {
        name: name.to_string(),
    }
}

fn invalid_tensor(name: &str, message: String) -> ModelForwardError {
    ModelForwardError::InvalidTensor {
        name: name.to_string(),
        message,
    }
}

fn invalid_metadata(key: &str, message: String) -> ModelForwardError {
    ModelForwardError::InvalidMetadata {
        key: key.to_string(),
        message,
    }
}

fn bias_name(weight_name: &str) -> String {
    match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.bias"),
        None => format!("{weight_name}.bias"),
    }
}

fn load_matrix(
    model: &Model,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Matrix, ModelForwardError> {
    let tensor = model.tensor(name).ok_or_else(|| missing_tensor(name))?;
    let shape = tensor.shape();
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    consumed.insert(name.to_string());
    match Matrix::from_tensor(tensor) {
        Ok(matrix) => Ok(matrix),
        Err(ForwardError::Tensor(source)) => Err(ModelForwardError::Tensor {
            name: name.to_string(),
            source,
        }),
        Err(other) => Err(ModelForwardError::Forward(other)),
    }
}

fn load_vector(
    model: &Model,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_len: usize,
) -> Result<Vec<f32>, ModelForwardError> {
    let tensor = model.tensor(name).ok_or_else(|| missing_tensor(name))?;
    let shape = tensor.shape();
    if shape.len() != 1 || shape[0] != expected_len {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_len}], got {shape:?}"),
        ));
    }
    consumed.insert(name.to_string());
    let values = tensor
        .dequantize_to_f32()
        .map_err(|source| ModelForwardError::Tensor {
            name: name.to_string(),
            source,
        })?;
    Ok(values.into_vec())
}

fn load_optional_vector(
    model: &Model,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
) -> Result<Option<Vec<f32>>, ModelForwardError> {
    if model.tensor(name).is_none() {
        return Ok(None);
    }
    load_vector(model, name, consumed, expected_len).map(Some)
}

fn load_weight_matrix(
    model: &Model,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<WeightMatrix, ModelForwardError> {
    let tensor = model.tensor(name).ok_or_else(|| missing_tensor(name))?;
    let shape = tensor.shape();
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    consumed.insert(name.to_string());
    WeightMatrix::from_tensor(tensor).map_err(|error| match error {
        ForwardError::Tensor(source) => ModelForwardError::Tensor {
            name: name.to_string(),
            source,
        },
        other => ModelForwardError::Forward(other),
    })
}

fn load_weight_linear(
    model: &Model,
    weight_name: &str,
    consumed: &mut BTreeSet<String>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<WeightLinear, ModelForwardError> {
    let weight = load_weight_matrix(model, weight_name, consumed, expected_rows, expected_cols)?;
    let bias = load_optional_vector(model, &bias_name(weight_name), expected_rows, consumed)?;
    Ok(WeightLinear::new(weight, bias)?)
}

fn load_layer(
    model: &Model,
    index: usize,
    dims: &ModelDims,
    consumed: &mut BTreeSet<String>,
) -> Result<TransformerLayer, ModelForwardError> {
    let attn_norm = RmsNorm::new(
        load_vector(
            model,
            &format!("blk.{index}.attn_norm.weight"),
            consumed,
            dims.hidden_size,
        )?,
        dims.rms_eps,
    )?;
    let q_proj = load_weight_linear(
        model,
        &format!("blk.{index}.attn_q.weight"),
        consumed,
        dims.q_dim,
        dims.hidden_size,
    )?;
    let k_proj = load_weight_linear(
        model,
        &format!("blk.{index}.attn_k.weight"),
        consumed,
        dims.kv_dim,
        dims.hidden_size,
    )?;
    let v_proj = load_weight_linear(
        model,
        &format!("blk.{index}.attn_v.weight"),
        consumed,
        dims.kv_dim,
        dims.hidden_size,
    )?;
    let o_proj = load_weight_linear(
        model,
        &format!("blk.{index}.attn_output.weight"),
        consumed,
        dims.hidden_size,
        dims.q_dim,
    )?;
    let q_norm = match load_optional_vector(
        model,
        &format!("blk.{index}.attn_q_norm.weight"),
        dims.head_dim,
        consumed,
    )? {
        Some(weight) => Some(RmsNorm::new(weight, dims.rms_eps)?),
        None => None,
    };
    let k_norm = match load_optional_vector(
        model,
        &format!("blk.{index}.attn_k_norm.weight"),
        dims.head_dim,
        consumed,
    )? {
        Some(weight) => Some(RmsNorm::new(weight, dims.rms_eps)?),
        None => None,
    };
    let ffn_norm = RmsNorm::new(
        load_vector(
            model,
            &format!("blk.{index}.ffn_norm.weight"),
            consumed,
            dims.hidden_size,
        )?,
        dims.rms_eps,
    )?;
    let up = load_weight_linear(
        model,
        &format!("blk.{index}.ffn_up.weight"),
        consumed,
        dims.intermediate_size,
        dims.hidden_size,
    )?;
    let down = load_weight_linear(
        model,
        &format!("blk.{index}.ffn_down.weight"),
        consumed,
        dims.hidden_size,
        dims.intermediate_size,
    )?;
    let gate_name = format!("blk.{index}.ffn_gate.weight");
    let ffn = if model.tensor(&gate_name).is_some() {
        let gate = load_weight_linear(
            model,
            &gate_name,
            consumed,
            dims.intermediate_size,
            dims.hidden_size,
        )?;
        FeedForward::Gated {
            gate,
            up,
            down,
            activation: Activation::Silu,
        }
    } else {
        FeedForward::Plain {
            up,
            down,
            activation: Activation::Silu,
        }
    };
    Ok(TransformerLayer {
        attn_norm,
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        ffn_norm,
        ffn,
    })
}

fn apply_head_rms_norm(
    values: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    norm: &RmsNorm,
) -> Result<(), ForwardError> {
    let expected = num_heads
        .checked_mul(head_dim)
        .ok_or(ForwardError::ShapeOverflow {
            operation: "head_rms_norm",
        })?;
    if values.len() != expected {
        return Err(ForwardError::BufferLengthMismatch {
            operation: "head_rms_norm",
            expected,
            actual: values.len(),
        });
    }
    for head in values.chunks_exact_mut(head_dim) {
        let normalized = norm.forward(head)?;
        head.copy_from_slice(&normalized);
    }
    Ok(())
}

fn add_in_place(target: &mut [f32], update: &[f32]) -> Result<(), ForwardError> {
    if target.len() != update.len() {
        return Err(ForwardError::DimensionMismatch {
            operation: "residual_add",
            expected: target.len(),
            actual: update.len(),
        });
    }
    for (slot, &value) in target.iter_mut().zip(update) {
        *slot += value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, ModelConfig};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const HIDDEN: usize = 4;
    const NUM_HEADS: usize = 2;
    const NUM_KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 2;
    const INTERMEDIATE: usize = 3;
    const VOCAB: usize = 3;
    const CONTEXT: usize = 4;
    const ROPE_DIM: usize = 2;
    const ROPE_BASE: f32 = 10_000.0;
    const EPS: f32 = 1e-5;

    const TOKEN_EMBD: &[&[f32]] = &[
        &[0.1, 0.2, -0.1, 0.3],
        &[-0.2, 0.4, 0.1, -0.3],
        &[0.5, -0.1, 0.2, 0.0],
    ];
    const ATTN_NORM: &[f32] = &[1.0, 0.5, 1.5, 0.9];
    const Q_PROJ: &[&[f32]] = &[
        &[0.1, 0.2, 0.0, -0.1],
        &[-0.2, 0.1, 0.3, 0.0],
        &[0.0, -0.1, 0.2, 0.4],
        &[0.3, 0.0, -0.1, 0.2],
    ];
    const K_PROJ: &[&[f32]] = &[&[0.2, -0.1, 0.0, 0.3], &[0.1, 0.0, 0.2, -0.2]];
    const V_PROJ: &[&[f32]] = &[&[0.3, 0.1, -0.2, 0.0], &[0.0, 0.2, 0.1, -0.1]];
    const O_PROJ: &[&[f32]] = &[
        &[0.2, 0.0, -0.1, 0.1],
        &[0.0, 0.3, 0.1, -0.1],
        &[-0.1, 0.1, 0.2, 0.0],
        &[0.1, -0.2, 0.0, 0.3],
    ];
    const FFN_NORM: &[f32] = &[1.0, 0.7, 1.1, 0.9];
    const FFN_GATE: &[&[f32]] = &[
        &[0.2, -0.1, 0.1, 0.0],
        &[0.0, 0.2, -0.1, 0.1],
        &[-0.1, 0.0, 0.2, 0.1],
    ];
    const FFN_UP: &[&[f32]] = &[
        &[0.1, 0.2, 0.0, -0.1],
        &[-0.2, 0.1, 0.2, 0.0],
        &[0.0, -0.1, 0.1, 0.3],
    ];
    const FFN_DOWN: &[&[f32]] = &[
        &[0.2, 0.1, -0.1],
        &[0.0, -0.2, 0.1],
        &[0.1, 0.1, 0.2],
        &[-0.1, 0.0, 0.2],
    ];
    const OUTPUT_NORM: &[f32] = &[1.0, 1.2, 0.8, 1.1];
    const OUTPUT_WEIGHT: &[&[f32]] = &[
        &[0.2, 0.0, -0.1, 0.1],
        &[-0.1, 0.3, 0.0, 0.2],
        &[0.1, -0.1, 0.2, 0.0],
    ];

    const Q_BIAS: &[f32] = &[0.05, -0.02, 0.01, 0.03];
    const K_BIAS: &[f32] = &[0.02, -0.03];
    const V_BIAS: &[f32] = &[-0.01, 0.04];
    const Q_NORM: &[f32] = &[1.3, 0.7];
    const K_NORM: &[f32] = &[0.8, 1.2];

    // Values below were produced by an independent scalar Python reference over
    // the same weights (not by calling this crate's forward implementation).
    const LLAMA_LOGITS_0: &[f32] = &[0.318279, 0.660322, -0.126336];
    const LLAMA_LOGITS_1: &[f32] = &[-0.285984, 0.381712, -0.181748];
    const QWEN2_LOGITS_0: &[f32] = &[0.316803, 0.663869, -0.124481];
    const QWEN2_LOGITS_1: &[f32] = &[-0.281553, 0.389827, -0.181083];
    const QWEN3_LOGITS_1: &[f32] = &[-0.299840, 0.363203, -0.170225];
    const TIED_LOGITS_0: &[f32] = &[0.853082, -0.158630, 0.108315];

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

    #[derive(Clone)]
    struct TinyTensor {
        name: String,
        shape: Vec<usize>,
        data: Vec<f32>,
    }

    impl TinyTensor {
        fn matrix(name: &str, rows: &[&[f32]]) -> Self {
            assert!(!rows.is_empty(), "matrix rows must be nonzero");
            let cols = rows[0].len();
            let mut data = Vec::new();
            for row in rows {
                assert_eq!(row.len(), cols, "ragged test matrix {name}");
                data.extend_from_slice(row);
            }
            Self {
                name: name.to_string(),
                shape: vec![rows.len(), cols],
                data,
            }
        }

        fn vector(name: &str, values: &[f32]) -> Self {
            Self {
                name: name.to_string(),
                shape: vec![values.len()],
                data: values.to_vec(),
            }
        }
    }

    fn base_tensors() -> Vec<TinyTensor> {
        vec![
            TinyTensor::matrix("token_embd.weight", TOKEN_EMBD),
            TinyTensor::vector("blk.0.attn_norm.weight", ATTN_NORM),
            TinyTensor::matrix("blk.0.attn_q.weight", Q_PROJ),
            TinyTensor::matrix("blk.0.attn_k.weight", K_PROJ),
            TinyTensor::matrix("blk.0.attn_v.weight", V_PROJ),
            TinyTensor::matrix("blk.0.attn_output.weight", O_PROJ),
            TinyTensor::vector("blk.0.ffn_norm.weight", FFN_NORM),
            TinyTensor::matrix("blk.0.ffn_gate.weight", FFN_GATE),
            TinyTensor::matrix("blk.0.ffn_up.weight", FFN_UP),
            TinyTensor::matrix("blk.0.ffn_down.weight", FFN_DOWN),
            TinyTensor::vector("output_norm.weight", OUTPUT_NORM),
            TinyTensor::matrix("output.weight", OUTPUT_WEIGHT),
        ]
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

        fn tensor(self, name: &str, dims: &[u64], data: Vec<u8>) -> Self {
            self.tensor_typed(name, dims, 0, data)
        }

        fn tensor_typed(mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> Self {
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

    fn build_gguf(
        architecture: &str,
        tensors: &[TinyTensor],
        expert_count: Option<u32>,
    ) -> Vec<u8> {
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", architecture)
            .metadata_str("general.name", "BitInf Tiny Forward Test")
            .metadata_u32(&format!("{architecture}.embedding_length"), HIDDEN as u32)
            .metadata_u32(&format!("{architecture}.block_count"), 1)
            .metadata_u32(&format!("{architecture}.context_length"), CONTEXT as u32)
            .metadata_u32(
                &format!("{architecture}.attention.head_count"),
                NUM_HEADS as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.head_count_kv"),
                NUM_KV_HEADS as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.key_length"),
                HEAD_DIM as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.value_length"),
                HEAD_DIM as u32,
            )
            .metadata_u32(
                &format!("{architecture}.rope.dimension_count"),
                ROPE_DIM as u32,
            )
            .metadata_f32(&format!("{architecture}.rope.freq_base"), ROPE_BASE)
            .metadata_u32(
                &format!("{architecture}.feed_forward_length"),
                INTERMEDIATE as u32,
            )
            .metadata_f32(
                &format!("{architecture}.attention.layer_norm_rms_epsilon"),
                EPS,
            )
            .metadata_u32(&format!("{architecture}.vocab_size"), VOCAB as u32);
        if let Some(count) = expert_count {
            builder = builder
                .metadata_u32(&format!("{architecture}.expert_count"), count)
                .metadata_u32(&format!("{architecture}.expert_used_count"), 1);
        }
        for tensor in tensors {
            let dims: Vec<u64> = tensor
                .shape
                .iter()
                .rev()
                .map(|&dimension| dimension as u64)
                .collect();
            builder = builder.tensor(&tensor.name, &dims, f32_bytes(&tensor.data));
        }
        builder.build()
    }

    struct TempModel {
        dir: PathBuf,
        path: PathBuf,
    }

    impl TempModel {
        fn new(bytes: &[u8], tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "bitinf-model-forward-{}-{tag}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("tiny.gguf");
            fs::write(&path, bytes).unwrap();
            Self { dir, path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempModel {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn load_model(temp: &TempModel) -> Model {
        Model::open(ModelConfig::new(temp.path())).unwrap()
    }

    fn try_forward(
        bytes: &[u8],
        tag: &str,
    ) -> Result<(TempModel, ModelForward), ModelForwardError> {
        let temp = TempModel::new(bytes, tag);
        let model = load_model(&temp);
        let forward = ModelForward::from_model(&model)?;
        Ok((temp, forward))
    }

    fn load_error(bytes: &[u8], tag: &str) -> ModelForwardError {
        let temp = TempModel::new(bytes, tag);
        let model = load_model(&temp);
        ModelForward::from_model(&model).expect_err("expected model-forward error")
    }

    fn manual_linear(weights: &[&[f32]], input: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        weights
            .iter()
            .enumerate()
            .map(|(row_index, row)| {
                let mut acc = 0.0f32;
                for (&weight, &value) in row.iter().zip(input) {
                    acc += weight * value;
                }
                if let Some(bias) = bias {
                    acc += bias[row_index];
                }
                acc
            })
            .collect()
    }

    fn manual_rms_norm(input: &[f32], weight: &[f32]) -> Vec<f32> {
        let n = input.len() as f32;
        let mut sum_sq = 0.0f32;
        for &value in input {
            sum_sq += value * value;
        }
        let inv_rms = 1.0 / (sum_sq / n + EPS).sqrt();
        input
            .iter()
            .zip(weight)
            .map(|(&value, &scale)| value * inv_rms * scale)
            .collect()
    }

    fn manual_softmax(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&value| (value - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|value| value / sum).collect()
    }

    fn manual_rope_head(head: &mut [f32], position: usize) {
        let half = head.len() / 2;
        for pair in 0..half {
            let exponent = -2.0 * pair as f32 / head.len() as f32;
            let angle = position as f32 * ROPE_BASE.powf(exponent);
            let (sin, cos) = angle.sin_cos();
            let x_i = head[pair];
            let x_j = head[pair + half];
            head[pair] = x_i * cos - x_j * sin;
            head[pair + half] = x_i * sin + x_j * cos;
        }
    }

    fn manual_head_norm(values: &mut [f32], weight: &[f32]) {
        for head in values.as_chunks_mut::<HEAD_DIM>().0 {
            let normalized = manual_rms_norm(head, weight);
            head.copy_from_slice(&normalized);
        }
    }

    struct ManualOptions<'a> {
        q_bias: Option<&'a [f32]>,
        k_bias: Option<&'a [f32]>,
        v_bias: Option<&'a [f32]>,
        q_norm: Option<&'a [f32]>,
        k_norm: Option<&'a [f32]>,
        output_weight: &'a [&'a [f32]],
    }

    fn manual_tiny_forward(
        token_id: usize,
        position: usize,
        key_cache: &mut Vec<Vec<f32>>,
        value_cache: &mut Vec<Vec<f32>>,
        options: &ManualOptions<'_>,
    ) -> Vec<f32> {
        let mut hidden = TOKEN_EMBD[token_id].to_vec();
        let normalized = manual_rms_norm(&hidden, ATTN_NORM);
        let mut query = manual_linear(Q_PROJ, &normalized, options.q_bias);
        let mut key = manual_linear(K_PROJ, &normalized, options.k_bias);
        let value = manual_linear(V_PROJ, &normalized, options.v_bias);
        if let Some(weight) = options.q_norm {
            manual_head_norm(&mut query, weight);
        }
        if let Some(weight) = options.k_norm {
            manual_head_norm(&mut key, weight);
        }
        for head in 0..NUM_HEADS {
            manual_rope_head(&mut query[head * HEAD_DIM..(head + 1) * HEAD_DIM], position);
        }
        for head in 0..NUM_KV_HEADS {
            manual_rope_head(&mut key[head * HEAD_DIM..(head + 1) * HEAD_DIM], position);
        }
        key_cache.push(key.clone());
        value_cache.push(value.clone());

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let group_size = NUM_HEADS / NUM_KV_HEADS;
        let mut attention_output = vec![0.0f32; NUM_HEADS * HEAD_DIM];
        for head in 0..NUM_HEADS {
            let kv_head = head / group_size;
            let q_head = &query[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            let mut logits = Vec::with_capacity(key_cache.len());
            for cached_key in key_cache.iter() {
                let k_head = &cached_key[kv_head * HEAD_DIM..(kv_head + 1) * HEAD_DIM];
                let mut acc = 0.0f32;
                for (&q_value, &k_value) in q_head.iter().zip(k_head) {
                    acc += q_value * k_value;
                }
                logits.push(acc * scale);
            }
            let probabilities = manual_softmax(&logits);
            for (position_index, &probability) in probabilities.iter().enumerate() {
                let v_head =
                    &value_cache[position_index][kv_head * HEAD_DIM..(kv_head + 1) * HEAD_DIM];
                for (dim, &v_value) in v_head.iter().enumerate() {
                    attention_output[head * HEAD_DIM + dim] += probability * v_value;
                }
            }
        }

        let projected = manual_linear(O_PROJ, &attention_output, None);
        for (slot, &value) in hidden.iter_mut().zip(projected.iter()) {
            *slot += value;
        }

        let normalized = manual_rms_norm(&hidden, FFN_NORM);
        let gate = manual_linear(FFN_GATE, &normalized, None);
        let up = manual_linear(FFN_UP, &normalized, None);
        let gated: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&gate_value, &up_value)| (gate_value / (1.0 + (-gate_value).exp())) * up_value)
            .collect();
        let down = manual_linear(FFN_DOWN, &gated, None);
        for (slot, &value) in hidden.iter_mut().zip(down.iter()) {
            *slot += value;
        }

        let normalized = manual_rms_norm(&hidden, OUTPUT_NORM);
        manual_linear(options.output_weight, &normalized, None)
    }

    fn manual_options<'a>(output_weight: &'a [&'a [f32]]) -> ManualOptions<'a> {
        ManualOptions {
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            output_weight,
        }
    }

    const Q_HIDDEN: usize = 256;
    const Q_HEADS: usize = 1;
    const Q_KV_HEADS: usize = 1;
    const Q_HEAD_DIM: usize = 256;
    const Q_INTERMEDIATE: usize = 256;
    const Q_VOCAB: usize = 4;
    const Q_CONTEXT: usize = 4;

    fn q_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn q_seeded(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            q_next(&mut state);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * 1.75);
        }
        out
    }

    fn q_blocks(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        let block_count = rows * (cols / block_elements);
        let mut state = seed;
        let mut out = Vec::with_capacity(block_count * block_bytes);
        for _ in 0..block_count {
            match dtype {
                DType::Q4_0 => {
                    q_next(&mut state);
                    let d = 0x2000u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..16 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q4_1 => {
                    q_next(&mut state);
                    let d = 0x2000u16 | (((state >> 40) as u16) & 0x03ff);
                    q_next(&mut state);
                    let sign = (((state >> 41) as u16) & 1) << 15;
                    let m = sign | 0x2400u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&m.to_le_bytes());
                    for _ in 0..16 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q4_K => {
                    q_next(&mut state);
                    let d = 0x1c00u16 | (((state >> 40) as u16) & 0x03ff);
                    q_next(&mut state);
                    let dmin = 0x1800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&dmin.to_le_bytes());
                    for _ in 0..12 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..128 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                DType::Q6_K => {
                    for _ in 0..128 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..64 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..16 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    q_next(&mut state);
                    let d = 0x1000u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                }
                DType::Q8_0 => {
                    q_next(&mut state);
                    let d = 0x1c00u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..32 {
                        q_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                other => unreachable!("unsupported model test dtype {other:?}"),
            }
        }
        out
    }

    fn q_dequantized_f32(dtype: DType, blocks: &[u8]) -> Vec<f32> {
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        let mut out = Vec::with_capacity(blocks.len() / block_bytes * block_elements);
        let mut decoded = vec![0.0f32; block_elements];
        for block in blocks.chunks_exact(block_bytes) {
            crate::tensors::dequantize_block(dtype, block, &mut decoded).unwrap();
            out.extend_from_slice(&decoded);
        }
        out
    }

    fn build_quantized_forward_gguf(dtype: DType, seed: u64, as_f32_reference: bool) -> Vec<u8> {
        let architecture = "llama";
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", architecture)
            .metadata_str("general.name", "BitInf Tiny Quantized Forward Test")
            .metadata_u32(&format!("{architecture}.embedding_length"), Q_HIDDEN as u32)
            .metadata_u32(&format!("{architecture}.block_count"), 1)
            .metadata_u32(&format!("{architecture}.context_length"), Q_CONTEXT as u32)
            .metadata_u32(
                &format!("{architecture}.attention.head_count"),
                Q_HEADS as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.head_count_kv"),
                Q_KV_HEADS as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.key_length"),
                Q_HEAD_DIM as u32,
            )
            .metadata_u32(
                &format!("{architecture}.attention.value_length"),
                Q_HEAD_DIM as u32,
            )
            .metadata_u32(
                &format!("{architecture}.rope.dimension_count"),
                Q_HEAD_DIM as u32,
            )
            .metadata_f32(&format!("{architecture}.rope.freq_base"), ROPE_BASE)
            .metadata_u32(
                &format!("{architecture}.feed_forward_length"),
                Q_INTERMEDIATE as u32,
            )
            .metadata_f32(
                &format!("{architecture}.attention.layer_norm_rms_epsilon"),
                EPS,
            )
            .metadata_u32(&format!("{architecture}.vocab_size"), Q_VOCAB as u32);
        let embedding = q_seeded(seed + 1, Q_VOCAB * Q_HIDDEN);
        builder = builder.tensor(
            "token_embd.weight",
            &[Q_HIDDEN as u64, Q_VOCAB as u64],
            f32_bytes(&embedding),
        );
        for (index, name) in [
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "output_norm.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let values: Vec<f32> = q_seeded(seed + 2 + index as u64, Q_HIDDEN)
                .into_iter()
                .map(|value| 1.0 + 0.25 * value)
                .collect();
            builder = builder.tensor(name, &[Q_HIDDEN as u64], f32_bytes(&values));
        }
        let quant_tensors = [
            ("blk.0.attn_q.weight", Q_HIDDEN, Q_HIDDEN),
            ("blk.0.attn_k.weight", Q_HIDDEN, Q_HIDDEN),
            ("blk.0.attn_v.weight", Q_HIDDEN, Q_HIDDEN),
            ("blk.0.attn_output.weight", Q_HIDDEN, Q_HIDDEN),
            ("blk.0.ffn_up.weight", Q_INTERMEDIATE, Q_HIDDEN),
            ("blk.0.ffn_gate.weight", Q_INTERMEDIATE, Q_HIDDEN),
            ("blk.0.ffn_down.weight", Q_HIDDEN, Q_INTERMEDIATE),
            ("output.weight", Q_VOCAB, Q_HIDDEN),
        ];
        for (index, (name, rows, cols)) in quant_tensors.into_iter().enumerate() {
            let blocks = q_blocks(dtype, rows, cols, seed + 10 + index as u64);
            let (ggml_type, data) = if as_f32_reference {
                (0u32, f32_bytes(&q_dequantized_f32(dtype, &blocks)))
            } else {
                (dtype.ggml_type_id(), blocks)
            };
            builder = builder.tensor_typed(name, &[cols as u64, rows as u64], ggml_type, data);
        }
        builder.build()
    }

    fn assert_close_relative(
        actual: &[f32],
        expected: &[f32],
        atol: f32,
        rtol: f32,
        what: &str,
    ) -> f32 {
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

    #[test]
    fn quantized_forward_matches_dequantized_reference_with_metal_and_cpu_toggle() {
        use crate::metal_backend::{metal_acceleration, set_metal_acceleration, MetalAcceleration};
        for (index, dtype) in [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q4_K,
            DType::Q6_K,
            DType::Q8_0,
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 0xd000 + index as u64 * 0x100;
            let quant_bytes = build_quantized_forward_gguf(dtype, seed, false);
            let reference_bytes = build_quantized_forward_gguf(dtype, seed, true);
            let quant_temp = TempModel::new(&quant_bytes, &format!("quant-{}", dtype.name()));
            let reference_temp =
                TempModel::new(&reference_bytes, &format!("f32ref-{}", dtype.name()));
            let quant_model = load_model(&quant_temp);
            let reference_model = load_model(&reference_temp);
            let mut quant_forward = ModelForward::from_model(&quant_model).unwrap();
            let mut reference_forward = ModelForward::from_model(&reference_model).unwrap();
            assert!(quant_forward.output.weight().is_quantized());
            assert!(quant_forward.layers[0].q_proj.weight().is_quantized());
            assert!(!reference_forward.output.weight().is_quantized());
            assert!(!reference_forward.layers[0].q_proj.weight().is_quantized());

            set_metal_acceleration(MetalAcceleration::Auto);
            assert_eq!(
                metal_acceleration(),
                MetalAcceleration::Auto,
                "unset BITINF_METAL for this Metal evidence test"
            );
            quant_forward.reset_cache();
            reference_forward.reset_cache();
            let mut metal_logits = Vec::new();
            for position in 0..2 {
                let token = (position + index) % Q_VOCAB;
                let metal = quant_forward.forward_token(token, position).unwrap();
                let reference = reference_forward.forward_token(token, position).unwrap();
                let max_diff = assert_close_relative(
                    &metal,
                    &reference,
                    1e-3,
                    1e-3,
                    &format!(
                        "Metal quantized vs F32 reference {} pos {position}",
                        dtype.name()
                    ),
                );
                println!(
                    "quantized forward dtype={} mode=Metal pos={position} max_abs_diff={max_diff:e}",
                    dtype.name()
                );
                metal_logits.push(metal);
            }

            // Prefill must match the sequential forward_token path (same tokens).
            quant_forward.reset_cache();
            let prompt = [index % Q_VOCAB, (index + 1) % Q_VOCAB];
            let prefilled = quant_forward.prefill(&prompt, 0).unwrap();
            assert_close_relative(
                &prefilled,
                &metal_logits[1],
                1e-5,
                1e-5,
                &format!("quantized prefill vs sequential {}", dtype.name()),
            );

            set_metal_acceleration(MetalAcceleration::CpuOnly);
            quant_forward.reset_cache();
            reference_forward.reset_cache();
            for (position, metal_logit) in metal_logits.iter().enumerate() {
                let token = (position + index) % Q_VOCAB;
                let cpu = quant_forward.forward_token(token, position).unwrap();
                let reference = reference_forward.forward_token(token, position).unwrap();
                assert_close_relative(
                    &cpu,
                    &reference,
                    1e-5,
                    1e-5,
                    &format!(
                        "CPU quantized vs F32 reference {} pos {position}",
                        dtype.name()
                    ),
                );
                assert_close_relative(
                    &cpu,
                    metal_logit,
                    1e-3,
                    1e-3,
                    &format!("CPU vs Metal quantized {} pos {position}", dtype.name()),
                );
            }
            set_metal_acceleration(MetalAcceleration::Auto);
        }
    }

    #[test]
    fn llama_forward_matches_scalar_reference_and_is_deterministic() {
        let bytes = build_gguf("llama", &base_tensors(), None);
        let (temp, mut forward) = try_forward(&bytes, "llama").unwrap_or_else(|error| {
            panic!("llama fixture failed to load: {error}");
        });

        let config = forward.config().clone();
        assert_eq!(config.architecture, "llama");
        assert_eq!(config.vocab_size, VOCAB);
        assert_eq!(config.hidden_size, HIDDEN);
        assert_eq!(config.num_layers, 1);
        assert_eq!(config.num_heads, NUM_HEADS);
        assert_eq!(config.num_kv_heads, NUM_KV_HEADS);
        assert_eq!(config.head_dim, HEAD_DIM);
        assert_eq!(config.intermediate_size, INTERMEDIATE);
        assert_eq!(config.context_length, CONTEXT);
        assert_eq!(config.rope_dim, ROPE_DIM);
        assert_eq!(config.rope_base, ROPE_BASE);
        assert_eq!(config.rms_eps, EPS);
        assert!(!config.tie_word_embeddings);
        assert!(!config.has_qk_norm);
        assert_eq!(forward.vocab_size(), VOCAB);
        assert_eq!(forward.context_length(), CONTEXT);
        assert_eq!(forward.position(), 0);

        let options = manual_options(OUTPUT_WEIGHT);
        let mut key_cache = Vec::new();
        let mut value_cache = Vec::new();
        let expected0 = manual_tiny_forward(0, 0, &mut key_cache, &mut value_cache, &options);
        let logits0 = forward.forward_token(0, 0).unwrap();
        assert_eq!(logits0.len(), VOCAB);
        assert!(logits0.iter().all(|value| value.is_finite()));
        assert_close(&logits0, &expected0, 1e-5);
        assert_close(&logits0, LLAMA_LOGITS_0, 1e-5);

        let expected1 = manual_tiny_forward(1, 1, &mut key_cache, &mut value_cache, &options);
        let logits1 = forward.forward_token(1, 1).unwrap();
        assert_eq!(logits1.len(), VOCAB);
        assert_close(&logits1, &expected1, 1e-5);
        assert_close(&logits1, LLAMA_LOGITS_1, 1e-5);
        assert_eq!(forward.position(), 2);

        // Resetting the cache and replaying gives bit-for-bit identical output.
        forward.reset_cache();
        assert_eq!(forward.position(), 0);
        assert_eq!(forward.forward_token(0, 0).unwrap(), logits0);
        assert_eq!(forward.forward_token(1, 1).unwrap(), logits1);

        // Prompt prefill produces the same last-token logits as sequential decode.
        let model = load_model(&temp);
        let mut prefill_forward = ModelForward::from_model(&model).unwrap();
        let prefilled = prefill_forward.prefill(&[0, 1], 0).unwrap();
        assert_eq!(prefilled, logits1);
        assert_eq!(prefill_forward.position(), 2);
        let sequential_next = forward.forward_token(2, 2).unwrap();
        let prefill_next = prefill_forward.forward_token(2, 2).unwrap();
        assert_eq!(sequential_next, prefill_next);
        assert_eq!(prefill_forward.position(), 3);
    }

    #[test]
    fn qwen2_optional_biases_load_and_match_reference() {
        let mut tensors = base_tensors();
        tensors.push(TinyTensor::vector("blk.0.attn_q.bias", Q_BIAS));
        tensors.push(TinyTensor::vector("blk.0.attn_k.bias", K_BIAS));
        tensors.push(TinyTensor::vector("blk.0.attn_v.bias", V_BIAS));
        let bytes = build_gguf("qwen2", &tensors, None);
        let (_temp, mut forward) = try_forward(&bytes, "qwen2").unwrap_or_else(|error| {
            panic!("qwen2 fixture failed to load: {error}");
        });
        assert_eq!(forward.config().architecture, "qwen2");
        assert!(!forward.config().has_qk_norm);

        let options = ManualOptions {
            q_bias: Some(Q_BIAS),
            k_bias: Some(K_BIAS),
            v_bias: Some(V_BIAS),
            q_norm: None,
            k_norm: None,
            output_weight: OUTPUT_WEIGHT,
        };
        let mut key_cache = Vec::new();
        let mut value_cache = Vec::new();
        let expected0 = manual_tiny_forward(0, 0, &mut key_cache, &mut value_cache, &options);
        let logits0 = forward.forward_token(0, 0).unwrap();
        assert_close(&logits0, &expected0, 1e-5);
        assert_close(&logits0, QWEN2_LOGITS_0, 1e-5);

        let expected1 = manual_tiny_forward(1, 1, &mut key_cache, &mut value_cache, &options);
        let logits1 = forward.forward_token(1, 1).unwrap();
        assert_close(&logits1, &expected1, 1e-5);
        assert_close(&logits1, QWEN2_LOGITS_1, 1e-5);
    }

    #[test]
    fn qwen3_per_head_norms_load_and_match_reference() {
        let mut tensors = base_tensors();
        tensors.push(TinyTensor::vector("blk.0.attn_q_norm.weight", Q_NORM));
        tensors.push(TinyTensor::vector("blk.0.attn_k_norm.weight", K_NORM));
        let bytes = build_gguf("qwen3", &tensors, None);
        let (_temp, mut forward) = try_forward(&bytes, "qwen3").unwrap_or_else(|error| {
            panic!("qwen3 fixture failed to load: {error}");
        });
        assert_eq!(forward.config().architecture, "qwen3");
        assert!(forward.config().has_qk_norm);

        let options = ManualOptions {
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: Some(Q_NORM),
            k_norm: Some(K_NORM),
            output_weight: OUTPUT_WEIGHT,
        };
        let mut key_cache = Vec::new();
        let mut value_cache = Vec::new();
        let expected0 = manual_tiny_forward(0, 0, &mut key_cache, &mut value_cache, &options);
        let logits0 = forward.forward_token(0, 0).unwrap();
        assert_close(&logits0, &expected0, 1e-5);

        let expected1 = manual_tiny_forward(1, 1, &mut key_cache, &mut value_cache, &options);
        let logits1 = forward.forward_token(1, 1).unwrap();
        assert_close(&logits1, &expected1, 1e-5);
        assert_close(&logits1, QWEN3_LOGITS_1, 1e-5);
    }

    #[test]
    fn absent_output_weight_ties_embedding_to_output_head() {
        let mut tensors = base_tensors();
        tensors.retain(|tensor| tensor.name != "output.weight");
        let bytes = build_gguf("llama", &tensors, None);
        let (_temp, mut forward) = try_forward(&bytes, "tied").unwrap_or_else(|error| {
            panic!("tied fixture failed to load: {error}");
        });
        assert!(forward.config().tie_word_embeddings);

        let options = manual_options(TOKEN_EMBD);
        let mut key_cache = Vec::new();
        let mut value_cache = Vec::new();
        let expected0 = manual_tiny_forward(0, 0, &mut key_cache, &mut value_cache, &options);
        let logits0 = forward.forward_token(0, 0).unwrap();
        assert_close(&logits0, &expected0, 1e-5);
        assert_close(&logits0, TIED_LOGITS_0, 1e-5);
    }

    #[test]
    fn loader_reports_missing_unsupported_and_invalid_tensors() {
        // Missing required tensor.
        let mut tensors = base_tensors();
        tensors.retain(|tensor| tensor.name != "blk.0.ffn_down.weight");
        let error = load_error(&build_gguf("llama", &tensors, None), "missing");
        assert!(matches!(
            error,
            ModelForwardError::MissingTensor { ref name } if name == "blk.0.ffn_down.weight"
        ));

        // Unsupported architecture.
        let error = load_error(&build_gguf("demo", &base_tensors(), None), "architecture");
        assert_eq!(
            error,
            ModelForwardError::UnsupportedArchitecture {
                architecture: "demo".to_string()
            }
        );

        // Extra/unknown trunk tensor is rejected.
        let mut tensors = base_tensors();
        tensors.push(TinyTensor::vector("blk.0.attn_q_norm.bias", &[0.0, 0.0]));
        let error = load_error(&build_gguf("llama", &tensors, None), "unsupported");
        assert!(matches!(
            error,
            ModelForwardError::UnsupportedTensor { ref name } if name == "blk.0.attn_q_norm.bias"
        ));

        // Wrong shape for a known tensor.
        let mut tensors = base_tensors();
        let q = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .unwrap();
        q.shape = vec![2, 2];
        q.data = vec![0.0; 4];
        let error = load_error(&build_gguf("llama", &tensors, None), "shape");
        assert!(matches!(
            error,
            ModelForwardError::InvalidTensor { ref name, .. } if name == "blk.0.attn_q.weight"
        ));

        // MoE metadata is rejected with a feature error.
        let error = load_error(&build_gguf("llama", &base_tensors(), Some(2)), "moe");
        assert!(matches!(
            error,
            ModelForwardError::UnsupportedFeature { ref feature } if feature.contains("mixture-of-experts")
        ));
    }

    #[test]
    fn forward_and_prefill_validate_tokens_positions_and_capacity() {
        let bytes = build_gguf("llama", &base_tensors(), None);
        let (_temp, mut forward) = try_forward(&bytes, "bounds").unwrap_or_else(|error| {
            panic!("bounds fixture failed to load: {error}");
        });

        assert!(matches!(
            forward.prefill(&[], 0),
            Err(ModelForwardError::EmptyPrompt)
        ));
        assert!(matches!(
            forward.forward_token(VOCAB, 0),
            Err(ModelForwardError::TokenOutOfRange {
                token_id: 3,
                vocab_size: 3
            })
        ));
        assert!(matches!(
            forward.forward_token(0, 1),
            Err(ModelForwardError::PositionMismatch {
                expected: 0,
                actual: 1
            })
        ));
        assert!(matches!(
            forward.prefill(&[0, VOCAB], 0),
            Err(ModelForwardError::TokenOutOfRange {
                token_id: 3,
                vocab_size: 3
            })
        ));
        assert_eq!(forward.position(), 0);

        assert!(matches!(
            forward.forward_token(0, CONTEXT),
            Err(ModelForwardError::ContextLengthExceeded {
                position: 4,
                context_length: 4
            })
        ));
        assert!(matches!(
            forward.prefill(&[0, 1, 2, 0, 1], 0),
            Err(ModelForwardError::ContextLengthExceeded {
                position: 5,
                context_length: 4
            })
        ));
        assert_eq!(forward.position(), 0);

        forward.forward_token(0, 0).unwrap();
        assert_eq!(forward.position(), 1);
        assert!(matches!(
            forward.prefill(&[1], 0),
            Err(ModelForwardError::PositionMismatch {
                expected: 1,
                actual: 0
            })
        ));

        for position in 1..CONTEXT {
            forward.forward_token(position % VOCAB, position).unwrap();
        }
        assert_eq!(forward.position(), CONTEXT);
        assert!(matches!(
            forward.forward_token(0, CONTEXT),
            Err(ModelForwardError::ContextLengthExceeded {
                position: 4,
                context_length: 4
            })
        ));
        forward.reset_cache();
        assert_eq!(forward.position(), 0);
        assert!(forward.forward_token(0, 0).is_ok());
    }

    #[test]
    fn model_forward_implements_inference_token_contract() {
        use crate::inference::{InferenceError, TokenForwardModel};

        let bytes = build_gguf("llama", &base_tensors(), None);
        let (_temp, mut forward) = try_forward(&bytes, "trait").unwrap_or_else(|error| {
            panic!("trait fixture failed to load: {error}");
        });
        assert_eq!(TokenForwardModel::vocab_size(&forward), VOCAB);
        assert_eq!(TokenForwardModel::context_length(&forward), CONTEXT);
        let first = TokenForwardModel::forward_token(&mut forward, 0).unwrap();
        let second = TokenForwardModel::forward_token(&mut forward, 1).unwrap();
        assert_eq!(first.len(), VOCAB);
        assert_eq!(second.len(), VOCAB);
        assert_eq!(forward.position(), 2);
        assert!(matches!(
            TokenForwardModel::forward_token(&mut forward, VOCAB as u32),
            Err(InferenceError::InvalidTokenId {
                token_id: 3,
                vocab_size: 3
            })
        ));
        TokenForwardModel::reset_cache(&mut forward);
        assert_eq!(forward.position(), 0);
    }
}
