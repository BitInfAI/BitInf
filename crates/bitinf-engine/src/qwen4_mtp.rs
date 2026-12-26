//! Bounded scalar reference for Qwen4 MTP (multi-token prediction / next-N draft) layers.
//!
//! References (baseline `4f07a6b18`):
//!
//! * `engine/src/q4lite/q4_mtp.hpp` / `q4_mtp.cu` — MTP sidecar layout, shared target
//!   embedding/lm_head, `nextn.*` weight mapping, hyper-connection reads/injections,
//!   QSA attention, routed + shared MoE, final mixer and speculative draft chaining.
//! * `engine/src/q4lite/q4_hc.cu` and `q4_glue.cu` — exact scalar equations for
//!   `hc_norm`, `hc_down_act`, `hc_up_mix`, `hc_mix` and `hc_inject`.
//! * `engine/src/q4lite/q4_router.cu` and `q4_moe.cu` — softmax top-k router with
//!   `norm_topk` renormalisation, SiLU-gated shared/routed experts, and optional
//!   Ling FWHT-128 rotated routed-expert activations.
//! * `terminal/tools/qwen4_mtp_rt.py` — converter tensor mapping:
//!   `blk.<trunk>.*` plus `blk.<trunk>.nextn.{eh_proj,enorm,hnorm,hc_head_*}`;
//!   `nextn.eh_proj` `[2D, D]` is split column-wise into `fc_embedding` and
//!   `fc_hidden`; GGUF norm weights already contain the `+1` offset.
//!
//! Implemented per MTP step:
//!
//! 1. `emb = target_embedding[token]`, optional normalized FWHT-128 domain conversion.
//! 2. `e2 = fc_embedding @ rmsnorm(emb, 1 + pre_fc_norm_embedding)`.
//! 3. `hn = rmsnorm_flat(target_streams, 1 + pre_fc_norm_hidden)` as one `hc * D` group;
//!    each of the `hc` streams projects through `fc_hidden`, then adds `e2`.
//! 4. Attention half: hyper-connection read -> QSA projections -> QSA attention
//!    (reusing [`crate::qwen4_qsa`]) -> `o_proj` -> hyper-connection injection.
//! 5. MLP half: hyper-connection read -> softmax top-k router -> routed experts +
//!    sigmoid-gated shared expert -> hyper-connection injection.
//! 6. Final hyper-connection mixer -> target `lm_head` logits / greedy token and
//!    top-1 probability.
//!
//! # Integration contract with `Qwen4Engine`
//!
//! `Qwen4Engine` loads one [`Qwen4Mtp`]/[`MtpCache`] per configured
//! `nextn_predict_layers` block, shares its target embedding/output head via
//! [`MtpSharedEmbeddingHead`], and exposes `mtp_forward_step`/`mtp_draft`/
//! `mtp_greedy_verify`/`mtp_reset`/`speculative_step`/
//! `speculative_step_sampled`. Chained drafting supports general N layers:
//! layer `i` drafts at the common target row after catching up its lagged
//! cache rows from layer `i - 1` stream history; one layer repeats the same
//! layer at consecutive rows. [`MtpCache::truncate`] rebuilds an exact QSA
//! prefix by replaying stored single-token projection records and truncates
//! the parallel stream history, which the engine uses for transactional
//! rollback, deep-layer catch-up, and teacher-forced refresh after speculative
//! verification. Integration notes:
//!
//! * Build one [`Qwen4Mtp`] and one [`MtpCache`] per MTP layer, using
//!   [`Qwen4MtpConfig::from_model`] / [`Qwen4MtpWeights::from_model`] or constructing
//!   the config/weights from equivalent tensors.
//! * Implement [`MtpSharedEmbeddingHead`] as a zero-copy adapter over the target
//!   engine's existing embedding table and output head (sharing those weights exactly
//!   as the reference drafter does); [`MtpDenseSharedHead`] is a dense F32 reference
//!   adapter for tests/simple callers.
//! * After each target prefill chunk, feed the target's post-last-layer residual
//!   streams `R` (`hc * D` floats) and the token at the following position to
//!   [`Qwen4Mtp::forward_step`]. For `K` draft tokens in a round call
//!   [`Qwen4Mtp::draft_tokens`], which chains `R` and the drafted token through the
//!   same MTP layer while the MTP cache advances by one attention position per draft.
//! * Verify the draft tokens against the target verifier's greedy tokens with
//!   [`verify_greedy`]; keep the accepted prefix and the verifier's correction/bonus
//!   token. Sampled decoding can use [`rejection_accept_probability`] and
//!   [`residual_distribution`].
//! * For N-layer chaining the engine runs layer `i` at the common target row:
//!   before its draft step it catches up `max(0, i - 1)` lagged cache rows,
//!   consuming earlier draft tokens and reading layer `i - 1`'s per-row stream
//!   history. After a transactional round it truncates each cache to its
//!   lagged round-start length and replays teacher-forced rows with true target
//!   residuals/tokens plus the correction/bonus tail token. MTP cache indices
//!   stay aligned with target `R` rows; `forward_step_at` / `draft_tokens_with_positions`
//!   accept explicit 3D M-RoPE positions (with `mrope_sections` from metadata)
//!   and cache them per row, while text positions remain standard RoPE. The
//!   reference's sliding-tail MTP KV refresh, tree verify, graph capture,
//!   quantized MTP trunk, FP8/Q4 KV, and retrieval/host drafters remain outside
//!   this module.
//!
//! Scope: bounded scalar F32 activations; matrix weights may be dense F32 or
//! raw/file-backed and are dequantized per row through [`Linear`]; no GPU/SIMD
//! kernels, no quantized activation kernels, no performance parity claim.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::forward::{CanonicalPackedData, Linear, LinearRawData, Matrix};
use crate::model::Model;
use crate::qwen4_forward::{ModelWeightSource, Qwen4ModelMetadata, Qwen4WeightSource, RawTensor};
use crate::qwen4_qsa::{
    validate_mrope_sections, QsaCache, QsaError, QsaKvFormat, QsaPositionMode, Qwen4Position3D,
    Qwen4Qsa, Qwen4QsaConfig, Qwen4QsaNormWeights, Qwen4QsaProjections,
};
use crate::tensors::DType;

/// Default logical F32-element budget used by the model tensor loader.
pub const DEFAULT_MTP_LOAD_MAX_ELEMENTS: usize = 16 * 1024 * 1024;

/// Configuration of one Qwen4 MTP draft layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MtpConfig {
    /// Model hidden width `D`.
    pub hidden_size: usize,
    /// Attention query heads.
    pub n_heads: usize,
    /// Attention KV heads.
    pub n_kv_heads: usize,
    /// Attention head width.
    pub head_dim: usize,
    /// Rotated dimensions for attention Q/K and indexer queries/keys.
    pub rope_dim: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// RMSNorm epsilon for MTP and QSA normalizations.
    pub rms_eps: f32,
    /// QSA indexer query heads.
    pub indexer_heads: usize,
    /// QSA indexer key/query width.
    pub indexer_dim: usize,
    /// QSA compression group size (must be 4 for the implemented variant).
    pub compression_ratio: usize,
    /// QSA selected-token budget (must be a multiple of `compression_ratio`).
    pub indexer_top_k: usize,
    /// Number of hyper-connection streams (`hc`).
    pub hyper_connection_count: usize,
    /// Hyper-connection low-rank width.
    pub hyper_connection_rank: usize,
    /// Number of routed experts.
    pub n_experts: usize,
    /// Number of experts selected per token.
    pub top_k: usize,
    /// Routed expert feed-forward width.
    pub expert_intermediate_size: usize,
    /// Shared expert feed-forward width.
    pub shared_expert_intermediate_size: usize,
    /// Vocabulary size of the shared target head.
    pub vocab_size: usize,
    /// Maximum number of MTP cache positions.
    pub max_context: usize,
    /// Optional M-RoPE temporal/height/width section pair counts.
    pub mrope_sections: Option<Vec<usize>>,
    /// Renormalize chosen router probabilities to sum to one.
    pub norm_topk: bool,
    /// Target embeddings are in the reference normalized FWHT-128 rotated domain.
    pub embedding_is_rotated: bool,
    /// Routed experts use Ling's FWHT-128 rotated convention for input/activation.
    pub routed_experts_rotated: bool,
}

impl Default for Qwen4MtpConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 4,
            indexer_dim: 128,
            compression_ratio: 4,
            indexer_top_k: 2048,
            hyper_connection_count: 4,
            hyper_connection_rank: 256,
            n_experts: 256,
            top_k: 8,
            expert_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            vocab_size: 248_320,
            max_context: 32_768,
            mrope_sections: None,
            norm_topk: true,
            embedding_is_rotated: false,
            routed_experts_rotated: false,
        }
    }
}

impl Qwen4MtpConfig {
    /// QSA sub-configuration used by the MTP attention half.
    pub fn qsa_config(&self) -> Qwen4QsaConfig {
        Qwen4QsaConfig {
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            rope_dim: self.rope_dim,
            rope_theta: self.rope_theta,
            rms_eps: self.rms_eps,
            indexer_heads: self.indexer_heads,
            indexer_dim: self.indexer_dim,
            compression_ratio: self.compression_ratio,
            indexer_top_k: self.indexer_top_k,
            hidden_size: self.hidden_size,
            max_context: self.max_context,
            kv_format: QsaKvFormat::F32,
            position_mode: if self.mrope_sections.is_some() {
                QsaPositionMode::MRope
            } else {
                QsaPositionMode::Text
            },
            mrope_sections: self.mrope_sections.clone(),
        }
    }

    /// Validate dimensions, QSA compatibility, and supported feature flags.
    pub fn validate(&self) -> Result<(), MtpError> {
        for (field, value) in [
            ("hidden_size", self.hidden_size),
            ("n_heads", self.n_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("rope_dim", self.rope_dim),
            ("indexer_heads", self.indexer_heads),
            ("indexer_dim", self.indexer_dim),
            ("hyper_connection_count", self.hyper_connection_count),
            ("hyper_connection_rank", self.hyper_connection_rank),
            ("n_experts", self.n_experts),
            ("top_k", self.top_k),
            ("expert_intermediate_size", self.expert_intermediate_size),
            (
                "shared_expert_intermediate_size",
                self.shared_expert_intermediate_size,
            ),
            ("vocab_size", self.vocab_size),
            ("max_context", self.max_context),
        ] {
            if value == 0 {
                return Err(MtpError::InvalidConfig {
                    field,
                    message: "must be positive".to_string(),
                });
            }
        }
        if self.vocab_size > u32::MAX as usize {
            return Err(MtpError::InvalidConfig {
                field: "vocab_size",
                message: "must fit in a u32 token id".to_string(),
            });
        }
        if self.top_k > self.n_experts {
            return Err(MtpError::InvalidConfig {
                field: "top_k",
                message: format!("top_k {} exceeds n_experts {}", self.top_k, self.n_experts),
            });
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(MtpError::InvalidConfig {
                field: "n_heads",
                message: format!(
                    "{} is not a multiple of n_kv_heads {}",
                    self.n_heads, self.n_kv_heads
                ),
            });
        }
        if !self.rope_dim.is_multiple_of(2)
            || self.rope_dim > self.head_dim
            || self.rope_dim > self.indexer_dim
        {
            return Err(MtpError::InvalidConfig {
                field: "rope_dim",
                message: format!(
                    "rope_dim {} must be even and no larger than head_dim {} and indexer_dim {}",
                    self.rope_dim, self.head_dim, self.indexer_dim
                ),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MtpError::InvalidConfig {
                field: "rope_theta",
                message: "must be finite and positive".to_string(),
            });
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(MtpError::InvalidConfig {
                field: "rms_eps",
                message: "must be finite and positive".to_string(),
            });
        }
        if self.embedding_is_rotated && !self.hidden_size.is_multiple_of(128) {
            return Err(MtpError::InvalidConfig {
                field: "embedding_is_rotated",
                message: "hidden_size must be a multiple of 128".to_string(),
            });
        }
        if self.routed_experts_rotated
            && (!self.hidden_size.is_multiple_of(128)
                || !self.expert_intermediate_size.is_multiple_of(128))
        {
            return Err(MtpError::InvalidConfig {
                field: "routed_experts_rotated",
                message: "hidden_size and expert_intermediate_size must be multiples of 128"
                    .to_string(),
            });
        }
        if let Some(sections) = &self.mrope_sections {
            validate_mrope_sections(self.rope_dim, sections).map_err(|detail| {
                MtpError::UnsupportedVariant {
                    feature: "mrope_sections",
                    detail,
                }
            })?;
        }
        self.qsa_config().validate().map_err(MtpError::from_qsa)?;
        Ok(())
    }
}

/// Typed MTP errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpError {
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    UnsupportedVariant {
        feature: &'static str,
        detail: String,
    },
    UnsupportedArchitecture {
        architecture: String,
    },
    MissingMetadata {
        key: String,
    },
    MissingTensor {
        name: String,
    },
    ShapeMismatch {
        what: String,
        expected: usize,
        actual: usize,
    },
    SizeOverflow {
        what: &'static str,
    },
    MemoryBudgetExceeded {
        what: String,
        elements: usize,
        limit: usize,
    },
    Tensor {
        name: String,
        message: String,
    },
    NonFinite {
        what: String,
        index: usize,
    },
    InvalidInput {
        what: &'static str,
        message: String,
    },
    InvalidToken {
        token: u32,
        vocab_size: usize,
    },
    ContextLengthExceeded {
        position: usize,
        tokens: usize,
        max_context: usize,
    },
    CacheConfigMismatch,
    AllocationFailed {
        what: &'static str,
        elements: usize,
    },
}

impl MtpError {
    fn from_qsa(error: QsaError) -> Self {
        match error {
            QsaError::UnsupportedVariant { feature, detail } => {
                Self::UnsupportedVariant { feature, detail }
            }
            QsaError::InvalidConfig { field, message } => Self::InvalidConfig { field, message },
            other => Self::InvalidInput {
                what: "qsa",
                message: other.to_string(),
            },
        }
    }
}

impl fmt::Display for MtpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, message } => write!(f, "invalid MTP config {field}: {message}"),
            Self::UnsupportedVariant { feature, detail } => {
                write!(f, "unsupported MTP variant ({feature}): {detail}")
            }
            Self::UnsupportedArchitecture { architecture } => {
                write!(f, "unsupported MTP architecture: {architecture}")
            }
            Self::MissingMetadata { key } => write!(f, "missing MTP metadata: {key}"),
            Self::MissingTensor { name } => write!(f, "missing MTP tensor: {name}"),
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(f, "MTP shape mismatch for {what}: expected {expected}, got {actual}"),
            Self::SizeOverflow { what } => write!(f, "MTP size overflow while computing {what}"),
            Self::MemoryBudgetExceeded {
                what,
                elements,
                limit,
            } => write!(
                f,
                "MTP load budget exceeded while loading {what}: {elements} f32 elements > {limit}"
            ),
            Self::Tensor { name, message } => write!(f, "MTP tensor {name}: {message}"),
            Self::NonFinite { what, index } => write!(f, "non-finite MTP value in {what}[{index}]"),
            Self::InvalidInput { what, message } => write!(f, "invalid MTP {what}: {message}"),
            Self::InvalidToken { token, vocab_size } => {
                write!(f, "MTP token {token} outside vocabulary size {vocab_size}")
            }
            Self::ContextLengthExceeded {
                position,
                tokens,
                max_context,
            } => write!(
                f,
                "MTP append at position {position} with {tokens} tokens exceeds max_context {max_context}"
            ),
            Self::CacheConfigMismatch => write!(f, "MTP cache does not match the layer configuration"),
            Self::AllocationFailed { what, elements } => {
                write!(f, "failed to allocate {elements} f32 elements for MTP {what}")
            }
        }
    }
}

impl std::error::Error for MtpError {}

/// Hyper-connection weights used before the attention/MLP halves and final head.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpHcWeights {
    /// Per-stream RMSNorm raw weights `[hc * D]`; forward applies `1 + w`.
    pub norm: Vec<f32>,
    /// `down` projection `[rank, hc * D]`.
    pub down: Linear,
    /// `up` projection `[hc * D, rank]`.
    pub up: Linear,
    /// `inject` projection `[hc, hc * D]`; `None` for the final mixer.
    pub inject: Option<Linear>,
}

/// Attention projection/norm weights for the MTP block (QSA layout).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpAttentionWeights {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub indexer_qk_proj: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub indexer_q_norm: Vec<f32>,
    pub indexer_k_norm: Vec<f32>,
}

/// Shared-expert weights (`mlp.shared_expert.*`).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpSharedExpertWeights {
    /// `[D]` raw sigmoid gate weight (`ffn_gate_inp_shexp.weight`).
    pub gate_inp: Vec<f32>,
    /// `[I_shared, D]`.
    pub gate_proj: Linear,
    /// `[I_shared, D]`.
    pub up_proj: Linear,
    /// `[D, I_shared]`.
    pub down_proj: Linear,
}

/// One routed expert.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpExpertWeights {
    /// `[I_moe, D]`.
    pub gate: Linear,
    /// `[I_moe, D]`.
    pub up: Linear,
    /// `[D, I_moe]`.
    pub down: Linear,
}

/// Complete scalar weights for one Qwen4 MTP layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MtpWeights {
    /// Raw embedding pre-norm weights `[D]` (forward applies `1 + w`).
    pub embed_norm: Vec<f32>,
    /// Raw flat hidden-stream pre-norm weights `[hc * D]`.
    pub hidden_norm: Vec<f32>,
    /// `fc_embedding` `[D, D]` from the embedding half of `nextn.eh_proj`.
    pub fc_embedding: Linear,
    /// `fc_hidden` `[D, D]` from the hidden-stream half of `nextn.eh_proj`.
    pub fc_hidden: Linear,
    pub attn_hc: MtpHcWeights,
    pub mlp_hc: MtpHcWeights,
    /// Final hyper-connection mixer (`inject` empty).
    pub head_mixer: MtpHcWeights,
    pub attention: MtpAttentionWeights,
    /// `[n_experts, D]`.
    pub router: Linear,
    pub shared_expert: MtpSharedExpertWeights,
    /// One entry per expert id.
    pub experts: Vec<MtpExpertWeights>,
}

/// Loader options for [`Qwen4MtpConfig::from_model`] and
/// [`Qwen4MtpWeights::from_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MtpLoadOptions {
    /// Override the model context limit for the bounded MTP cache.
    pub max_context: Option<usize>,
    /// Logical f32 element budget for loaded tensors; `None` disables the cap.
    pub max_total_elements: Option<usize>,
    /// Convert GGUF zero-centred norm weights (already `gamma = 1 + w`) back to raw
    /// `w` for this module's `1 + w` normalization.
    pub norms_include_offset: bool,
    /// Mark target embeddings as FWHT-128 rotated.
    pub embedding_is_rotated: bool,
    /// Mark routed experts as Ling FWHT-128 rotated.
    pub routed_experts_rotated: bool,
}

impl Default for Qwen4MtpLoadOptions {
    fn default() -> Self {
        Self {
            max_context: None,
            max_total_elements: Some(DEFAULT_MTP_LOAD_MAX_ELEMENTS),
            norms_include_offset: true,
            embedding_is_rotated: false,
            routed_experts_rotated: false,
        }
    }
}

/// Shared target embedding and output-head contract.
pub trait MtpSharedEmbeddingHead {
    /// Vocabulary size of the shared target output head.
    fn vocab_size(&self) -> usize;
    /// Write the target embedding row for `token` into `out` (`[hidden_size]`).
    fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), MtpError>;
    /// Write logits (`[vocab_size]`) from a mixer hidden state (`[hidden_size]`).
    fn logits(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), MtpError>;
}

/// Dense F32 shared-head adapter for tests and simple integrations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpDenseSharedHead<'a> {
    /// Row-major `[vocab_size, hidden_size]` target embedding table.
    pub embedding: &'a [f32],
    /// Row-major `[vocab_size, hidden_size]` target output head.
    pub lm_head: &'a [f32],
    pub vocab_size: usize,
    pub hidden_size: usize,
}

impl<'a> MtpDenseSharedHead<'a> {
    pub fn new(
        embedding: &'a [f32],
        lm_head: &'a [f32],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self, MtpError> {
        let expected = checked_mul("shared_head_matrix", vocab_size, hidden_size)?;
        check_len("shared_embedding", embedding.len(), expected)?;
        check_len("shared_lm_head", lm_head.len(), expected)?;
        Ok(Self {
            embedding,
            lm_head,
            vocab_size,
            hidden_size,
        })
    }
}

impl MtpSharedEmbeddingHead for MtpDenseSharedHead<'_> {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), MtpError> {
        check_len("shared_embedding_output", out.len(), self.hidden_size)?;
        if token as usize >= self.vocab_size {
            return Err(MtpError::InvalidToken {
                token,
                vocab_size: self.vocab_size,
            });
        }
        let expected = checked_mul("shared_embedding", self.vocab_size, self.hidden_size)?;
        check_len("shared_embedding", self.embedding.len(), expected)?;
        let start = (token as usize) * self.hidden_size;
        out.copy_from_slice(&self.embedding[start..start + self.hidden_size]);
        Ok(())
    }

    fn logits(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), MtpError> {
        check_len("shared_head_hidden", hidden.len(), self.hidden_size)?;
        check_len("shared_lm_head_output", out.len(), self.vocab_size)?;
        let expected = checked_mul("shared_lm_head", self.vocab_size, self.hidden_size)?;
        check_len("shared_lm_head", self.lm_head.len(), expected)?;
        for (token, output) in out.iter_mut().enumerate() {
            let row = &self.lm_head[token * self.hidden_size..(token + 1) * self.hidden_size];
            *output = dot(row, hidden);
        }
        Ok(())
    }
}

/// Owned copy of the QSA norm weights needed to replay a truncated prefix.
#[derive(Debug, Clone, PartialEq)]
struct MtpCachedNorms {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
}

impl MtpCachedNorms {
    fn from_weights(weights: &Qwen4QsaNormWeights<'_>) -> Self {
        Self {
            q_norm: weights.q_norm.to_vec(),
            k_norm: weights.k_norm.to_vec(),
            indexer_q_norm: weights.indexer_q_norm.to_vec(),
            indexer_k_norm: weights.indexer_k_norm.to_vec(),
        }
    }

    fn as_weights(&self) -> Qwen4QsaNormWeights<'_> {
        Qwen4QsaNormWeights {
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            indexer_q_norm: &self.indexer_q_norm,
            indexer_k_norm: &self.indexer_k_norm,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MtpReplayRecord {
    projections: Qwen4QsaProjections,
    position: Qwen4Position3D,
}

/// Per-layer MTP cache (MTP QSA attention cache plus replay records for
/// transactional truncation).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpCache {
    qsa: QsaCache,
    history: Vec<MtpReplayRecord>,
    /// Post-step residual streams per appended position (used by multi-layer
    /// catch-up/teacher-forced refresh to read the previous layer's output row).
    stream_history: Vec<Vec<f32>>,
    norms: Option<MtpCachedNorms>,
}

impl MtpCache {
    pub fn new(config: &Qwen4MtpConfig) -> Result<Self, MtpError> {
        config.validate()?;
        let qsa = QsaCache::new(&config.qsa_config()).map_err(MtpError::from_qsa)?;
        Ok(Self {
            qsa,
            history: Vec::new(),
            stream_history: Vec::new(),
            norms: None,
        })
    }

    /// Number of MTP attention positions already appended.
    pub fn len(&self) -> usize {
        self.qsa.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qsa.is_empty()
    }

    pub fn max_context(&self) -> usize {
        self.qsa.max_context()
    }

    pub fn reset(&mut self) {
        self.qsa.reset();
        self.history.clear();
        self.stream_history.clear();
        self.norms = None;
    }

    /// Roll the cache back to exactly `len` appended positions.
    ///
    /// The QSA cache is rebuilt deterministically by replaying the stored
    /// single-token projection records through [`Qwen4Qsa::forward_projected`].
    /// This is the transactional rollback primitive used after a speculative
    /// mismatch (all positions at/after the first mismatch are discarded).
    pub fn truncate(&mut self, len: usize) -> Result<(), MtpError> {
        let current = self.qsa.len();
        if len > current {
            return Err(MtpError::InvalidInput {
                what: "cache_truncate",
                message: format!("cannot truncate cache length {current} to {len}"),
            });
        }
        if len == current {
            return Ok(());
        }
        if len == 0 {
            self.reset();
            return Ok(());
        }
        if self.history.len() != current || self.stream_history.len() != current {
            return Err(MtpError::InvalidInput {
                what: "cache_truncate",
                message: format!(
                    "replay history lengths ({}, {}) do not match cache length {current}",
                    self.history.len(),
                    self.stream_history.len()
                ),
            });
        }
        let norms = self.norms.clone().ok_or_else(|| MtpError::InvalidInput {
            what: "cache_truncate",
            message: "cache has no stored QSA norms for replay".to_string(),
        })?;
        let block = Qwen4Qsa::new(self.qsa.config().clone()).map_err(MtpError::from_qsa)?;
        let mut rebuilt = block.new_cache().map_err(MtpError::from_qsa)?;
        let norms_weights = norms.as_weights();
        for record in &self.history[..len] {
            block
                .forward_projected_at(
                    &norms_weights,
                    &record.projections,
                    std::slice::from_ref(&record.position),
                    &mut rebuilt,
                )
                .map_err(MtpError::from_qsa)?;
        }
        self.qsa = rebuilt;
        self.history.truncate(len);
        self.stream_history.truncate(len);
        Ok(())
    }

    /// Post-step residual streams appended at `position`, if cached.
    pub fn streams_at(&self, position: usize) -> Option<&[f32]> {
        self.stream_history.get(position).map(Vec::as_slice)
    }

    /// 3D M-RoPE position cached for `position`, if present.
    pub fn position_at(&self, position: usize) -> Option<Qwen4Position3D> {
        self.qsa.position_at(position)
    }

    /// Cached per-token 3D positions (length == [`MtpCache::len`]).
    pub fn positions(&self) -> &[Qwen4Position3D] {
        self.qsa.positions()
    }

    /// Read-only access to the underlying QSA cache (for diagnostics/tests).
    pub fn qsa_cache(&self) -> &QsaCache {
        &self.qsa
    }
}

/// Result of one MTP draft step.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpStepOutput {
    /// MTP residual streams `[hc * D]` after attention and MLP injection.
    pub streams: Vec<f32>,
    /// Full target-head logits for the drafted next token.
    pub logits: Vec<f32>,
    /// Greedy token (lowest token id wins ties).
    pub greedy_token: u32,
    /// Softmax probability of `greedy_token` over the full vocabulary.
    pub top1_probability: f32,
}

/// One chained draft token and its confidence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpDraft {
    pub token: u32,
    pub top1_probability: f32,
}

/// Greedy speculative verification outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpVerification {
    /// Number of leading draft tokens accepted.
    pub accepted: usize,
    /// Accepted draft prefix followed by the verifier's correction/bonus token.
    pub emitted: Vec<u32>,
    /// True when every draft token was accepted and `emitted.last()` is the bonus token.
    pub all_accepted: bool,
}

/// Bounded scalar Qwen4 MTP layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Mtp {
    config: Qwen4MtpConfig,
    qsa: Qwen4Qsa,
}

impl Qwen4Mtp {
    pub fn new(config: Qwen4MtpConfig) -> Result<Self, MtpError> {
        config.validate()?;
        let qsa = Qwen4Qsa::new(config.qsa_config()).map_err(MtpError::from_qsa)?;
        Ok(Self { config, qsa })
    }

    /// Reference Qwen4-35B-A3B MTP geometry with a 32K cache bound.
    pub fn qwen4_default() -> Result<Self, MtpError> {
        Self::new(Qwen4MtpConfig::default())
    }

    pub fn config(&self) -> &Qwen4MtpConfig {
        &self.config
    }

    pub fn new_cache(&self) -> Result<MtpCache, MtpError> {
        MtpCache::new(&self.config)
    }

    /// Run one MTP draft step for `(target_streams, token)` at the next contiguous
    /// cache position, sharing `head` for target embedding and target lm_head.
    ///
    /// On success the cache advances by one position. On failure the cache is left
    /// unchanged.
    pub fn forward_step(
        &self,
        weights: &Qwen4MtpWeights,
        head: &dyn MtpSharedEmbeddingHead,
        target_streams: &[f32],
        token: u32,
        cache: &mut MtpCache,
    ) -> Result<MtpStepOutput, MtpError> {
        self.forward_step_at(
            weights,
            head,
            target_streams,
            token,
            Qwen4Position3D::text(cache.len()),
            cache,
        )
    }

    /// Like [`Qwen4Mtp::forward_step`], but attaches an explicit 3D M-RoPE
    /// position to the appended cache row. Configs without `mrope_sections`
    /// accept only text positions (all streams equal the cache length).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_at(
        &self,
        weights: &Qwen4MtpWeights,
        head: &dyn MtpSharedEmbeddingHead,
        target_streams: &[f32],
        token: u32,
        mrope_position: Qwen4Position3D,
        cache: &mut MtpCache,
    ) -> Result<MtpStepOutput, MtpError> {
        let config = &self.config;
        if cache.qsa.config() != self.qsa.config() {
            return Err(MtpError::CacheConfigMismatch);
        }
        validate_weights(config, weights)?;
        let hc_dim = checked_mul("hc_dim", config.hyper_connection_count, config.hidden_size)?;
        check_len("target_streams", target_streams.len(), hc_dim)?;
        ensure_finite("target_streams", target_streams)?;
        if head.vocab_size() != config.vocab_size {
            return Err(MtpError::ShapeMismatch {
                what: "shared_head_vocab".to_string(),
                expected: config.vocab_size,
                actual: head.vocab_size(),
            });
        }
        if token as usize >= config.vocab_size {
            return Err(MtpError::InvalidToken {
                token,
                vocab_size: config.vocab_size,
            });
        }
        let position = cache.len();
        if position >= config.max_context {
            return Err(MtpError::ContextLengthExceeded {
                position,
                tokens: 1,
                max_context: config.max_context,
            });
        }
        if config.mrope_sections.is_none()
            && (!mrope_position.is_text() || mrope_position.temporal != position)
        {
            return Err(MtpError::UnsupportedVariant {
                feature: "position_mode",
                detail: format!(
                    "non-text MTP position (temporal={}, height={}, width={}) requires rope.dimension_sections (cache position {position})",
                    mrope_position.temporal, mrope_position.height, mrope_position.width
                ),
            });
        }
        let mut local_cache = cache.clone();
        let output = self.forward_step_inner(
            weights,
            head,
            target_streams,
            token,
            mrope_position,
            &mut local_cache,
        )?;
        *cache = local_cache;
        Ok(output)
    }

    fn forward_step_inner(
        &self,
        weights: &Qwen4MtpWeights,
        head: &dyn MtpSharedEmbeddingHead,
        target_streams: &[f32],
        token: u32,
        position: Qwen4Position3D,
        cache: &mut MtpCache,
    ) -> Result<MtpStepOutput, MtpError> {
        let config = &self.config;
        let dim = config.hidden_size;
        let hc = config.hyper_connection_count;
        let hc_dim = hc * dim;
        let eps = config.rms_eps;

        let mut embedding = alloc_zeroed_f32("embedding", dim)?;
        head.embedding(token, &mut embedding)?;
        ensure_finite("embedding", &embedding)?;
        if config.embedding_is_rotated {
            fwht128_in_place(&mut embedding)?;
        }
        let mut en = alloc_zeroed_f32("embed_norm", dim)?;
        rms_norm_1pw_into(&embedding, &weights.embed_norm, eps, &mut en);
        let mut e2 = alloc_zeroed_f32("e2", dim)?;
        linear_forward_into(&weights.fc_embedding, &en, &mut e2)?;

        let mut hn = alloc_zeroed_f32("hidden_norm", hc_dim)?;
        rms_norm_1pw_into(target_streams, &weights.hidden_norm, eps, &mut hn);
        let mut streams = alloc_zeroed_f32("mtp_streams", hc_dim)?;
        for stream in 0..hc {
            let source = &hn[stream * dim..(stream + 1) * dim];
            let destination = &mut streams[stream * dim..(stream + 1) * dim];
            linear_forward_into(&weights.fc_hidden, source, destination)?;
            for (value, &embedding_value) in destination.iter_mut().zip(&e2) {
                *value += embedding_value;
            }
        }

        let (attn_x, attn_raw) = hc_read(&weights.attn_hc, &streams, config, true)?;
        let q_out_width = checked_mul(
            "attention_q_projection",
            checked_mul("attention_q_heads", config.n_heads, 2)?,
            config.head_dim,
        )?;
        let kv_width = checked_mul("attention_kv_width", config.n_kv_heads, config.head_dim)?;
        let indexer_width = checked_mul(
            "indexer_projection",
            config.indexer_heads + 1,
            config.indexer_dim,
        )?;
        let mut q_proj = alloc_zeroed_f32("attention_q_projection", q_out_width)?;
        let mut k_proj = alloc_zeroed_f32("attention_k_projection", kv_width)?;
        let mut v_proj = alloc_zeroed_f32("attention_v_projection", kv_width)?;
        let mut indexer_proj = alloc_zeroed_f32("indexer_projection", indexer_width)?;
        linear_forward_into(&weights.attention.q_proj, &attn_x, &mut q_proj)?;
        linear_forward_into(&weights.attention.k_proj, &attn_x, &mut k_proj)?;
        linear_forward_into(&weights.attention.v_proj, &attn_x, &mut v_proj)?;
        linear_forward_into(
            &weights.attention.indexer_qk_proj,
            &attn_x,
            &mut indexer_proj,
        )?;
        let projections = Qwen4QsaProjections {
            tokens: 1,
            q: q_proj,
            k: k_proj,
            v: v_proj,
            indexer_qk: indexer_proj,
        };
        let qsa_norms = Qwen4QsaNormWeights {
            q_norm: &weights.attention.q_norm,
            k_norm: &weights.attention.k_norm,
            indexer_q_norm: &weights.attention.indexer_q_norm,
            indexer_k_norm: &weights.attention.indexer_k_norm,
        };
        let attn_out = self
            .qsa
            .forward_projected_at(
                &qsa_norms,
                &projections,
                std::slice::from_ref(&position),
                &mut cache.qsa,
            )
            .map_err(MtpError::from_qsa)?;
        if cache.norms.is_none() {
            cache.norms = Some(MtpCachedNorms::from_weights(&qsa_norms));
        }
        cache.history.push(MtpReplayRecord {
            projections,
            position,
        });
        let mut attn_y = alloc_zeroed_f32("attention_o_projection", dim)?;
        linear_forward_into(&weights.attention.o_proj, &attn_out, &mut attn_y)?;
        hc_inject(&mut streams, &attn_y, &attn_raw, hc, dim)?;

        let (mlp_x, mlp_raw) = hc_read(&weights.mlp_hc, &streams, config, true)?;
        let mut mlp_y = alloc_zeroed_f32("mlp_output", dim)?;

        let mut router_logits = alloc_zeroed_f32("router_logits", config.n_experts)?;
        linear_forward_into(&weights.router, &mlp_x, &mut router_logits)?;
        let router_probs = softmax(&router_logits)?;
        let mut ordered: Vec<usize> = (0..config.n_experts).collect();
        ordered.sort_by(|&a, &b| {
            router_probs[b]
                .total_cmp(&router_probs[a])
                .then_with(|| a.cmp(&b))
        });
        ordered.truncate(config.top_k);
        let chosen_sum: f32 = ordered.iter().map(|&index| router_probs[index]).sum();
        for &expert_index in &ordered {
            let weight = if config.norm_topk {
                if chosen_sum > 0.0 {
                    router_probs[expert_index] / chosen_sum
                } else {
                    0.0
                }
            } else {
                router_probs[expert_index]
            };
            let expert =
                weights
                    .experts
                    .get(expert_index)
                    .ok_or_else(|| MtpError::ShapeMismatch {
                        what: "routed_experts".to_string(),
                        expected: config.n_experts,
                        actual: weights.experts.len(),
                    })?;
            let expert_y = expert_forward(expert, &mlp_x, config)?;
            for (sum, &value) in mlp_y.iter_mut().zip(&expert_y) {
                *sum += weight * value;
            }
        }

        let shared = &weights.shared_expert;
        let mut shared_gate = alloc_zeroed_f32(
            "shared_expert_gate_proj",
            config.shared_expert_intermediate_size,
        )?;
        let mut shared_up = alloc_zeroed_f32(
            "shared_expert_up_proj",
            config.shared_expert_intermediate_size,
        )?;
        linear_forward_into(&shared.gate_proj, &mlp_x, &mut shared_gate)?;
        linear_forward_into(&shared.up_proj, &mlp_x, &mut shared_up)?;
        let mut shared_mid = alloc_zeroed_f32(
            "shared_expert_activation",
            config.shared_expert_intermediate_size,
        )?;
        for (index, value) in shared_mid.iter_mut().enumerate() {
            *value = silu(shared_gate[index]) * shared_up[index];
        }
        let mut shared_y = alloc_zeroed_f32("shared_expert_down", dim)?;
        linear_forward_into(&shared.down_proj, &shared_mid, &mut shared_y)?;
        let shared_weight = sigmoid(dot(&shared.gate_inp, &mlp_x));
        for (sum, &value) in mlp_y.iter_mut().zip(&shared_y) {
            *sum += shared_weight * value;
        }
        hc_inject(&mut streams, &mlp_y, &mlp_raw, hc, dim)?;

        let (head_x, _) = hc_read(&weights.head_mixer, &streams, config, false)?;
        let mut logits = alloc_zeroed_f32("logits", config.vocab_size)?;
        head.logits(&head_x, &mut logits)?;
        ensure_finite("logits", &logits)?;
        let (greedy_token, top1_probability) = greedy_and_probability(&logits)?;
        cache.stream_history.push(streams.clone());
        Ok(MtpStepOutput {
            streams,
            logits,
            greedy_token,
            top1_probability,
        })
    }

    /// Chain up to `drafts` MTP draft tokens from `(initial_streams, initial_token)`.
    ///
    /// Each next step consumes the previous step's streams and drafted token. The
    /// shared target embedding/head is used at every step. The cache is updated
    /// atomically on success.
    pub fn draft_tokens(
        &self,
        weights: &Qwen4MtpWeights,
        head: &dyn MtpSharedEmbeddingHead,
        initial_streams: &[f32],
        initial_token: u32,
        drafts: usize,
        cache: &mut MtpCache,
    ) -> Result<Vec<MtpDraft>, MtpError> {
        let start = cache.len();
        let positions: Vec<Qwen4Position3D> =
            (start..start + drafts).map(Qwen4Position3D::text).collect();
        self.draft_tokens_with_positions(
            weights,
            head,
            initial_streams,
            initial_token,
            &positions,
            cache,
        )
    }

    /// Chain one MTP draft token per explicit 3D M-RoPE position. The cache is
    /// updated atomically on success.
    pub fn draft_tokens_with_positions(
        &self,
        weights: &Qwen4MtpWeights,
        head: &dyn MtpSharedEmbeddingHead,
        initial_streams: &[f32],
        initial_token: u32,
        positions: &[Qwen4Position3D],
        cache: &mut MtpCache,
    ) -> Result<Vec<MtpDraft>, MtpError> {
        let drafts = positions.len();
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let end = cache
            .len()
            .checked_add(drafts)
            .ok_or(MtpError::SizeOverflow {
                what: "draft_chain",
            })?;
        if end > self.config.max_context {
            return Err(MtpError::ContextLengthExceeded {
                position: cache.len(),
                tokens: drafts,
                max_context: self.config.max_context,
            });
        }
        validate_weights(&self.config, weights)?;
        let hc_dim = checked_mul(
            "hc_dim",
            self.config.hyper_connection_count,
            self.config.hidden_size,
        )?;
        check_len("initial_streams", initial_streams.len(), hc_dim)?;
        ensure_finite("initial_streams", initial_streams)?;
        let mut working = cache.clone();
        let mut streams = initial_streams.to_vec();
        let mut token = initial_token;
        let mut result = Vec::with_capacity(drafts);
        for &position in positions {
            let step =
                self.forward_step_at(weights, head, &streams, token, position, &mut working)?;
            result.push(MtpDraft {
                token: step.greedy_token,
                top1_probability: step.top1_probability,
            });
            streams = step.streams;
            token = step.greedy_token;
        }
        *cache = working;
        Ok(result)
    }
}

fn validate_weights(config: &Qwen4MtpConfig, weights: &Qwen4MtpWeights) -> Result<(), MtpError> {
    let dim = config.hidden_size;
    let hc_dim = checked_mul("hc_dim", config.hyper_connection_count, dim)?;
    let rank = config.hyper_connection_rank;
    let hc = config.hyper_connection_count;
    let q_out = checked_mul(
        "attention_q_projection",
        checked_mul("attention_q_heads", config.n_heads, 2)?,
        config.head_dim,
    )?;
    let kv_out = checked_mul("attention_kv_width", config.n_kv_heads, config.head_dim)?;
    let attn_out = checked_mul("attention_output_width", config.n_heads, config.head_dim)?;
    let ix_out = checked_mul(
        "indexer_projection",
        config.indexer_heads + 1,
        config.indexer_dim,
    )?;
    check_len("embed_norm", weights.embed_norm.len(), dim)?;
    check_len("hidden_norm", weights.hidden_norm.len(), hc_dim)?;
    check_linear("fc_embedding", &weights.fc_embedding, dim, dim)?;
    check_linear("fc_hidden", &weights.fc_hidden, dim, dim)?;
    validate_hc("attn_hc", &weights.attn_hc, rank, hc, hc_dim, true)?;
    validate_hc("mlp_hc", &weights.mlp_hc, rank, hc, hc_dim, true)?;
    validate_hc("head_mixer", &weights.head_mixer, rank, hc, hc_dim, false)?;
    let attention = &weights.attention;
    check_linear("attention.q_proj", &attention.q_proj, q_out, dim)?;
    check_linear("attention.k_proj", &attention.k_proj, kv_out, dim)?;
    check_linear("attention.v_proj", &attention.v_proj, kv_out, dim)?;
    check_linear("attention.o_proj", &attention.o_proj, dim, attn_out)?;
    check_linear(
        "attention.indexer_qk_proj",
        &attention.indexer_qk_proj,
        ix_out,
        dim,
    )?;
    check_len("attention.q_norm", attention.q_norm.len(), config.head_dim)?;
    check_len("attention.k_norm", attention.k_norm.len(), config.head_dim)?;
    check_len(
        "attention.indexer_q_norm",
        attention.indexer_q_norm.len(),
        config.indexer_dim,
    )?;
    check_len(
        "attention.indexer_k_norm",
        attention.indexer_k_norm.len(),
        config.indexer_dim,
    )?;
    check_linear("router", &weights.router, config.n_experts, dim)?;
    let shared = &weights.shared_expert;
    check_len("shared_expert.gate_inp", shared.gate_inp.len(), dim)?;
    let shared_ff = config.shared_expert_intermediate_size;
    check_linear("shared_expert.gate_proj", &shared.gate_proj, shared_ff, dim)?;
    check_linear("shared_expert.up_proj", &shared.up_proj, shared_ff, dim)?;
    check_linear("shared_expert.down_proj", &shared.down_proj, dim, shared_ff)?;
    check_len("experts", weights.experts.len(), config.n_experts)?;
    let expert_ff = config.expert_intermediate_size;
    for (index, expert) in weights.experts.iter().enumerate() {
        check_linear(
            &format!("experts[{index}].gate"),
            &expert.gate,
            expert_ff,
            dim,
        )?;
        check_linear(&format!("experts[{index}].up"), &expert.up, expert_ff, dim)?;
        check_linear(
            &format!("experts[{index}].down"),
            &expert.down,
            dim,
            expert_ff,
        )?;
    }
    Ok(())
}

fn validate_hc(
    name: &str,
    hc: &MtpHcWeights,
    rank: usize,
    hc_count: usize,
    hc_dim: usize,
    expect_inject: bool,
) -> Result<(), MtpError> {
    check_len(&format!("{name}.norm"), hc.norm.len(), hc_dim)?;
    check_linear(&format!("{name}.down"), &hc.down, rank, hc_dim)?;
    check_linear(&format!("{name}.up"), &hc.up, hc_dim, rank)?;
    if expect_inject {
        let inject = hc.inject.as_ref().ok_or_else(|| MtpError::ShapeMismatch {
            what: format!("{name}.inject"),
            expected: hc_count.saturating_mul(hc_dim),
            actual: 0,
        })?;
        check_linear(&format!("{name}.inject"), inject, hc_count, hc_dim)?;
    } else if let Some(inject) = &hc.inject {
        return Err(MtpError::ShapeMismatch {
            what: format!("{name}.inject"),
            expected: 0,
            actual: inject.out_features().saturating_mul(inject.in_features()),
        });
    }
    Ok(())
}

fn hc_read(
    weights: &MtpHcWeights,
    streams: &[f32],
    config: &Qwen4MtpConfig,
    need_inject: bool,
) -> Result<(Vec<f32>, Vec<f32>), MtpError> {
    let dim = config.hidden_size;
    let hc = config.hyper_connection_count;
    let hc_dim = hc * dim;
    let rank = config.hyper_connection_rank;
    let mut hn = alloc_zeroed_f32("hc_norm", hc_dim)?;
    for stream in 0..hc {
        let source = &streams[stream * dim..(stream + 1) * dim];
        let norm_weight = &weights.norm[stream * dim..(stream + 1) * dim];
        let destination = &mut hn[stream * dim..(stream + 1) * dim];
        rms_norm_1pw_into(source, norm_weight, config.rms_eps, destination);
    }
    let mut down = alloc_zeroed_f32("hc_down", rank)?;
    linear_forward_into(&weights.down, &hn, &mut down)?;
    let inv_hc = 1.0f32 / hc as f32;
    for value in &mut down {
        *value = silu(*value * inv_hc);
    }
    let mut up = alloc_zeroed_f32("hc_up", hc_dim)?;
    linear_forward_into(&weights.up, &down, &mut up)?;
    let mut x = alloc_zeroed_f32("hc_mix", dim)?;
    for stream in 0..hc {
        let base = stream * dim;
        for index in 0..dim {
            x[index] += sigmoid(up[base + index]) * hn[base + index];
        }
    }
    let scale = 1.0f32 / hc as f32;
    for value in &mut x {
        *value *= scale;
    }
    let raw = if need_inject {
        let inject = weights
            .inject
            .as_ref()
            .ok_or_else(|| MtpError::InvalidInput {
                what: "hc_inject",
                message: "hyper-connection inject weights are missing".to_string(),
            })?;
        let mut raw = alloc_zeroed_f32("hc_inject", hc)?;
        linear_forward_into(inject, &hn, &mut raw)?;
        raw
    } else {
        Vec::new()
    };
    Ok((x, raw))
}

fn hc_inject(
    streams: &mut [f32],
    y: &[f32],
    raw: &[f32],
    hc: usize,
    dim: usize,
) -> Result<(), MtpError> {
    check_len("hc_inject_raw", raw.len(), hc)?;
    check_len("hc_inject_y", y.len(), dim)?;
    let inv_hc = 1.0f32 / hc as f32;
    for stream in 0..hc {
        let weight = 2.0f32 * sigmoid(raw[stream] * inv_hc);
        let destination = &mut streams[stream * dim..(stream + 1) * dim];
        for (value, &injected) in destination.iter_mut().zip(y) {
            *value += injected * weight;
        }
    }
    Ok(())
}

fn expert_forward(
    expert: &MtpExpertWeights,
    x: &[f32],
    config: &Qwen4MtpConfig,
) -> Result<Vec<f32>, MtpError> {
    let dim = config.hidden_size;
    let width = config.expert_intermediate_size;
    let mut rotated_input;
    let input = if config.routed_experts_rotated {
        rotated_input = x.to_vec();
        fwht128_in_place(&mut rotated_input)?;
        rotated_input.as_slice()
    } else {
        x
    };
    let mut gate = alloc_zeroed_f32("expert_gate", width)?;
    let mut up = alloc_zeroed_f32("expert_up", width)?;
    linear_forward_into(&expert.gate, input, &mut gate)?;
    linear_forward_into(&expert.up, input, &mut up)?;
    let mut mid = alloc_zeroed_f32("expert_activation", width)?;
    for (index, value) in mid.iter_mut().enumerate() {
        *value = silu(gate[index]) * up[index];
    }
    if config.routed_experts_rotated {
        fwht128_in_place(&mut mid)?;
    }
    let mut output = alloc_zeroed_f32("expert_down", dim)?;
    linear_forward_into(&expert.down, &mid, &mut output)?;
    Ok(output)
}

fn fwht128_in_place(values: &mut [f32]) -> Result<(), MtpError> {
    if !values.len().is_multiple_of(128) {
        return Err(MtpError::InvalidInput {
            what: "fwht128",
            message: format!("length {} is not a multiple of 128", values.len()),
        });
    }
    let scale = 1.0f32 / 128.0f32.sqrt();
    for block in values.as_chunks_mut::<128>().0 {
        let mut half = 1;
        while half < 128 {
            let step = half * 2;
            for start in (0..128).step_by(step) {
                for offset in 0..half {
                    let a = block[start + offset];
                    let b = block[start + offset + half];
                    block[start + offset] = a + b;
                    block[start + offset + half] = a - b;
                }
            }
            half = step;
        }
        for value in block.iter_mut() {
            *value *= scale;
        }
    }
    Ok(())
}

fn softmax(logits: &[f32]) -> Result<Vec<f32>, MtpError> {
    if logits.is_empty() {
        return Err(MtpError::InvalidInput {
            what: "softmax",
            message: "empty logits".to_string(),
        });
    }
    ensure_finite("softmax_logits", logits).map_err(|error| match error {
        MtpError::NonFinite { index, .. } => MtpError::NonFinite {
            what: "softmax_logits".to_string(),
            index,
        },
        other => other,
    })?;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exp = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &value in logits {
        let value = (value - max).exp();
        exp.push(value);
        sum += value;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(MtpError::InvalidInput {
            what: "softmax",
            message: "normalization sum is not finite/positive".to_string(),
        });
    }
    for value in &mut exp {
        *value /= sum;
    }
    Ok(exp)
}

/// Stable greedy argmax (lowest token id on ties) plus its full-vocabulary softmax
/// probability.
pub fn argmax_and_probability(logits: &[f32]) -> Result<(u32, f32), MtpError> {
    greedy_and_probability(logits)
}

fn greedy_and_probability(logits: &[f32]) -> Result<(u32, f32), MtpError> {
    if logits.is_empty() {
        return Err(MtpError::InvalidInput {
            what: "logits",
            message: "empty vocabulary".to_string(),
        });
    }
    if logits.len() > u32::MAX as usize {
        return Err(MtpError::InvalidInput {
            what: "logits",
            message: "vocabulary exceeds u32".to_string(),
        });
    }
    ensure_finite("logits", logits)?;
    let mut best_index = 0usize;
    let mut best = logits[0];
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if value > best {
            best = value;
            best_index = index;
        }
    }
    let mut sum = 0.0f32;
    for &value in logits {
        sum += (value - best).exp();
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Err(MtpError::InvalidInput {
            what: "probability",
            message: "softmax sum is not finite/positive".to_string(),
        });
    }
    Ok((best_index as u32, 1.0 / sum))
}

/// Verify greedy draft tokens against verifier greedy predictions for each draft slot
/// plus the bonus token (so `target_greedy.len() == drafts.len() + 1`).
pub fn verify_greedy(
    draft_tokens: &[u32],
    target_greedy: &[u32],
) -> Result<MtpVerification, MtpError> {
    let expected = draft_tokens
        .len()
        .checked_add(1)
        .ok_or(MtpError::SizeOverflow {
            what: "verify_greedy",
        })?;
    check_len("target_greedy", target_greedy.len(), expected)?;
    let mut accepted = 0usize;
    for (&draft, &target) in draft_tokens.iter().zip(target_greedy.iter()) {
        if draft == target {
            accepted += 1;
        } else {
            break;
        }
    }
    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft_tokens[..accepted]);
    emitted.push(target_greedy[accepted]);
    Ok(MtpVerification {
        accepted,
        emitted,
        all_accepted: accepted == draft_tokens.len(),
    })
}

/// Acceptance probability `min(1, target_prob / draft_prob)` for a drafted token.
pub fn rejection_accept_probability(target_prob: f32, draft_prob: f32) -> Result<f32, MtpError> {
    if !target_prob.is_finite() || target_prob < 0.0 {
        return Err(MtpError::InvalidInput {
            what: "target_probability",
            message: "must be finite and nonnegative".to_string(),
        });
    }
    if !draft_prob.is_finite() || draft_prob <= 0.0 {
        return Err(MtpError::InvalidInput {
            what: "draft_probability",
            message: "must be finite and positive".to_string(),
        });
    }
    Ok((target_prob / draft_prob).min(1.0))
}

/// Positive residual distribution used to resample after a rejected draft:
/// `normalize(max(target - draft, 0))`. Inputs are normalized internally, so raw
/// nonnegative weights are accepted.
pub fn residual_distribution(target: &[f32], draft: &[f32]) -> Result<Vec<f32>, MtpError> {
    if target.len() != draft.len() {
        return Err(MtpError::ShapeMismatch {
            what: "residual_distribution".to_string(),
            expected: target.len(),
            actual: draft.len(),
        });
    }
    if target.is_empty() {
        return Err(MtpError::InvalidInput {
            what: "residual_distribution",
            message: "empty distribution".to_string(),
        });
    }
    ensure_finite("target_distribution", target)?;
    ensure_finite("draft_distribution", draft)?;
    let target_sum: f32 = target.iter().copied().sum();
    let draft_sum: f32 = draft.iter().copied().sum();
    if target_sum <= 0.0 || draft_sum <= 0.0 {
        return Err(MtpError::InvalidInput {
            what: "residual_distribution",
            message: "distributions must have positive finite mass".to_string(),
        });
    }
    let mut residual = Vec::with_capacity(target.len());
    let mut sum = 0.0f32;
    for (&target_value, &draft_value) in target.iter().zip(draft) {
        if target_value < 0.0 || draft_value < 0.0 {
            return Err(MtpError::InvalidInput {
                what: "residual_distribution",
                message: "probabilities must be nonnegative".to_string(),
            });
        }
        let value = (target_value / target_sum - draft_value / draft_sum).max(0.0);
        residual.push(value);
        sum += value;
    }
    if sum > 0.0 {
        for value in &mut residual {
            *value /= sum;
        }
    }
    Ok(residual)
}

struct LoadBudget {
    used: usize,
    limit: Option<usize>,
}

impl LoadBudget {
    fn new(limit: Option<usize>) -> Self {
        Self { used: 0, limit }
    }

    fn reserve(&mut self, what: &str, elements: usize) -> Result<(), MtpError> {
        let next = self
            .used
            .checked_add(elements)
            .ok_or(MtpError::SizeOverflow {
                what: "load_budget",
            })?;
        if let Some(limit) = self.limit {
            if next > limit {
                return Err(MtpError::MemoryBudgetExceeded {
                    what: what.to_string(),
                    elements: next,
                    limit,
                });
            }
        }
        self.used = next;
        Ok(())
    }
}

fn mtp_block_index(model: &dyn Qwen4ModelMetadata, layer_index: usize) -> Result<usize, MtpError> {
    let architecture = model.architecture();
    if architecture.architecture != "qwen4exp" {
        return Err(MtpError::UnsupportedArchitecture {
            architecture: architecture.architecture.clone(),
        });
    }
    let block_count = architecture
        .block_count
        .ok_or_else(|| MtpError::MissingMetadata {
            key: format!("{}.block_count", architecture.architecture),
        })?;
    let nextn = architecture
        .nextn_predict_layers
        .ok_or_else(|| MtpError::MissingMetadata {
            key: format!("{}.nextn_predict_layers", architecture.architecture),
        })?;
    if nextn == 0 {
        return Err(MtpError::UnsupportedVariant {
            feature: "nextn_predict_layers",
            detail: "model declares no MTP/next-N layer".to_string(),
        });
    }
    if layer_index as u64 >= nextn {
        return Err(MtpError::InvalidConfig {
            field: "layer_index",
            message: format!("MTP layer index {layer_index} outside nextn_predict_layers={nextn}"),
        });
    }
    let trunk = block_count
        .checked_sub(nextn)
        .ok_or_else(|| MtpError::InvalidConfig {
            field: "nextn_predict_layers",
            message: format!("nextn_predict_layers={nextn} exceeds block_count={block_count}"),
        })?;
    let block = trunk
        .checked_add(layer_index as u64)
        .ok_or(MtpError::SizeOverflow {
            what: "mtp_block_index",
        })?;
    usize::try_from(block).map_err(|_| MtpError::SizeOverflow {
        what: "mtp_block_index",
    })
}

fn metadata_u64(model: &dyn Qwen4ModelMetadata, key: &str) -> Result<u64, MtpError> {
    model
        .metadata()
        .get(key)
        .and_then(|value| value.as_u64())
        .ok_or_else(|| MtpError::MissingMetadata {
            key: key.to_string(),
        })
}

fn metadata_usize(model: &dyn Qwen4ModelMetadata, key: &str) -> Result<usize, MtpError> {
    let value = metadata_u64(model, key)?;
    usize::try_from(value).map_err(|_| MtpError::SizeOverflow {
        what: "metadata_dimension",
    })
}

fn required_arch_dim(
    value: Option<u64>,
    key: &str,
    field: &'static str,
) -> Result<usize, MtpError> {
    let value = value.ok_or_else(|| MtpError::MissingMetadata {
        key: key.to_string(),
    })?;
    usize::try_from(value).map_err(|_| MtpError::SizeOverflow { what: field })
}

fn parse_mrope_sections(
    model: &dyn Qwen4ModelMetadata,
    prefix: &str,
    rope_dim: usize,
) -> Result<Option<Vec<usize>>, MtpError> {
    let key = format!("{prefix}rope.dimension_sections");
    let Some(value) = model.metadata().get(&key) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(MtpError::InvalidConfig {
            field: "mrope_sections",
            message: format!("{key} must be an integer array"),
        });
    };
    let Some(items) = array.as_i64s() else {
        return Err(MtpError::InvalidConfig {
            field: "mrope_sections",
            message: format!("{key} elements must be integers"),
        });
    };
    let mut sections = Vec::with_capacity(items.len());
    for item in &items {
        let value = usize::try_from(*item).map_err(|_| MtpError::InvalidConfig {
            field: "mrope_sections",
            message: format!("{key} has negative or overflowing element {item}"),
        })?;
        sections.push(value);
    }
    validate_mrope_sections(rope_dim, &sections).map_err(|detail| {
        MtpError::UnsupportedVariant {
            feature: "mrope_sections",
            detail: format!("{key}={items:?}: {detail}"),
        }
    })?;
    Ok(Some(sections))
}

impl Qwen4MtpConfig {
    /// Build an MTP configuration from a loaded Qwen4exp model's metadata.
    ///
    /// `layer_index` is relative to the `nextn_predict_layers` tail (`0` is the first
    /// MTP layer, `blk.<trunk>.` for an in-file MTP block or standalone sidecar).
    pub fn from_model(
        model: &Model,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<Self, MtpError> {
        Self::from_source(model, layer_index, options)
    }

    pub(crate) fn from_source(
        model: &dyn Qwen4ModelMetadata,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<Self, MtpError> {
        let architecture = model.architecture();
        let block = mtp_block_index(model, layer_index)?;
        let prefix = format!("{}.", architecture.architecture);
        let hidden_size = required_arch_dim(
            architecture.embedding_length,
            &format!("{prefix}embedding_length"),
            "hidden_size",
        )?;
        let n_heads = required_arch_dim(
            architecture.head_count,
            &format!("{prefix}attention.head_count"),
            "n_heads",
        )?;
        let n_kv_heads = required_arch_dim(
            architecture.head_count_kv,
            &format!("{prefix}attention.head_count_kv"),
            "n_kv_heads",
        )?;
        let head_dim = required_arch_dim(
            architecture.key_length,
            &format!("{prefix}attention.key_length"),
            "head_dim",
        )?;
        let value_dim = required_arch_dim(
            architecture.value_length,
            &format!("{prefix}attention.value_length"),
            "head_dim",
        )?;
        if value_dim != head_dim {
            return Err(MtpError::UnsupportedVariant {
                feature: "value_length",
                detail: format!(
                    "value_length={value_dim} differs from key_length={head_dim}; this block uses one head width"
                ),
            });
        }
        let rope_dim = required_arch_dim(
            architecture.rope_dimension_count,
            &format!("{prefix}rope.dimension_count"),
            "rope_dim",
        )?;
        let rope_theta = architecture.rope_freq_base.unwrap_or(10_000_000.0);
        let mrope_sections = parse_mrope_sections(model, &prefix, rope_dim)?;
        let rms_eps = architecture
            .rms_eps
            .ok_or_else(|| MtpError::MissingMetadata {
                key: format!("{prefix}attention.layer_norm_rms_epsilon"),
            })?;
        let rms_eps = rms_eps as f32;
        let indexer_heads = required_arch_dim(
            architecture.attention_indexer_head_count,
            &format!("{prefix}attention.indexer.head_count"),
            "indexer_heads",
        )?;
        let indexer_dim = required_arch_dim(
            architecture.attention_indexer_key_length,
            &format!("{prefix}attention.indexer.key_length"),
            "indexer_dim",
        )?;
        let indexer_top_k = required_arch_dim(
            architecture.attention_indexer_top_k,
            &format!("{prefix}attention.indexer.top_k"),
            "indexer_top_k",
        )?;
        let n_experts = required_arch_dim(
            architecture.expert_count,
            &format!("{prefix}expert_count"),
            "n_experts",
        )?;
        let top_k = required_arch_dim(
            architecture.expert_used_count,
            &format!("{prefix}expert_used_count"),
            "top_k",
        )?;
        let expert_intermediate_size = required_arch_dim(
            architecture.expert_feed_forward_length,
            &format!("{prefix}expert_feed_forward_length"),
            "expert_intermediate_size",
        )?;
        let shared_expert_intermediate_size = match architecture.expert_shared_feed_forward_length {
            Some(value) => usize::try_from(value).map_err(|_| MtpError::SizeOverflow {
                what: "shared_expert_intermediate_size",
            })?,
            None => expert_intermediate_size,
        };
        let vocab_size = required_arch_dim(
            architecture.vocab_size,
            &format!("{prefix}vocab_size"),
            "vocab_size",
        )?;
        let hyper_connection_count =
            metadata_usize(model, &format!("{prefix}hyper_connection.count"))?;
        let hyper_connection_rank =
            metadata_usize(model, &format!("{prefix}hyper_connection.low_rank"))?;
        let compression_ratio = match &architecture.attention_compress_ratios {
            Some(ratios) if !ratios.is_empty() => {
                let index = block.min(ratios.len() - 1);
                usize::try_from(ratios[index]).map_err(|_| MtpError::SizeOverflow {
                    what: "compression_ratio",
                })?
            }
            Some(_) => {
                return Err(MtpError::UnsupportedVariant {
                    feature: "compression_ratio",
                    detail: "attention.compress_ratios is empty".to_string(),
                });
            }
            None => 4,
        };
        if compression_ratio != 4 {
            return Err(MtpError::UnsupportedVariant {
                feature: "compression_ratio",
                detail: format!(
                    "layer {block} has compress_ratio={compression_ratio}; only QSA ratio 4 is implemented"
                ),
            });
        }
        let max_context = match options.max_context {
            Some(value) => value,
            None => match architecture.context_length {
                Some(value) => usize::try_from(value).map_err(|_| MtpError::SizeOverflow {
                    what: "max_context",
                })?,
                None => 32_768,
            },
        };
        let config = Self {
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            indexer_heads,
            indexer_dim,
            compression_ratio,
            indexer_top_k,
            hyper_connection_count,
            hyper_connection_rank,
            n_experts,
            top_k,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            vocab_size,
            max_context,
            mrope_sections,
            norm_topk: architecture.expert_weights_norm.unwrap_or(true),
            embedding_is_rotated: options.embedding_is_rotated,
            routed_experts_rotated: options.routed_experts_rotated,
        };
        config.validate()?;
        Ok(config)
    }
}

fn load_f32_tensor(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected: usize,
    budget: &mut LoadBudget,
) -> Result<Vec<f32>, MtpError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    let actual = shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or(MtpError::SizeOverflow {
            what: "tensor_numel",
        })
    })?;
    if actual != expected {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual,
        });
    }
    budget.reserve(name, expected)?;
    let values = source
        .tensor_values(name)
        .map_err(|error| MtpError::Tensor {
            name: name.to_string(),
            message: error.to_string(),
        })?
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    ensure_finite(name, &values)?;
    Ok(values)
}

fn load_norm_tensor(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected: usize,
    subtract_one: bool,
    budget: &mut LoadBudget,
) -> Result<Vec<f32>, MtpError> {
    let mut values = load_f32_tensor(source, name, expected, budget)?;
    if subtract_one {
        for value in &mut values {
            *value -= 1.0;
        }
    }
    ensure_finite(name, &values)?;
    Ok(values)
}

fn mtp_tensor_error(name: &str, message: impl Into<String>) -> MtpError {
    MtpError::Tensor {
        name: name.to_string(),
        message: message.into(),
    }
}

fn linear_from_raw_tensor(raw: RawTensor, rows: usize, cols: usize) -> Result<Linear, MtpError> {
    let expected = checked_mul("linear_numel", rows, cols)?;
    if raw.shape.as_slice() != [rows, cols] {
        return Err(MtpError::ShapeMismatch {
            what: raw.name,
            expected,
            actual: raw.shape.iter().product(),
        });
    }
    match raw.data {
        LinearRawData::Owned(bytes) => Linear::new_raw(raw.dtype, rows, cols, bytes, None)
            .map_err(|error| mtp_tensor_error(&raw.name, error.to_string())),
        LinearRawData::FileBacked { path, offset } => {
            Linear::new_raw_file(path, offset, raw.dtype, rows, cols, None)
                .map_err(|error| mtp_tensor_error(&raw.name, error.to_string()))
        }
        LinearRawData::CanonicalPacked {
            data,
            element_offset,
        } => Linear::new_canonical_packed_view(data, element_offset, rows, cols, None)
            .map_err(|error| mtp_tensor_error(&raw.name, error.to_string())),
        LinearRawData::CanonicalPackedFile {
            data,
            element_offset,
        } => Linear::new_canonical_packed_file_view(data, element_offset, rows, cols, None)
            .map_err(|error| mtp_tensor_error(&raw.name, error.to_string())),
    }
}

fn load_linear_tensor(
    source: &dyn Qwen4WeightSource,
    name: &str,
    rows: usize,
    cols: usize,
    budget: &mut LoadBudget,
) -> Result<Linear, MtpError> {
    let expected = checked_mul("linear_numel", rows, cols)?;
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if shape.as_slice() != [rows, cols] {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: shape.iter().product(),
        });
    }
    budget.reserve(name, expected)?;
    if let Some(raw) = source
        .tensor_raw(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
    {
        if raw.dtype != DType::F32 {
            return linear_from_raw_tensor(raw, rows, cols);
        }
    }
    let values = source
        .tensor_values(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if values.len() != expected {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: values.len(),
        });
    }
    ensure_finite(name, &values)?;
    let matrix = Matrix::new(rows, cols, values)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
    Linear::new(matrix, None).map_err(|error| mtp_tensor_error(name, error.to_string()))
}

fn load_row_split_linear(
    source: &dyn Qwen4WeightSource,
    name: &str,
    first_rows: usize,
    second_rows: Option<usize>,
    cols: usize,
    budget: &mut LoadBudget,
) -> Result<(Linear, Option<Linear>), MtpError> {
    let total_rows = first_rows
        .checked_add(second_rows.unwrap_or(0))
        .ok_or(MtpError::SizeOverflow { what: "split_rows" })?;
    let expected = checked_mul("split_numel", total_rows, cols)?;
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if shape.as_slice() != [total_rows, cols] {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: shape.iter().product(),
        });
    }
    budget.reserve(name, expected)?;
    if let Some(raw) = source
        .tensor_raw(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
    {
        let raw_name = raw.name;
        let raw_dtype = raw.dtype;
        let raw_shape = raw.shape;
        match raw.data {
            LinearRawData::CanonicalPacked {
                data,
                element_offset,
            } => {
                if raw_shape.as_slice() != [total_rows, cols] {
                    return Err(MtpError::ShapeMismatch {
                        what: raw_name,
                        expected,
                        actual: raw_shape.iter().product(),
                    });
                }
                let first = Linear::new_canonical_packed_view(
                    data.clone(),
                    element_offset,
                    first_rows,
                    cols,
                    None,
                )
                .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                let second = match second_rows {
                    Some(rows) => {
                        let first_elements =
                            first_rows.checked_mul(cols).ok_or(MtpError::SizeOverflow {
                                what: "split_first_elements",
                            })?;
                        let second_offset = element_offset.checked_add(first_elements).ok_or(
                            MtpError::SizeOverflow {
                                what: "split_second_offset",
                            },
                        )?;
                        Some(
                            Linear::new_canonical_packed_view(
                                data,
                                second_offset,
                                rows,
                                cols,
                                None,
                            )
                            .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?,
                        )
                    }
                    None => None,
                };
                return Ok((first, second));
            }
            LinearRawData::CanonicalPackedFile {
                data,
                element_offset,
            } => {
                if raw_shape.as_slice() != [total_rows, cols] {
                    return Err(MtpError::ShapeMismatch {
                        what: raw_name,
                        expected,
                        actual: raw_shape.iter().product(),
                    });
                }
                let first = Linear::new_canonical_packed_file_view(
                    data.clone(),
                    element_offset,
                    first_rows,
                    cols,
                    None,
                )
                .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                let second = match second_rows {
                    Some(rows) => {
                        let first_elements =
                            first_rows.checked_mul(cols).ok_or(MtpError::SizeOverflow {
                                what: "split_first_elements",
                            })?;
                        let second_offset = element_offset.checked_add(first_elements).ok_or(
                            MtpError::SizeOverflow {
                                what: "split_second_offset",
                            },
                        )?;
                        Some(
                            Linear::new_canonical_packed_file_view(
                                data,
                                second_offset,
                                rows,
                                cols,
                                None,
                            )
                            .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?,
                        )
                    }
                    None => None,
                };
                return Ok((first, second));
            }
            other => {
                if raw_dtype != DType::F32 {
                    if raw_shape.as_slice() != [total_rows, cols] {
                        return Err(MtpError::ShapeMismatch {
                            what: raw_name,
                            expected,
                            actual: raw_shape.iter().product(),
                        });
                    }
                    let dtype = raw_dtype;
                    let row_bytes = dtype
                        .row_size(cols)
                        .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                    let first_bytes =
                        first_rows
                            .checked_mul(row_bytes)
                            .ok_or(MtpError::SizeOverflow {
                                what: "split_first_bytes",
                            })?;
                    match other {
                        LinearRawData::Owned(bytes) => {
                            let total_bytes = total_rows.checked_mul(row_bytes).ok_or(
                                MtpError::SizeOverflow {
                                    what: "split_total_bytes",
                                },
                            )?;
                            if bytes.len() != total_bytes {
                                return Err(mtp_tensor_error(
                                    &raw_name,
                                    format!(
                                        "raw tensor has {} bytes, expected {total_bytes}",
                                        bytes.len()
                                    ),
                                ));
                            }
                            let first = Linear::new_raw(
                                dtype,
                                first_rows,
                                cols,
                                bytes[..first_bytes].to_vec(),
                                None,
                            )
                            .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                            let second = match second_rows {
                                Some(rows) => Some(
                                    Linear::new_raw(
                                        dtype,
                                        rows,
                                        cols,
                                        bytes[first_bytes..].to_vec(),
                                        None,
                                    )
                                    .map_err(|error| {
                                        mtp_tensor_error(&raw_name, error.to_string())
                                    })?,
                                ),
                                None => None,
                            };
                            return Ok((first, second));
                        }
                        LinearRawData::FileBacked { path, offset } => {
                            let first = Linear::new_raw_file(
                                path.clone(),
                                offset,
                                dtype,
                                first_rows,
                                cols,
                                None,
                            )
                            .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                            let second = match second_rows {
                                Some(rows) => {
                                    let second_offset = offset
                                        .checked_add(u64::try_from(first_bytes).map_err(|_| {
                                            MtpError::SizeOverflow {
                                                what: "split_second_offset",
                                            }
                                        })?)
                                        .ok_or(MtpError::SizeOverflow {
                                            what: "split_second_offset",
                                        })?;
                                    Some(
                                        Linear::new_raw_file(
                                            path,
                                            second_offset,
                                            dtype,
                                            rows,
                                            cols,
                                            None,
                                        )
                                        .map_err(
                                            |error| mtp_tensor_error(&raw_name, error.to_string()),
                                        )?,
                                    )
                                }
                                None => None,
                            };
                            return Ok((first, second));
                        }
                        LinearRawData::CanonicalPacked { .. }
                        | LinearRawData::CanonicalPackedFile { .. } => {}
                    }
                }
            }
        }
    }
    let values = source
        .tensor_values(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if values.len() != expected {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: values.len(),
        });
    }
    ensure_finite(name, &values)?;
    let first_len = checked_mul("split_first_values", first_rows, cols)?;
    let first_matrix = Matrix::new(first_rows, cols, values[..first_len].to_vec())
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
    let first = Linear::new(first_matrix, None)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
    let second = match second_rows {
        Some(rows) => {
            let second_matrix = Matrix::new(rows, cols, values[first_len..].to_vec())
                .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
            Some(
                Linear::new(second_matrix, None)
                    .map_err(|error| mtp_tensor_error(name, error.to_string()))?,
            )
        }
        None => None,
    };
    Ok((first, second))
}

fn load_expert_stack(
    source: &dyn Qwen4WeightSource,
    name: &str,
    experts: usize,
    rows: usize,
    cols: usize,
    budget: &mut LoadBudget,
) -> Result<Vec<Linear>, MtpError> {
    let expected = checked_mul(
        "expert_stack_numel",
        checked_mul("expert_stack_experts", experts, rows)?,
        cols,
    )?;
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if shape.as_slice() != [experts, rows, cols] {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: shape.iter().product(),
        });
    }
    budget.reserve(name, expected)?;
    if let Some(raw) = source
        .tensor_raw(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
    {
        let raw_name = raw.name;
        let raw_dtype = raw.dtype;
        let raw_shape = raw.shape;
        let mut output = Vec::with_capacity(experts);
        match raw.data {
            LinearRawData::CanonicalPacked {
                data,
                element_offset,
            } => {
                if raw_shape.as_slice() != [experts, rows, cols] {
                    return Err(MtpError::ShapeMismatch {
                        what: raw_name,
                        expected,
                        actual: raw_shape.iter().product(),
                    });
                }
                let per_expert = checked_mul("expert_stack_stride", rows, cols)?;
                for expert in 0..experts {
                    let delta = expert
                        .checked_mul(per_expert)
                        .ok_or(MtpError::SizeOverflow {
                            what: "expert_stack_offset",
                        })?;
                    let expert_offset =
                        element_offset
                            .checked_add(delta)
                            .ok_or(MtpError::SizeOverflow {
                                what: "expert_stack_offset",
                            })?;
                    output.push(
                        Linear::new_canonical_packed_view(
                            data.clone(),
                            expert_offset,
                            rows,
                            cols,
                            None,
                        )
                        .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?,
                    );
                }
                return Ok(output);
            }
            LinearRawData::CanonicalPackedFile {
                data,
                element_offset,
            } => {
                if raw_shape.as_slice() != [experts, rows, cols] {
                    return Err(MtpError::ShapeMismatch {
                        what: raw_name,
                        expected,
                        actual: raw_shape.iter().product(),
                    });
                }
                let per_expert = checked_mul("expert_stack_stride", rows, cols)?;
                for expert in 0..experts {
                    let delta = expert
                        .checked_mul(per_expert)
                        .ok_or(MtpError::SizeOverflow {
                            what: "expert_stack_offset",
                        })?;
                    let expert_offset =
                        element_offset
                            .checked_add(delta)
                            .ok_or(MtpError::SizeOverflow {
                                what: "expert_stack_offset",
                            })?;
                    output.push(
                        Linear::new_canonical_packed_file_view(
                            data.clone(),
                            expert_offset,
                            rows,
                            cols,
                            None,
                        )
                        .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?,
                    );
                }
                return Ok(output);
            }
            other => {
                if raw_dtype != DType::F32 {
                    if raw_shape.as_slice() != [experts, rows, cols] {
                        return Err(MtpError::ShapeMismatch {
                            what: raw_name,
                            expected,
                            actual: raw_shape.iter().product(),
                        });
                    }
                    let dtype = raw_dtype;
                    let row_bytes = dtype
                        .row_size(cols)
                        .map_err(|error| mtp_tensor_error(&raw_name, error.to_string()))?;
                    let per_expert = checked_mul("expert_stack_stride", rows, row_bytes)?;
                    match other {
                        LinearRawData::Owned(bytes) => {
                            let total_bytes =
                                checked_mul("expert_stack_bytes", per_expert, experts)?;
                            if bytes.len() != total_bytes {
                                return Err(mtp_tensor_error(
                                    &raw_name,
                                    format!(
                                        "raw expert stack has {} bytes, expected {total_bytes}",
                                        bytes.len()
                                    ),
                                ));
                            }
                            for expert in 0..experts {
                                let start = expert * per_expert;
                                output.push(
                                    Linear::new_raw(
                                        dtype,
                                        rows,
                                        cols,
                                        bytes[start..start + per_expert].to_vec(),
                                        None,
                                    )
                                    .map_err(|error| {
                                        mtp_tensor_error(&raw_name, error.to_string())
                                    })?,
                                );
                            }
                            return Ok(output);
                        }
                        LinearRawData::FileBacked { path, offset } => {
                            for expert in 0..experts {
                                let delta = u64::try_from(expert * per_expert).map_err(|_| {
                                    MtpError::SizeOverflow {
                                        what: "expert_stack_offset",
                                    }
                                })?;
                                let expert_offset =
                                    offset.checked_add(delta).ok_or(MtpError::SizeOverflow {
                                        what: "expert_stack_offset",
                                    })?;
                                output.push(
                                    Linear::new_raw_file(
                                        path.clone(),
                                        expert_offset,
                                        dtype,
                                        rows,
                                        cols,
                                        None,
                                    )
                                    .map_err(|error| {
                                        mtp_tensor_error(&raw_name, error.to_string())
                                    })?,
                                );
                            }
                            return Ok(output);
                        }
                        LinearRawData::CanonicalPacked { .. }
                        | LinearRawData::CanonicalPackedFile { .. } => {}
                    }
                }
            }
        }
    }
    let values = source
        .tensor_values(name)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?
        .ok_or_else(|| MtpError::MissingTensor {
            name: name.to_string(),
        })?;
    if values.len() != expected {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual: values.len(),
        });
    }
    ensure_finite(name, &values)?;
    let per_expert = checked_mul("expert_stack_stride", rows, cols)?;
    let mut output = Vec::with_capacity(experts);
    for chunk in values.chunks_exact(per_expert) {
        let matrix = Matrix::new(rows, cols, chunk.to_vec())
            .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
        output.push(
            Linear::new(matrix, None).map_err(|error| mtp_tensor_error(name, error.to_string()))?,
        );
    }
    Ok(output)
}

fn linear_raw_bytes(linear: &Linear, name: &str) -> Result<Vec<u8>, MtpError> {
    let Some((dtype, rows, cols, data)) = linear.raw_weight() else {
        return Err(MtpError::InvalidInput {
            what: "linear_raw_bytes",
            message: format!("{name} is not raw"),
        });
    };
    let row_bytes = dtype
        .row_size(cols)
        .map_err(|error| mtp_tensor_error(name, error.to_string()))?;
    let expected = checked_mul("linear_raw_bytes", rows, row_bytes)?;
    match data {
        LinearRawData::Owned(bytes) => {
            if bytes.len() != expected {
                return Err(MtpError::ShapeMismatch {
                    what: name.to_string(),
                    expected,
                    actual: bytes.len(),
                });
            }
            Ok(bytes.clone())
        }
        LinearRawData::FileBacked { path, offset } => {
            let mut file = File::open(path).map_err(|error| {
                mtp_tensor_error(name, format!("open raw weight {}: {error}", path.display()))
            })?;
            file.seek(SeekFrom::Start(*offset)).map_err(|error| {
                mtp_tensor_error(name, format!("seek raw weight {}: {error}", path.display()))
            })?;
            let mut bytes = vec![0u8; expected];
            file.read_exact(&mut bytes).map_err(|error| {
                mtp_tensor_error(name, format!("read raw weight {}: {error}", path.display()))
            })?;
            Ok(bytes)
        }
        LinearRawData::CanonicalPacked { .. } | LinearRawData::CanonicalPackedFile { .. } => {
            Err(MtpError::InvalidInput {
                what: "linear_raw_bytes",
                message: format!("{name} is canonical-packed and cannot be concatenated as bytes"),
            })
        }
    }
}

fn load_indexer_projection(
    source: &dyn Qwen4WeightSource,
    prefix: &str,
    config: &Qwen4MtpConfig,
    budget: &mut LoadBudget,
) -> Result<Linear, MtpError> {
    let dim = config.hidden_size;
    let ix_out = checked_mul(
        "indexer_projection",
        config.indexer_heads + 1,
        config.indexer_dim,
    )?;
    let combined_name = format!("{prefix}indexer.index_qk_proj.weight");
    if source.tensor_shape(&combined_name).is_some() {
        return load_linear_tensor(source, &combined_name, ix_out, dim, budget);
    }
    let q_rows = checked_mul(
        "indexer.q_proj_rows",
        config.indexer_heads,
        config.indexer_dim,
    )?;
    let q = load_linear_tensor(
        source,
        &format!("{prefix}indexer.q_proj.weight"),
        q_rows,
        dim,
        budget,
    )?;
    let k = load_linear_tensor(
        source,
        &format!("{prefix}indexer.k_proj.weight"),
        config.indexer_dim,
        dim,
        budget,
    )?;
    if let (
        Some((
            _,
            qr,
            qc,
            LinearRawData::CanonicalPacked {
                data: q_data,
                element_offset: q_offset,
            },
        )),
        Some((
            _,
            kr,
            kc,
            LinearRawData::CanonicalPacked {
                data: k_data,
                element_offset: k_offset,
            },
        )),
    ) = (q.raw_weight(), k.raw_weight())
    {
        if *q_offset == 0
            && *k_offset == 0
            && qr + kr == ix_out
            && qc == dim
            && kc == dim
            && q_data.shape.as_slice() == [qr, dim]
            && k_data.shape.as_slice() == [kr, dim]
            && q_data.code_bits == k_data.code_bits
            && q_data.code_bias == k_data.code_bias
            && q_data.group_elems == k_data.group_elems
            && q_data.codebook == k_data.codebook
            && q_data.has_offset == k_data.has_offset
        {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&q_data.codes);
            bytes.extend_from_slice(&k_data.codes);
            bytes.extend_from_slice(&q_data.scales);
            bytes.extend_from_slice(&k_data.scales);
            if q_data.has_offset {
                bytes.extend_from_slice(&q_data.offsets);
                bytes.extend_from_slice(&k_data.offsets);
            }
            if let Ok(combined) = CanonicalPackedData::new(
                vec![ix_out, dim],
                q_data.code_bits,
                q_data.code_bias,
                q_data.group_elems,
                q_data.codebook,
                q_data.has_offset,
                bytes,
            ) {
                return Linear::new_canonical_packed(combined, ix_out, dim, None).map_err(
                    |error| mtp_tensor_error("indexer.index_qk_proj.weight", error.to_string()),
                );
            }
        }
    }
    let any_canonical = matches!(
        (q.raw_weight(), k.raw_weight()),
        (
            Some((
                _,
                _,
                _,
                LinearRawData::CanonicalPacked { .. } | LinearRawData::CanonicalPackedFile { .. }
            )),
            _
        ) | (
            _,
            Some((
                _,
                _,
                _,
                LinearRawData::CanonicalPacked { .. } | LinearRawData::CanonicalPackedFile { .. }
            ))
        )
    );
    if let (Some((qd, qr, qc, _)), Some((kd, kr, kc, _))) = (q.raw_weight(), k.raw_weight()) {
        if !any_canonical && qd == kd && qd != DType::F32 && qc == kc && qr + kr == ix_out {
            let mut bytes = linear_raw_bytes(&q, &format!("{prefix}indexer.q_proj.weight"))?;
            bytes.extend_from_slice(&linear_raw_bytes(
                &k,
                &format!("{prefix}indexer.k_proj.weight"),
            )?);
            return Linear::new_raw(qd, ix_out, dim, bytes, None).map_err(|error| {
                mtp_tensor_error("indexer.index_qk_proj.weight", error.to_string())
            });
        }
    }
    let q_dense = q
        .to_dense_matrix()
        .map_err(|error| mtp_tensor_error("indexer.q_proj.weight", error.to_string()))?;
    let k_dense = k
        .to_dense_matrix()
        .map_err(|error| mtp_tensor_error("indexer.k_proj.weight", error.to_string()))?;
    let mut values = Vec::with_capacity(checked_mul("indexer_combined", ix_out, dim)?);
    values.extend_from_slice(q_dense.as_slice());
    values.extend_from_slice(k_dense.as_slice());
    let matrix = Matrix::new(ix_out, dim, values)
        .map_err(|error| mtp_tensor_error("indexer.index_qk_proj.weight", error.to_string()))?;
    Linear::new(matrix, None)
        .map_err(|error| mtp_tensor_error("indexer.index_qk_proj.weight", error.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn load_hc_weights(
    source: &dyn Qwen4WeightSource,
    prefix: &str,
    name_prefix: &str,
    rank: usize,
    hc: usize,
    dim: usize,
    expect_inject: bool,
    norms_include_offset: bool,
    budget: &mut LoadBudget,
) -> Result<MtpHcWeights, MtpError> {
    let hc_dim = checked_mul("hc_dim", hc, dim)?;
    let norm_name = format!("{prefix}{name_prefix}_norm.weight");
    let norm = load_norm_tensor(source, &norm_name, hc_dim, norms_include_offset, budget)?;
    let down_name = format!("{prefix}{name_prefix}_down.weight");
    let inject_name = format!("{prefix}{name_prefix}_inject.weight");
    let merged_name = format!("{prefix}{name_prefix}_down_inject.weight");
    let (down, inject) = if source.tensor_shape(&merged_name).is_some() {
        let (down, inject) =
            load_row_split_linear(source, &merged_name, rank, Some(hc), hc_dim, budget)?;
        (down, if expect_inject { inject } else { None })
    } else {
        let down = load_linear_tensor(source, &down_name, rank, hc_dim, budget)?;
        let inject = if expect_inject {
            Some(load_linear_tensor(
                source,
                &inject_name,
                hc,
                hc_dim,
                budget,
            )?)
        } else {
            None
        };
        (down, inject)
    };
    let up_name = format!("{prefix}{name_prefix}_up.weight");
    let up = load_linear_tensor(source, &up_name, hc_dim, rank, budget)?;
    Ok(MtpHcWeights {
        norm,
        down,
        up,
        inject,
    })
}

impl Qwen4MtpWeights {
    /// Load the MTP layer weights from the GGUF `Model` using `nextn.*` naming.
    pub fn from_model(
        model: &Model,
        config: &Qwen4MtpConfig,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<Self, MtpError> {
        Self::from_source(
            &ModelWeightSource::new(model),
            model,
            config,
            layer_index,
            options,
        )
    }

    pub(crate) fn from_source(
        source: &dyn Qwen4WeightSource,
        model: &dyn Qwen4ModelMetadata,
        config: &Qwen4MtpConfig,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<Self, MtpError> {
        config.validate()?;
        let block = mtp_block_index(model, layer_index)?;
        let prefix = format!("blk.{block}.");
        let dim = config.hidden_size;
        let hc = config.hyper_connection_count;
        let hc_dim = checked_mul("hc_dim", hc, dim)?;
        let rank = config.hyper_connection_rank;
        let mut budget = LoadBudget::new(options.max_total_elements);

        let embed_norm = load_norm_tensor(
            source,
            &format!("{prefix}nextn.enorm.weight"),
            dim,
            options.norms_include_offset,
            &mut budget,
        )?;
        let hidden_norm = load_norm_tensor(
            source,
            &format!("{prefix}nextn.hnorm.weight"),
            hc_dim,
            options.norms_include_offset,
            &mut budget,
        )?;
        let (fc_embedding, fc_hidden) = load_row_split_linear(
            source,
            &format!("{prefix}nextn.eh_proj.weight"),
            dim,
            Some(dim),
            dim,
            &mut budget,
        )?;
        let eh_expected = checked_mul("eh_proj", 2 * dim, dim)?;
        let eh_half = checked_mul("eh_proj_half", dim, dim)?;
        let fc_hidden = fc_hidden.ok_or_else(|| MtpError::ShapeMismatch {
            what: "nextn.eh_proj.weight".to_string(),
            expected: eh_expected,
            actual: eh_half,
        })?;

        let attn_hc = load_hc_weights(
            source,
            &prefix,
            "hc_attn",
            rank,
            hc,
            dim,
            true,
            options.norms_include_offset,
            &mut budget,
        )?;
        let mlp_hc = load_hc_weights(
            source,
            &prefix,
            "hc_ffn",
            rank,
            hc,
            dim,
            true,
            options.norms_include_offset,
            &mut budget,
        )?;
        let head_mixer = {
            let norm = load_norm_tensor(
                source,
                &format!("{prefix}nextn.hc_head_norm.weight"),
                hc_dim,
                options.norms_include_offset,
                &mut budget,
            )?;
            let down = load_linear_tensor(
                source,
                &format!("{prefix}nextn.hc_head_down.weight"),
                rank,
                hc_dim,
                &mut budget,
            )?;
            let up = load_linear_tensor(
                source,
                &format!("{prefix}nextn.hc_head_up.weight"),
                hc_dim,
                rank,
                &mut budget,
            )?;
            MtpHcWeights {
                norm,
                down,
                up,
                inject: None,
            }
        };

        let q_out = checked_mul(
            "attention_q_projection",
            checked_mul("attention_q_heads", config.n_heads, 2)?,
            config.head_dim,
        )?;
        let kv_out = checked_mul("attention_kv_width", config.n_kv_heads, config.head_dim)?;
        let attn_out = checked_mul("attention_output_width", config.n_heads, config.head_dim)?;
        let q_proj = load_linear_tensor(
            source,
            &format!("{prefix}attn_q.weight"),
            q_out,
            dim,
            &mut budget,
        )?;
        let k_proj = load_linear_tensor(
            source,
            &format!("{prefix}attn_k.weight"),
            kv_out,
            dim,
            &mut budget,
        )?;
        let v_proj = load_linear_tensor(
            source,
            &format!("{prefix}attn_v.weight"),
            kv_out,
            dim,
            &mut budget,
        )?;
        let o_proj = load_linear_tensor(
            source,
            &format!("{prefix}attn_output.weight"),
            dim,
            attn_out,
            &mut budget,
        )?;
        let indexer_qk_proj = load_indexer_projection(source, &prefix, config, &mut budget)?;
        let q_norm = load_norm_tensor(
            source,
            &format!("{prefix}attn_q_norm.weight"),
            config.head_dim,
            options.norms_include_offset,
            &mut budget,
        )?;
        let k_norm = load_norm_tensor(
            source,
            &format!("{prefix}attn_k_norm.weight"),
            config.head_dim,
            options.norms_include_offset,
            &mut budget,
        )?;
        let indexer_q_norm = load_norm_tensor(
            source,
            &format!("{prefix}indexer.q_layernorm.weight"),
            config.indexer_dim,
            options.norms_include_offset,
            &mut budget,
        )?;
        let indexer_k_norm = load_norm_tensor(
            source,
            &format!("{prefix}indexer.k_layernorm.weight"),
            config.indexer_dim,
            options.norms_include_offset,
            &mut budget,
        )?;

        let router = load_linear_tensor(
            source,
            &format!("{prefix}ffn_gate_inp.weight"),
            config.n_experts,
            dim,
            &mut budget,
        )?;
        let shared_ff = config.shared_expert_intermediate_size;
        let shared = MtpSharedExpertWeights {
            gate_inp: load_f32_tensor(
                source,
                &format!("{prefix}ffn_gate_inp_shexp.weight"),
                dim,
                &mut budget,
            )?,
            gate_proj: load_linear_tensor(
                source,
                &format!("{prefix}ffn_gate_shexp.weight"),
                shared_ff,
                dim,
                &mut budget,
            )?,
            up_proj: load_linear_tensor(
                source,
                &format!("{prefix}ffn_up_shexp.weight"),
                shared_ff,
                dim,
                &mut budget,
            )?,
            down_proj: load_linear_tensor(
                source,
                &format!("{prefix}ffn_down_shexp.weight"),
                dim,
                shared_ff,
                &mut budget,
            )?,
        };

        let expert_ff = config.expert_intermediate_size;
        let gate_exps = load_expert_stack(
            source,
            &format!("{prefix}ffn_gate_exps.weight"),
            config.n_experts,
            expert_ff,
            dim,
            &mut budget,
        )?;
        let up_exps = load_expert_stack(
            source,
            &format!("{prefix}ffn_up_exps.weight"),
            config.n_experts,
            expert_ff,
            dim,
            &mut budget,
        )?;
        let down_exps = load_expert_stack(
            source,
            &format!("{prefix}ffn_down_exps.weight"),
            config.n_experts,
            dim,
            expert_ff,
            &mut budget,
        )?;
        let mut experts = Vec::with_capacity(config.n_experts);
        for ((gate, up), down) in gate_exps.into_iter().zip(up_exps).zip(down_exps) {
            experts.push(MtpExpertWeights { gate, up, down });
        }

        let weights = Self {
            embed_norm,
            hidden_norm,
            fc_embedding,
            fc_hidden,
            attn_hc,
            mlp_hc,
            head_mixer,
            attention: MtpAttentionWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                indexer_qk_proj,
                q_norm,
                k_norm,
                indexer_q_norm,
                indexer_k_norm,
            },
            router,
            shared_expert: shared,
            experts,
        };
        validate_weights(config, &weights)?;
        Ok(weights)
    }

    /// Load config and weights together from a `Model`.
    pub fn load_layer(
        model: &Model,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<(Qwen4Mtp, Self), MtpError> {
        let config = Qwen4MtpConfig::from_model(model, layer_index, options)?;
        let weights = Self::from_model(model, &config, layer_index, options)?;
        let mtp = Qwen4Mtp::new(config)?;
        Ok((mtp, weights))
    }

    /// Load config and weights from a metadata view plus a weight source.
    pub(crate) fn load_layer_from_source(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        layer_index: usize,
        options: &Qwen4MtpLoadOptions,
    ) -> Result<(Qwen4Mtp, Self), MtpError> {
        let config = Qwen4MtpConfig::from_source(model, layer_index, options)?;
        let weights = Self::from_source(source, model, &config, layer_index, options)?;
        let mtp = Qwen4Mtp::new(config)?;
        Ok((mtp, weights))
    }
}

fn checked_mul(what: &'static str, left: usize, right: usize) -> Result<usize, MtpError> {
    left.checked_mul(right)
        .ok_or(MtpError::SizeOverflow { what })
}

fn check_len(what: &str, actual: usize, expected: usize) -> Result<(), MtpError> {
    if actual != expected {
        return Err(MtpError::ShapeMismatch {
            what: what.to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

fn ensure_finite(what: &str, values: &[f32]) -> Result<(), MtpError> {
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(MtpError::NonFinite {
            what: what.to_string(),
            index,
        });
    }
    Ok(())
}

fn alloc_zeroed_f32(what: &'static str, elements: usize) -> Result<Vec<f32>, MtpError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| MtpError::AllocationFailed { what, elements })?;
    values.resize(elements, 0.0);
    Ok(values)
}

fn linear_forward_into(linear: &Linear, input: &[f32], output: &mut [f32]) -> Result<(), MtpError> {
    if input.len() != linear.in_features() || output.len() != linear.out_features() {
        return Err(MtpError::InvalidInput {
            what: "matvec",
            message: format!(
                "shape mismatch: weight [{},{}], input {}, output {}",
                linear.out_features(),
                linear.in_features(),
                input.len(),
                output.len()
            ),
        });
    }
    let values = linear.forward(input).map_err(|error| MtpError::Tensor {
        name: "mtp_linear".to_string(),
        message: error.to_string(),
    })?;
    output.copy_from_slice(&values);
    Ok(())
}

fn check_linear(name: &str, linear: &Linear, rows: usize, cols: usize) -> Result<(), MtpError> {
    if linear.out_features() != rows || linear.in_features() != cols {
        return Err(MtpError::ShapeMismatch {
            what: name.to_string(),
            expected: rows.saturating_mul(cols),
            actual: linear.out_features().saturating_mul(linear.in_features()),
        });
    }
    Ok(())
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&a, &b) in left.iter().zip(right) {
        sum += a * b;
    }
    sum
}

fn rms_norm_1pw_into(input: &[f32], weight: &[f32], eps: f32, output: &mut [f32]) {
    debug_assert_eq!(input.len(), weight.len());
    debug_assert_eq!(input.len(), output.len());
    let mean_square = input.iter().map(|&value| value * value).sum::<f32>() / input.len() as f32;
    let scale = 1.0f32 / (mean_square + eps).sqrt();
    for ((output, &input), &w) in output.iter_mut().zip(input).zip(weight) {
        *output = (input * scale) * (1.0 + w);
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> Qwen4MtpConfig {
        Qwen4MtpConfig {
            hidden_size: 4,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 4,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hyper_connection_count: 2,
            hyper_connection_rank: 2,
            n_experts: 2,
            top_k: 1,
            expert_intermediate_size: 2,
            shared_expert_intermediate_size: 2,
            vocab_size: 3,
            max_context: 4,
            mrope_sections: None,
            norm_topk: true,
            embedding_is_rotated: false,
            routed_experts_rotated: false,
        }
    }

    fn dense_linear(rows: usize, cols: usize, values: Vec<f32>) -> Linear {
        assert_eq!(values.len(), rows * cols, "dense_linear values");
        Linear::new(Matrix::new(rows, cols, values).unwrap(), None).unwrap()
    }

    fn zero_linear(rows: usize, cols: usize) -> Linear {
        dense_linear(rows, cols, vec![0.0; rows * cols])
    }

    fn linear_values(linear: &Linear) -> Vec<f32> {
        linear.to_dense_matrix().unwrap().as_slice().to_vec()
    }

    fn zero_weights(config: &Qwen4MtpConfig) -> Qwen4MtpWeights {
        let dim = config.hidden_size;
        let hc_dim = config.hyper_connection_count * dim;
        let rank = config.hyper_connection_rank;
        let hc = config.hyper_connection_count;
        let q_rows = config.n_heads * 2 * config.head_dim;
        let kv_rows = config.n_kv_heads * config.head_dim;
        let o_cols = config.n_heads * config.head_dim;
        let ix_rows = (config.indexer_heads + 1) * config.indexer_dim;
        let shared_ff = config.shared_expert_intermediate_size;
        let expert_ff = config.expert_intermediate_size;
        let hc_weights = |inject: bool| MtpHcWeights {
            norm: vec![0.0; hc_dim],
            down: zero_linear(rank, hc_dim),
            up: zero_linear(hc_dim, rank),
            inject: if inject {
                Some(zero_linear(hc, hc_dim))
            } else {
                None
            },
        };
        Qwen4MtpWeights {
            embed_norm: vec![0.0; dim],
            hidden_norm: vec![0.0; hc_dim],
            fc_embedding: zero_linear(dim, dim),
            fc_hidden: zero_linear(dim, dim),
            attn_hc: hc_weights(true),
            mlp_hc: hc_weights(true),
            head_mixer: hc_weights(false),
            attention: MtpAttentionWeights {
                q_proj: zero_linear(q_rows, dim),
                k_proj: zero_linear(kv_rows, dim),
                v_proj: zero_linear(kv_rows, dim),
                o_proj: zero_linear(dim, o_cols),
                indexer_qk_proj: zero_linear(ix_rows, dim),
                q_norm: vec![0.0; config.head_dim],
                k_norm: vec![0.0; config.head_dim],
                indexer_q_norm: vec![0.0; config.indexer_dim],
                indexer_k_norm: vec![0.0; config.indexer_dim],
            },
            router: zero_linear(config.n_experts, dim),
            shared_expert: MtpSharedExpertWeights {
                gate_inp: vec![0.0; dim],
                gate_proj: zero_linear(shared_ff, dim),
                up_proj: zero_linear(shared_ff, dim),
                down_proj: zero_linear(dim, shared_ff),
            },
            experts: (0..config.n_experts)
                .map(|_| MtpExpertWeights {
                    gate: zero_linear(expert_ff, dim),
                    up: zero_linear(expert_ff, dim),
                    down: zero_linear(dim, expert_ff),
                })
                .collect(),
        }
    }

    fn assert_close(actual: &[f32], expected: &[f64], tolerance: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let difference = (f64::from(*actual) - *expected).abs();
            assert!(
                difference <= tolerance,
                "{label}[{index}]: got {actual}, expected {expected}, difference {difference}"
            );
        }
    }

    #[test]
    fn hardcoded_single_step_matches_expected_values() {
        let config = tiny_config();
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let mut weights = zero_weights(&config);
        // e2 = 0.5 * rmsnorm([1,0,0,0]) = [1,0,0,0].
        let dim = config.hidden_size;
        let mut fc_values = vec![0.0f32; dim * dim];
        for index in 0..dim {
            fc_values[index * dim + index] = 0.5;
        }
        weights.fc_embedding = dense_linear(dim, dim, fc_values);
        let mut embedding = vec![0.0f32; config.vocab_size * config.hidden_size];
        embedding[0] = 1.0;
        embedding[config.hidden_size] = 1.0;
        let mut lm_head = vec![0.0f32; config.vocab_size * config.hidden_size];
        lm_head[config.hidden_size] = 2.0;
        lm_head[2 * config.hidden_size] = 1.0;
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let mut cache = mtp.new_cache().unwrap();
        let streams = vec![0.0f32; config.hyper_connection_count * config.hidden_size];
        let output = mtp
            .forward_step(&weights, &head, &streams, 0, &mut cache)
            .unwrap();
        assert_eq!(output.greedy_token, 1);
        assert_eq!(cache.len(), 1);
        assert_close(&output.logits, &[0.0, 2.0, 1.0], 2.0e-4, "hardcoded logits");
        let expected_streams = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_close(
            &output.streams,
            &expected_streams,
            2.0e-5,
            "hardcoded streams",
        );
        let e = std::f64::consts::E;
        let expected_probability = e * e / (1.0 + e * e + e);
        assert!(
            (f64::from(output.top1_probability) - expected_probability).abs() < 2.0e-4,
            "top1 probability {} expected {expected_probability}",
            output.top1_probability
        );
    }

    #[test]
    fn draft_chain_shares_embedding_and_output_head() {
        let config = tiny_config();
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let mut weights = zero_weights(&config);
        let dim = config.hidden_size;
        let mut fc_values = vec![0.0f32; dim * dim];
        for index in 0..dim {
            fc_values[index * dim + index] = 0.5;
        }
        weights.fc_embedding = dense_linear(dim, dim, fc_values);
        let mut embedding = vec![0.0f32; config.vocab_size * config.hidden_size];
        embedding[0] = 1.0;
        embedding[config.hidden_size] = 1.0;
        let mut lm_head = vec![0.0f32; config.vocab_size * config.hidden_size];
        lm_head[config.hidden_size] = 2.0;
        lm_head[2 * config.hidden_size] = 1.0;
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let mut cache = mtp.new_cache().unwrap();
        let streams = vec![0.0f32; config.hyper_connection_count * config.hidden_size];
        let drafts = mtp
            .draft_tokens(&weights, &head, &streams, 0, 2, &mut cache)
            .unwrap();
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].token, 1);
        assert_eq!(drafts[1].token, 1);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn verification_greedy_accepts_prefix_and_replaces_first_mismatch() {
        let result = verify_greedy(&[1, 2, 3], &[1, 2, 9, 4]).unwrap();
        assert_eq!(result.accepted, 2);
        assert_eq!(result.emitted, vec![1, 2, 9]);
        assert!(!result.all_accepted);

        let result = verify_greedy(&[1, 2, 3], &[1, 2, 3, 4]).unwrap();
        assert_eq!(result.accepted, 3);
        assert_eq!(result.emitted, vec![1, 2, 3, 4]);
        assert!(result.all_accepted);

        let result = verify_greedy(&[], &[7]).unwrap();
        assert_eq!(result.accepted, 0);
        assert_eq!(result.emitted, vec![7]);
        assert!(result.all_accepted);

        assert!(matches!(
            verify_greedy(&[1], &[1]),
            Err(MtpError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn sampling_acceptance_and_residual_distribution() {
        assert!((rejection_accept_probability(0.5, 0.8).unwrap() - 0.625).abs() < 1e-6);
        assert_eq!(rejection_accept_probability(0.5, 0.2).unwrap(), 1.0);
        let residual = residual_distribution(&[0.5, 0.5], &[0.8, 0.2]).unwrap();
        assert_close(&residual, &[0.0, 1.0], 1e-6, "residual");
        assert!(matches!(
            rejection_accept_probability(0.5, 0.0),
            Err(MtpError::InvalidInput { .. })
        ));
        assert!(matches!(
            residual_distribution(&[1.0], &[1.0, 0.0]),
            Err(MtpError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn typed_errors_for_unsupported_config_and_bad_inputs() {
        let mut config = tiny_config();
        config.compression_ratio = 2;
        assert!(matches!(
            Qwen4Mtp::new(config),
            Err(MtpError::UnsupportedVariant {
                feature: "compression_ratio",
                ..
            })
        ));

        let mut config = tiny_config();
        config.compression_ratio = 4;
        config.indexer_top_k = 5;
        assert!(matches!(
            Qwen4Mtp::new(config),
            Err(MtpError::UnsupportedVariant {
                feature: "indexer_top_k",
                ..
            })
        ));

        let mut config = tiny_config();
        config.top_k = 3;
        assert!(matches!(
            Qwen4Mtp::new(config),
            Err(MtpError::InvalidConfig { field: "top_k", .. })
        ));

        let mut config = tiny_config();
        config.embedding_is_rotated = true;
        assert!(matches!(
            Qwen4Mtp::new(config),
            Err(MtpError::InvalidConfig {
                field: "embedding_is_rotated",
                ..
            })
        ));

        let config = tiny_config();
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let weights = zero_weights(&config);
        let mut cache = mtp.new_cache().unwrap();
        let embedding = vec![0.0f32; config.vocab_size * config.hidden_size];
        let head = MtpDenseSharedHead::new(
            &embedding,
            &embedding,
            config.vocab_size,
            config.hidden_size,
        )
        .unwrap();
        let streams = vec![0.0f32; config.hyper_connection_count * config.hidden_size];
        assert!(matches!(
            mtp.forward_step(&weights, &head, &streams[..1], 0, &mut cache),
            Err(MtpError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            mtp.forward_step(&weights, &head, &streams, 99, &mut cache),
            Err(MtpError::InvalidToken { .. })
        ));
        assert_eq!(cache.len(), 0);

        // Non-zero context bound: a 4-token cache rejects the next step cleanly.
        for _ in 0..4 {
            mtp.forward_step(&weights, &head, &streams, 0, &mut cache)
                .unwrap();
        }
        assert!(matches!(
            mtp.forward_step(&weights, &head, &streams, 0, &mut cache),
            Err(MtpError::ContextLengthExceeded { .. })
        ));
        assert_eq!(cache.len(), 4);
    }

    fn deterministic_values(label: &str, count: usize) -> Vec<f32> {
        let seed = label.bytes().fold(11u32, |state, byte| {
            state.wrapping_mul(31).wrapping_add(u32::from(byte))
        });
        (0..count)
            .map(|index| {
                let value = (seed.wrapping_add(index as u32 * 37) % 19) as i32 - 9;
                (value as f32 + 0.25) * 0.05
            })
            .collect()
    }

    fn deterministic_weights(config: &Qwen4MtpConfig) -> Qwen4MtpWeights {
        let dim = config.hidden_size;
        let hc_dim = config.hyper_connection_count * dim;
        let rank = config.hyper_connection_rank;
        let hc = config.hyper_connection_count;
        let q_rows = config.n_heads * 2 * config.head_dim;
        let kv_rows = config.n_kv_heads * config.head_dim;
        let o_cols = config.n_heads * config.head_dim;
        let ix_rows = (config.indexer_heads + 1) * config.indexer_dim;
        let shared_ff = config.shared_expert_intermediate_size;
        let expert_ff = config.expert_intermediate_size;
        let mut weights = zero_weights(config);
        weights.embed_norm = deterministic_values("embed_norm", dim);
        weights.hidden_norm = deterministic_values("hidden_norm", hc_dim);
        weights.fc_embedding =
            dense_linear(dim, dim, deterministic_values("fc_embedding", dim * dim));
        weights.fc_hidden = dense_linear(dim, dim, deterministic_values("fc_hidden", dim * dim));
        weights.attn_hc = MtpHcWeights {
            norm: deterministic_values("attn_hc_norm", hc_dim),
            down: dense_linear(
                rank,
                hc_dim,
                deterministic_values("attn_hc_down", rank * hc_dim),
            ),
            up: dense_linear(
                hc_dim,
                rank,
                deterministic_values("attn_hc_up", hc_dim * rank),
            ),
            inject: Some(dense_linear(
                hc,
                hc_dim,
                deterministic_values("attn_hc_inject", hc * hc_dim),
            )),
        };
        weights.mlp_hc = MtpHcWeights {
            norm: deterministic_values("mlp_hc_norm", hc_dim),
            down: dense_linear(
                rank,
                hc_dim,
                deterministic_values("mlp_hc_down", rank * hc_dim),
            ),
            up: dense_linear(
                hc_dim,
                rank,
                deterministic_values("mlp_hc_up", hc_dim * rank),
            ),
            inject: Some(dense_linear(
                hc,
                hc_dim,
                deterministic_values("mlp_hc_inject", hc * hc_dim),
            )),
        };
        weights.head_mixer = MtpHcWeights {
            norm: deterministic_values("head_norm", hc_dim),
            down: dense_linear(
                rank,
                hc_dim,
                deterministic_values("head_down", rank * hc_dim),
            ),
            up: dense_linear(hc_dim, rank, deterministic_values("head_up", hc_dim * rank)),
            inject: None,
        };
        weights.attention = MtpAttentionWeights {
            q_proj: dense_linear(q_rows, dim, deterministic_values("q_proj", q_rows * dim)),
            k_proj: dense_linear(kv_rows, dim, deterministic_values("k_proj", kv_rows * dim)),
            v_proj: dense_linear(kv_rows, dim, deterministic_values("v_proj", kv_rows * dim)),
            o_proj: dense_linear(dim, o_cols, deterministic_values("o_proj", dim * o_cols)),
            indexer_qk_proj: dense_linear(
                ix_rows,
                dim,
                deterministic_values("indexer_qk_proj", ix_rows * dim),
            ),
            q_norm: deterministic_values("q_norm", config.head_dim),
            k_norm: deterministic_values("k_norm", config.head_dim),
            indexer_q_norm: deterministic_values("indexer_q_norm", config.indexer_dim),
            indexer_k_norm: deterministic_values("indexer_k_norm", config.indexer_dim),
        };
        weights.router = dense_linear(
            config.n_experts,
            dim,
            deterministic_values("router", config.n_experts * dim),
        );
        weights.shared_expert = MtpSharedExpertWeights {
            gate_inp: deterministic_values("shared_gate_inp", dim),
            gate_proj: dense_linear(
                shared_ff,
                dim,
                deterministic_values("shared_gate_proj", shared_ff * dim),
            ),
            up_proj: dense_linear(
                shared_ff,
                dim,
                deterministic_values("shared_up_proj", shared_ff * dim),
            ),
            down_proj: dense_linear(
                dim,
                shared_ff,
                deterministic_values("shared_down_proj", dim * shared_ff),
            ),
        };
        for expert in &mut weights.experts {
            expert.gate = dense_linear(
                expert_ff,
                dim,
                deterministic_values("expert_gate", expert_ff * dim),
            );
            expert.up = dense_linear(
                expert_ff,
                dim,
                deterministic_values("expert_up", expert_ff * dim),
            );
            expert.down = dense_linear(
                dim,
                expert_ff,
                deterministic_values("expert_down", dim * expert_ff),
            );
        }
        weights
    }

    #[test]
    fn matches_independent_scalar_reference() {
        let config = Qwen4MtpConfig {
            hidden_size: 4,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 2,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-5,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hyper_connection_count: 2,
            hyper_connection_rank: 2,
            n_experts: 2,
            top_k: 1,
            expert_intermediate_size: 3,
            shared_expert_intermediate_size: 3,
            vocab_size: 5,
            max_context: 8,
            mrope_sections: None,
            norm_topk: true,
            embedding_is_rotated: false,
            routed_experts_rotated: false,
        };
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let weights = deterministic_weights(&config);
        let embedding =
            deterministic_values("shared_embedding", config.vocab_size * config.hidden_size);
        let lm_head =
            deterministic_values("shared_lm_head", config.vocab_size * config.hidden_size);
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let streams = deterministic_values(
            "target_streams",
            config.hyper_connection_count * config.hidden_size,
        );
        let token = 2u32;
        let mut cache = mtp.new_cache().unwrap();
        let actual = mtp
            .forward_step(&weights, &head, &streams, token, &mut cache)
            .unwrap();
        let expected =
            independent_reference(&config, &weights, &embedding, &lm_head, &streams, token);
        assert_close(&actual.streams, &expected.streams, 2.0e-4, "cross streams");
        assert_close(&actual.logits, &expected.logits, 2.0e-4, "cross logits");
        assert_eq!(actual.greedy_token, expected.greedy_token);
        assert!((f64::from(actual.top1_probability) - expected.top1_probability).abs() < 2.0e-4);
        assert_eq!(cache.len(), 1);
    }

    struct ReferenceOutput {
        streams: Vec<f64>,
        logits: Vec<f64>,
        greedy_token: u32,
        top1_probability: f64,
    }

    fn independent_reference(
        config: &Qwen4MtpConfig,
        weights: &Qwen4MtpWeights,
        embedding: &[f32],
        lm_head: &[f32],
        target_streams: &[f32],
        token: u32,
    ) -> ReferenceOutput {
        let dim = config.hidden_size;
        let hc = config.hyper_connection_count;
        let hc_dim = hc * dim;
        let eps = f64::from(config.rms_eps);
        let mat = |w: &[f32], rows: usize, cols: usize, x: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0f64; rows];
            for row in 0..rows {
                let mut sum = 0.0;
                for col in 0..cols {
                    sum += f64::from(w[row * cols + col]) * x[col];
                }
                out[row] = sum;
            }
            out
        };
        let mat_l = |w: &Linear, x: &[f64]| -> Vec<f64> {
            let dense = w.to_dense_matrix().unwrap();
            mat(dense.as_slice(), dense.rows(), dense.cols(), x)
        };
        let rms = |x: &[f64], w: &[f32]| -> Vec<f64> {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let scale = 1.0 / (mean + eps).sqrt();
            x.iter()
                .zip(w)
                .map(|(&v, &weight)| v * scale * (1.0 + f64::from(weight)))
                .collect()
        };
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let silu_f = |x: f64| x * sig(x);
        let hc_read_ref =
            |w: &MtpHcWeights, streams: &[f64], need_inject: bool| -> (Vec<f64>, Vec<f64>) {
                let mut hn = vec![0.0f64; hc_dim];
                for stream in 0..hc {
                    let normalized = rms(
                        &streams[stream * dim..(stream + 1) * dim],
                        &w.norm[stream * dim..(stream + 1) * dim],
                    );
                    hn[stream * dim..(stream + 1) * dim].copy_from_slice(&normalized);
                }
                let mut down = mat_l(&w.down, &hn);
                for value in &mut down {
                    *value = silu_f(*value / hc as f64);
                }
                let up = mat_l(&w.up, &down);
                let mut x = vec![0.0f64; dim];
                for stream in 0..hc {
                    for index in 0..dim {
                        x[index] += sig(up[stream * dim + index]) * hn[stream * dim + index];
                    }
                }
                for value in &mut x {
                    *value /= hc as f64;
                }
                let raw = if need_inject {
                    mat_l(w.inject.as_ref().expect("hc inject"), &hn)
                } else {
                    Vec::new()
                };
                (x, raw)
            };
        let inject = |streams: &mut [f64], y: &[f64], raw: &[f64]| {
            for stream in 0..hc {
                let weight = 2.0 * sig(raw[stream] / hc as f64);
                for index in 0..dim {
                    streams[stream * dim + index] += y[index] * weight;
                }
            }
        };

        let token = token as usize;
        let embeddings = (0..dim)
            .map(|index| f64::from(embedding[token * dim + index]))
            .collect::<Vec<_>>();
        let en = rms(&embeddings, &weights.embed_norm);
        let e2 = mat_l(&weights.fc_embedding, &en);
        let target = target_streams
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>();
        let hidden_norm = rms(&target, &weights.hidden_norm);
        let mut streams = vec![0.0f64; hc_dim];
        for stream in 0..hc {
            let source = &hidden_norm[stream * dim..(stream + 1) * dim];
            let h2 = mat_l(&weights.fc_hidden, source);
            for index in 0..dim {
                streams[stream * dim + index] = h2[index] + e2[index];
            }
        }

        let (attn_x, attn_raw) = hc_read_ref(&weights.attn_hc, &streams, true);
        let q_proj = mat_l(&weights.attention.q_proj, &attn_x);
        let v_proj = mat_l(&weights.attention.v_proj, &attn_x);
        let mut qsa_out = vec![0.0f64; config.n_heads * config.head_dim];
        let kv_ratio = config.n_heads / config.n_kv_heads;
        for head in 0..config.n_heads {
            let gate_start = head * 2 * config.head_dim + config.head_dim;
            let kv_head = head / kv_ratio;
            for d in 0..config.head_dim {
                // One token: softmax over the single visible token is 1, so the
                // attention value is the raw V head times the sigmoid gate.
                let value = v_proj[kv_head * config.head_dim + d];
                let gate = sig(q_proj[gate_start + d]);
                qsa_out[head * config.head_dim + d] = value * gate;
            }
        }
        let attn_y = mat_l(&weights.attention.o_proj, &qsa_out);
        inject(&mut streams, &attn_y, &attn_raw);

        let (mlp_x, mlp_raw) = hc_read_ref(&weights.mlp_hc, &streams, true);
        let router_logits = mat_l(&weights.router, &mlp_x);
        let max_router = router_logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let router_exp = router_logits
            .iter()
            .map(|value| (value - max_router).exp())
            .collect::<Vec<_>>();
        let router_sum = router_exp.iter().sum::<f64>();
        let router_probs = router_exp
            .iter()
            .map(|value| value / router_sum)
            .collect::<Vec<_>>();
        let mut order: Vec<usize> = (0..config.n_experts).collect();
        order.sort_by(|&a, &b| {
            router_probs[b]
                .partial_cmp(&router_probs[a])
                .unwrap()
                .then_with(|| a.cmp(&b))
        });
        order.truncate(config.top_k);
        let chosen_sum: f64 = order.iter().map(|&index| router_probs[index]).sum();
        let mut mlp_y = vec![0.0f64; dim];
        for &expert_index in &order {
            let weight = if config.norm_topk {
                router_probs[expert_index] / chosen_sum
            } else {
                router_probs[expert_index]
            };
            let expert = &weights.experts[expert_index];
            let gate = mat_l(&expert.gate, &mlp_x);
            let up = mat_l(&expert.up, &mlp_x);
            let mid = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| silu_f(g) * u)
                .collect::<Vec<_>>();
            let down = mat_l(&expert.down, &mid);
            for index in 0..dim {
                mlp_y[index] += weight * down[index];
            }
        }
        let shared = &weights.shared_expert;
        let shared_gate = mat_l(&shared.gate_proj, &mlp_x);
        let shared_up = mat_l(&shared.up_proj, &mlp_x);
        let shared_mid = shared_gate
            .iter()
            .zip(&shared_up)
            .map(|(&g, &u)| silu_f(g) * u)
            .collect::<Vec<_>>();
        let shared_y = mat_l(&shared.down_proj, &shared_mid);
        let shared_dot = shared
            .gate_inp
            .iter()
            .zip(&mlp_x)
            .map(|(&w, &x)| f64::from(w) * x)
            .sum::<f64>();
        let shared_weight = sig(shared_dot);
        for index in 0..dim {
            mlp_y[index] += shared_weight * shared_y[index];
        }
        inject(&mut streams, &mlp_y, &mlp_raw);

        let (head_x, _) = hc_read_ref(&weights.head_mixer, &streams, false);
        let logits = mat(lm_head, config.vocab_size, dim, &head_x);
        let mut best_index = 0usize;
        let mut best = logits[0];
        for (index, &value) in logits.iter().enumerate().skip(1) {
            if value > best {
                best = value;
                best_index = index;
            }
        }
        let prob_sum: f64 = logits.iter().map(|value| (value - best).exp()).sum();
        ReferenceOutput {
            streams,
            logits,
            greedy_token: best_index as u32,
            top1_probability: 1.0 / prob_sum,
        }
    }

    fn push_string(buffer: &mut Vec<u8>, value: &str) {
        buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buffer.extend_from_slice(value.as_bytes());
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    struct GgufBuilder {
        metadata: Vec<u8>,
        metadata_count: u64,
        tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                metadata: Vec::new(),
                metadata_count: 0,
                tensors: Vec::new(),
            }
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

        fn metadata_i32_array(mut self, key: &str, values: &[i32]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&5u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                self.metadata.extend_from_slice(&value.to_le_bytes());
            }
            self
        }

        fn matrix(mut self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            assert_eq!(values.len(), rows * cols, "{name} matrix values");
            self.tensors.push((
                name.to_string(),
                vec![cols as u64, rows as u64],
                f32_bytes(values),
            ));
            self
        }

        fn vector(mut self, name: &str, values: &[f32]) -> Self {
            self.tensors.push((
                name.to_string(),
                vec![values.len() as u64],
                f32_bytes(values),
            ));
            self
        }

        fn stack(
            mut self,
            name: &str,
            experts: usize,
            rows: usize,
            cols: usize,
            values: &[f32],
        ) -> Self {
            assert_eq!(values.len(), experts * rows * cols, "{name} stack values");
            self.tensors.push((
                name.to_string(),
                vec![cols as u64, rows as u64, experts as u64],
                f32_bytes(values),
            ));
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
            let mut offsets = Vec::new();
            for (_, _, data) in &self.tensors {
                offsets.push(payload.len() as u64);
                payload.extend_from_slice(data);
            }
            for ((name, dims, _), offset) in self.tensors.iter().zip(offsets) {
                push_string(&mut header, name);
                header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for dim in dims {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                header.extend_from_slice(&0u32.to_le_bytes());
                header.extend_from_slice(&offset.to_le_bytes());
            }
            let data_offset = header.len().div_ceil(32) * 32;
            header.resize(data_offset, 0);
            header.extend_from_slice(&payload);
            header
        }
    }

    #[test]
    fn loader_reads_nextn_config_and_weights_from_synthetic_gguf() {
        let dim = 2usize;
        let hc = 1usize;
        let rank = 1usize;
        let hc_dim = hc * dim;
        let i_moe = 2usize;
        let i_shared = 2usize;
        let n_experts = 1usize;
        let n_heads = 1usize;
        let n_kv = 1usize;
        let head_dim = 2usize;
        let ixh = 1usize;
        let ixd = 2usize;
        let vocab = 3usize;
        let block = 1usize;
        let prefix = format!("blk.{block}.");
        let zeros = |count: usize| vec![0.0f32; count];
        let eh: Vec<f32> = (1..=8).map(|value| value as f32).collect();
        let builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_u32("qwen4exp.embedding_length", dim as u32)
            .metadata_u32("qwen4exp.block_count", 2)
            .metadata_u32("qwen4exp.nextn_predict_layers", 1)
            .metadata_u32("qwen4exp.context_length", 4)
            .metadata_u32("qwen4exp.attention.head_count", n_heads as u32)
            .metadata_u32("qwen4exp.attention.head_count_kv", n_kv as u32)
            .metadata_u32("qwen4exp.attention.key_length", head_dim as u32)
            .metadata_u32("qwen4exp.attention.value_length", head_dim as u32)
            .metadata_u32("qwen4exp.rope.dimension_count", 2)
            .metadata_i32_array("qwen4exp.rope.dimension_sections", &[1, 0, 0])
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6)
            .metadata_u32("qwen4exp.attention.indexer.head_count", ixh as u32)
            .metadata_u32("qwen4exp.attention.indexer.key_length", ixd as u32)
            .metadata_u32("qwen4exp.attention.indexer.top_k", 4)
            .metadata_i32_array("qwen4exp.attention.compress_ratios", &[0, 4])
            .metadata_u32("qwen4exp.expert_count", n_experts as u32)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", i_moe as u32)
            .metadata_u32(
                "qwen4exp.expert_shared_feed_forward_length",
                i_shared as u32,
            )
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", hc as u32)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", rank as u32)
            .metadata_u32("qwen4exp.vocab_size", vocab as u32)
            .matrix(&format!("{prefix}nextn.eh_proj.weight"), 2 * dim, dim, &eh)
            .vector(&format!("{prefix}nextn.enorm.weight"), &zeros(dim))
            .vector(&format!("{prefix}nextn.hnorm.weight"), &zeros(hc_dim))
            .vector(
                &format!("{prefix}nextn.hc_head_norm.weight"),
                &zeros(hc_dim),
            )
            .matrix(
                &format!("{prefix}nextn.hc_head_down.weight"),
                rank,
                hc_dim,
                &zeros(rank * hc_dim),
            )
            .matrix(
                &format!("{prefix}nextn.hc_head_up.weight"),
                hc_dim,
                rank,
                &zeros(hc_dim * rank),
            )
            .vector(&format!("{prefix}hc_attn_norm.weight"), &zeros(hc_dim))
            .matrix(
                &format!("{prefix}hc_attn_down_inject.weight"),
                rank + hc,
                hc_dim,
                &zeros((rank + hc) * hc_dim),
            )
            .matrix(
                &format!("{prefix}hc_attn_up.weight"),
                hc_dim,
                rank,
                &zeros(hc_dim * rank),
            )
            .vector(&format!("{prefix}hc_ffn_norm.weight"), &zeros(hc_dim))
            .matrix(
                &format!("{prefix}hc_ffn_down_inject.weight"),
                rank + hc,
                hc_dim,
                &zeros((rank + hc) * hc_dim),
            )
            .matrix(
                &format!("{prefix}hc_ffn_up.weight"),
                hc_dim,
                rank,
                &zeros(hc_dim * rank),
            )
            .matrix(
                &format!("{prefix}attn_q.weight"),
                n_heads * 2 * head_dim,
                dim,
                &zeros(n_heads * 2 * head_dim * dim),
            )
            .matrix(
                &format!("{prefix}attn_k.weight"),
                n_kv * head_dim,
                dim,
                &zeros(n_kv * head_dim * dim),
            )
            .matrix(
                &format!("{prefix}attn_v.weight"),
                n_kv * head_dim,
                dim,
                &zeros(n_kv * head_dim * dim),
            )
            .matrix(
                &format!("{prefix}attn_output.weight"),
                dim,
                n_heads * head_dim,
                &zeros(dim * n_heads * head_dim),
            )
            .matrix(
                &format!("{prefix}indexer.q_proj.weight"),
                ixh * ixd,
                dim,
                &zeros(ixh * ixd * dim),
            )
            .matrix(
                &format!("{prefix}indexer.k_proj.weight"),
                ixd,
                dim,
                &zeros(ixd * dim),
            )
            .vector(&format!("{prefix}attn_q_norm.weight"), &zeros(head_dim))
            .vector(&format!("{prefix}attn_k_norm.weight"), &zeros(head_dim))
            .vector(&format!("{prefix}indexer.q_layernorm.weight"), &zeros(ixd))
            .vector(&format!("{prefix}indexer.k_layernorm.weight"), &zeros(ixd))
            .matrix(
                &format!("{prefix}ffn_gate_inp.weight"),
                n_experts,
                dim,
                &zeros(n_experts * dim),
            )
            .vector(&format!("{prefix}ffn_gate_inp_shexp.weight"), &zeros(dim))
            .matrix(
                &format!("{prefix}ffn_gate_shexp.weight"),
                i_shared,
                dim,
                &zeros(i_shared * dim),
            )
            .matrix(
                &format!("{prefix}ffn_up_shexp.weight"),
                i_shared,
                dim,
                &zeros(i_shared * dim),
            )
            .matrix(
                &format!("{prefix}ffn_down_shexp.weight"),
                dim,
                i_shared,
                &zeros(dim * i_shared),
            )
            .stack(
                &format!("{prefix}ffn_gate_exps.weight"),
                n_experts,
                i_moe,
                dim,
                &zeros(n_experts * i_moe * dim),
            )
            .stack(
                &format!("{prefix}ffn_up_exps.weight"),
                n_experts,
                i_moe,
                dim,
                &zeros(n_experts * i_moe * dim),
            )
            .stack(
                &format!("{prefix}ffn_down_exps.weight"),
                n_experts,
                dim,
                i_moe,
                &zeros(n_experts * dim * i_moe),
            );
        let bytes = builder.build();
        let path = std::env::temp_dir().join(format!(
            "bitinf_qwen4_mtp_loader_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, bytes).unwrap();
        let model = Model::open_path(&path).unwrap();
        let options = Qwen4MtpLoadOptions {
            max_context: Some(4),
            max_total_elements: Some(1_000_000),
            norms_include_offset: false,
            embedding_is_rotated: false,
            routed_experts_rotated: false,
        };
        let config = Qwen4MtpConfig::from_model(&model, 0, &options).unwrap();
        assert_eq!(config.hidden_size, dim);
        assert_eq!(config.hyper_connection_count, hc);
        assert_eq!(config.compression_ratio, 4);
        assert_eq!(config.vocab_size, vocab);
        let weights = Qwen4MtpWeights::from_model(&model, &config, 0, &options).unwrap();
        assert_eq!(
            linear_values(&weights.fc_embedding),
            vec![1.0, 2.0, 3.0, 4.0],
            "embedding half of eh_proj"
        );
        assert_eq!(
            linear_values(&weights.fc_hidden),
            vec![5.0, 6.0, 7.0, 8.0],
            "hidden half of eh_proj"
        );
        assert_eq!(weights.experts.len(), 1);
        let expert = &weights.experts[0];
        assert_eq!(
            (expert.gate.out_features(), expert.gate.in_features()),
            (i_moe, dim)
        );
        assert_eq!(
            (
                weights.attention.indexer_qk_proj.out_features(),
                weights.attention.indexer_qk_proj.in_features()
            ),
            ((ixh + 1) * ixd, dim)
        );
        assert_eq!(config.mrope_sections, Some(vec![1, 0, 0]));
        let (mtp, loaded) = Qwen4MtpWeights::load_layer(&model, 0, &options).unwrap();
        assert_eq!(mtp.config(), &config);
        assert_eq!(loaded.fc_hidden, weights.fc_hidden);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cache_truncate_replays_the_exact_qsa_prefix() {
        let config = tiny_config();
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let weights = deterministic_weights(&config);
        let embedding = deterministic_values("embedding", config.vocab_size * config.hidden_size);
        let lm_head = deterministic_values("lm_head", config.vocab_size * config.hidden_size);
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let streams = deterministic_values(
            "streams",
            config.hyper_connection_count * config.hidden_size,
        );
        let mut cache = mtp.new_cache().unwrap();
        let step0 = mtp
            .forward_step(&weights, &head, &streams, 0, &mut cache)
            .unwrap();
        let step1 = mtp
            .forward_step(
                &weights,
                &head,
                &step0.streams,
                step0.greedy_token,
                &mut cache,
            )
            .unwrap();
        let full_cache = cache.clone();

        cache.truncate(1).unwrap();
        assert_eq!(cache.len(), 1);
        let replayed = mtp
            .forward_step(
                &weights,
                &head,
                &step0.streams,
                step0.greedy_token,
                &mut cache,
            )
            .unwrap();
        assert_eq!(replayed, step1);
        assert_eq!(cache, full_cache);
        assert!(matches!(
            cache.truncate(3),
            Err(MtpError::InvalidInput {
                what: "cache_truncate",
                ..
            })
        ));
        cache.truncate(0).unwrap();
        assert!(cache.is_empty());
        let step0_after_reset = mtp
            .forward_step(&weights, &head, &streams, 0, &mut cache)
            .unwrap();
        assert_eq!(step0_after_reset, step0);
    }

    #[test]
    fn fwht128_is_normalized_and_involutive() {
        let original: Vec<f32> = (0..256)
            .map(|index| (index as f32 * 0.37).sin() + 0.25)
            .collect();
        let mut transformed = original.clone();
        fwht128_in_place(&mut transformed).unwrap();
        let norm_after: f32 = transformed.iter().map(|v| v * v).sum();
        let norm_before: f32 = original.iter().map(|v| v * v).sum();
        assert!((norm_after - norm_before).abs() < 1e-3);
        fwht128_in_place(&mut transformed).unwrap();
        assert_close(
            &transformed,
            &original.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            2e-5,
            "fwht inverse",
        );
    }

    #[test]
    fn mrope_positions_are_cached_truncated_and_text_equivalent() {
        let mut config = tiny_config();
        config.n_heads = 1;
        config.head_dim = 6;
        config.rope_dim = 6;
        config.indexer_dim = 6;
        config.max_context = 8;
        config.mrope_sections = Some(vec![1, 1, 1]);
        assert!(Qwen4Mtp::new(config.clone()).is_ok());
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let weights = deterministic_weights(&config);
        let embedding =
            deterministic_values("mrope_embedding", config.vocab_size * config.hidden_size);
        let lm_head = deterministic_values("mrope_lm_head", config.vocab_size * config.hidden_size);
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let streams = deterministic_values(
            "mrope_streams",
            config.hyper_connection_count * config.hidden_size,
        );

        let pos0 = Qwen4Position3D::new(1, 2, 3);
        let pos1 = Qwen4Position3D::new(1, 1, 4);
        let mut cache = mtp.new_cache().unwrap();
        let step0 = mtp
            .forward_step_at(&weights, &head, &streams, 0, pos0, &mut cache)
            .unwrap();
        let step1 = mtp
            .forward_step_at(
                &weights,
                &head,
                &step0.streams,
                step0.greedy_token,
                pos1,
                &mut cache,
            )
            .unwrap();
        assert_eq!(cache.positions(), &[pos0, pos1]);
        assert_eq!(cache.position_at(0), Some(pos0));
        assert_eq!(cache.position_at(1), Some(pos1));
        let full_cache = cache.clone();
        cache.truncate(1).unwrap();
        assert_eq!(cache.positions(), &[pos0]);
        assert_eq!(cache.position_at(1), None);
        let replay = mtp
            .forward_step_at(
                &weights,
                &head,
                &step0.streams,
                step0.greedy_token,
                pos1,
                &mut cache,
            )
            .unwrap();
        assert_eq!(replay, step1);
        assert_eq!(cache, full_cache);

        // Text positions through the explicit API equal the standard step.
        let mut text_cache = mtp.new_cache().unwrap();
        let text_step = mtp
            .forward_step(&weights, &head, &streams, 0, &mut text_cache)
            .unwrap();
        let mut explicit_cache = mtp.new_cache().unwrap();
        let explicit_step = mtp
            .forward_step_at(
                &weights,
                &head,
                &streams,
                0,
                Qwen4Position3D::text(0),
                &mut explicit_cache,
            )
            .unwrap();
        assert_eq!(text_step, explicit_step);
        assert_eq!(text_cache, explicit_cache);

        // Malformed sections and non-text positions on a text-only config are typed.
        let mut bad = config.clone();
        bad.rope_dim = 2;
        assert!(matches!(
            Qwen4Mtp::new(bad),
            Err(MtpError::UnsupportedVariant {
                feature: "mrope_sections",
                ..
            })
        ));
        let text_only = Qwen4Mtp::new(tiny_config()).unwrap();
        let text_weights = deterministic_weights(&tiny_config());
        let text_embedding = deterministic_values(
            "text_embedding",
            tiny_config().vocab_size * tiny_config().hidden_size,
        );
        let text_head = deterministic_values(
            "text_head",
            tiny_config().vocab_size * tiny_config().hidden_size,
        );
        let text_shared_head = MtpDenseSharedHead::new(
            &text_embedding,
            &text_head,
            tiny_config().vocab_size,
            tiny_config().hidden_size,
        )
        .unwrap();
        let text_streams = deterministic_values(
            "text_streams",
            tiny_config().hyper_connection_count * tiny_config().hidden_size,
        );
        let mut cache = text_only.new_cache().unwrap();
        assert!(matches!(
            text_only.forward_step_at(
                &text_weights,
                &text_shared_head,
                &text_streams,
                0,
                pos0,
                &mut cache
            ),
            Err(MtpError::UnsupportedVariant {
                feature: "position_mode",
                ..
            })
        ));
    }

    fn raw_bf16_linear_pair(linear: &Linear) -> (Linear, Linear) {
        let dense = linear.to_dense_matrix().expect("dense linear");
        let rows = dense.rows();
        let cols = dense.cols();
        let mut bytes = Vec::with_capacity(dense.as_slice().len() * 2);
        let mut rounded = Vec::with_capacity(dense.as_slice().len());
        for &value in dense.as_slice() {
            let bits = value.to_bits();
            let high = (bits >> 16) as u16;
            bytes.extend_from_slice(&high.to_le_bytes());
            rounded.push(f32::from_bits(u32::from(high) << 16));
        }
        let raw = Linear::new_raw(DType::BF16, rows, cols, bytes, None).expect("raw bf16 linear");
        let dense = Linear::new(Matrix::new(rows, cols, rounded).unwrap(), None).expect("dense");
        (raw, dense)
    }

    fn raw_bf16_hc_pair(weights: &MtpHcWeights) -> (MtpHcWeights, MtpHcWeights) {
        let (raw_down, dense_down) = raw_bf16_linear_pair(&weights.down);
        let (raw_up, dense_up) = raw_bf16_linear_pair(&weights.up);
        let (raw_inject, dense_inject) = match &weights.inject {
            Some(inject) => {
                let (raw, dense) = raw_bf16_linear_pair(inject);
                (Some(raw), Some(dense))
            }
            None => (None, None),
        };
        (
            MtpHcWeights {
                norm: weights.norm.clone(),
                down: raw_down,
                up: raw_up,
                inject: raw_inject,
            },
            MtpHcWeights {
                norm: weights.norm.clone(),
                down: dense_down,
                up: dense_up,
                inject: dense_inject,
            },
        )
    }

    fn raw_bf16_attention_pair(
        weights: &MtpAttentionWeights,
    ) -> (MtpAttentionWeights, MtpAttentionWeights) {
        let (raw_q, dense_q) = raw_bf16_linear_pair(&weights.q_proj);
        let (raw_k, dense_k) = raw_bf16_linear_pair(&weights.k_proj);
        let (raw_v, dense_v) = raw_bf16_linear_pair(&weights.v_proj);
        let (raw_o, dense_o) = raw_bf16_linear_pair(&weights.o_proj);
        let (raw_ix, dense_ix) = raw_bf16_linear_pair(&weights.indexer_qk_proj);
        (
            MtpAttentionWeights {
                q_proj: raw_q,
                k_proj: raw_k,
                v_proj: raw_v,
                o_proj: raw_o,
                indexer_qk_proj: raw_ix,
                q_norm: weights.q_norm.clone(),
                k_norm: weights.k_norm.clone(),
                indexer_q_norm: weights.indexer_q_norm.clone(),
                indexer_k_norm: weights.indexer_k_norm.clone(),
            },
            MtpAttentionWeights {
                q_proj: dense_q,
                k_proj: dense_k,
                v_proj: dense_v,
                o_proj: dense_o,
                indexer_qk_proj: dense_ix,
                q_norm: weights.q_norm.clone(),
                k_norm: weights.k_norm.clone(),
                indexer_q_norm: weights.indexer_q_norm.clone(),
                indexer_k_norm: weights.indexer_k_norm.clone(),
            },
        )
    }

    fn raw_bf16_shared_pair(
        weights: &MtpSharedExpertWeights,
    ) -> (MtpSharedExpertWeights, MtpSharedExpertWeights) {
        let (raw_g, dense_g) = raw_bf16_linear_pair(&weights.gate_proj);
        let (raw_u, dense_u) = raw_bf16_linear_pair(&weights.up_proj);
        let (raw_d, dense_d) = raw_bf16_linear_pair(&weights.down_proj);
        (
            MtpSharedExpertWeights {
                gate_inp: weights.gate_inp.clone(),
                gate_proj: raw_g,
                up_proj: raw_u,
                down_proj: raw_d,
            },
            MtpSharedExpertWeights {
                gate_inp: weights.gate_inp.clone(),
                gate_proj: dense_g,
                up_proj: dense_u,
                down_proj: dense_d,
            },
        )
    }

    fn raw_bf16_expert_pair(weights: &MtpExpertWeights) -> (MtpExpertWeights, MtpExpertWeights) {
        let (raw_g, dense_g) = raw_bf16_linear_pair(&weights.gate);
        let (raw_u, dense_u) = raw_bf16_linear_pair(&weights.up);
        let (raw_d, dense_d) = raw_bf16_linear_pair(&weights.down);
        (
            MtpExpertWeights {
                gate: raw_g,
                up: raw_u,
                down: raw_d,
            },
            MtpExpertWeights {
                gate: dense_g,
                up: dense_u,
                down: dense_d,
            },
        )
    }

    fn raw_bf16_weight_pair(weights: &Qwen4MtpWeights) -> (Qwen4MtpWeights, Qwen4MtpWeights) {
        let (raw_fc_embedding, dense_fc_embedding) = raw_bf16_linear_pair(&weights.fc_embedding);
        let (raw_fc_hidden, dense_fc_hidden) = raw_bf16_linear_pair(&weights.fc_hidden);
        let (raw_router, dense_router) = raw_bf16_linear_pair(&weights.router);
        let (raw_attn_hc, dense_attn_hc) = raw_bf16_hc_pair(&weights.attn_hc);
        let (raw_mlp_hc, dense_mlp_hc) = raw_bf16_hc_pair(&weights.mlp_hc);
        let (raw_head_mixer, dense_head_mixer) = raw_bf16_hc_pair(&weights.head_mixer);
        let (raw_attention, dense_attention) = raw_bf16_attention_pair(&weights.attention);
        let (raw_shared, dense_shared) = raw_bf16_shared_pair(&weights.shared_expert);
        let mut raw_experts = Vec::with_capacity(weights.experts.len());
        let mut dense_experts = Vec::with_capacity(weights.experts.len());
        for expert in &weights.experts {
            let (raw, dense) = raw_bf16_expert_pair(expert);
            raw_experts.push(raw);
            dense_experts.push(dense);
        }
        (
            Qwen4MtpWeights {
                embed_norm: weights.embed_norm.clone(),
                hidden_norm: weights.hidden_norm.clone(),
                fc_embedding: raw_fc_embedding,
                fc_hidden: raw_fc_hidden,
                attn_hc: raw_attn_hc,
                mlp_hc: raw_mlp_hc,
                head_mixer: raw_head_mixer,
                attention: raw_attention,
                router: raw_router,
                shared_expert: raw_shared,
                experts: raw_experts,
            },
            Qwen4MtpWeights {
                embed_norm: weights.embed_norm.clone(),
                hidden_norm: weights.hidden_norm.clone(),
                fc_embedding: dense_fc_embedding,
                fc_hidden: dense_fc_hidden,
                attn_hc: dense_attn_hc,
                mlp_hc: dense_mlp_hc,
                head_mixer: dense_head_mixer,
                attention: dense_attention,
                router: dense_router,
                shared_expert: dense_shared,
                experts: dense_experts,
            },
        )
    }

    #[test]
    fn raw_bf16_mtp_matrices_match_dense_forward_exactly() {
        let config = tiny_config();
        let mtp = Qwen4Mtp::new(config.clone()).unwrap();
        let dense_source = deterministic_weights(&config);
        let (raw_weights, dense_weights) = raw_bf16_weight_pair(&dense_source);

        assert!(raw_weights.fc_embedding.is_raw());
        assert!(raw_weights.fc_hidden.is_raw());
        assert!(raw_weights.attention.q_proj.is_raw());
        assert!(raw_weights.attention.indexer_qk_proj.is_raw());
        assert!(raw_weights.router.is_raw());
        assert!(raw_weights.shared_expert.down_proj.is_raw());
        assert!(raw_weights.experts[0].gate.is_raw());
        assert!(raw_weights.attn_hc.down.is_raw());
        assert!(raw_weights
            .attn_hc
            .inject
            .as_ref()
            .expect("inject")
            .is_raw());
        assert!(raw_weights.head_mixer.inject.is_none());
        assert_eq!(raw_weights.fc_embedding.weight_dtype(), DType::BF16);
        assert_eq!(raw_weights.experts[0].down.weight_dtype(), DType::BF16);

        let embedding =
            deterministic_values("shared_embedding", config.vocab_size * config.hidden_size);
        let lm_head =
            deterministic_values("shared_lm_head", config.vocab_size * config.hidden_size);
        let head =
            MtpDenseSharedHead::new(&embedding, &lm_head, config.vocab_size, config.hidden_size)
                .unwrap();
        let streams = deterministic_values(
            "target_streams",
            config.hyper_connection_count * config.hidden_size,
        );
        let token = 2u32;
        let mut raw_cache = mtp.new_cache().unwrap();
        let raw_output = mtp
            .forward_step(&raw_weights, &head, &streams, token, &mut raw_cache)
            .unwrap();
        let mut dense_cache = mtp.new_cache().unwrap();
        let dense_output = mtp
            .forward_step(&dense_weights, &head, &streams, token, &mut dense_cache)
            .unwrap();
        assert_eq!(raw_output.streams, dense_output.streams);
        assert_eq!(raw_output.logits, dense_output.logits);
        assert_eq!(raw_output.greedy_token, dense_output.greedy_token);
        assert_eq!(raw_output.top1_probability, dense_output.top1_probability);
    }
}
