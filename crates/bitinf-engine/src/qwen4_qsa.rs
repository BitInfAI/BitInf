//! Bounded Qwen4 QSA compressed/indexed attention reference with optional Metal
//! projection and selected-token attention dispatch.
//!
//! References (baseline `4f07a6b18`):
//!
//! * `engine/src/q4lite/q4_attn.hpp` / `q4_attn.cu` — projection layouts, gammas
//!   (`1 + norm.weight`), partial RoPE, indexer pooling, selection width and gated output.
//! * `engine/tests/q4lite/q4_attn_ref.py::attn_ref` — HF-equivalent scalar semantics,
//!   including per-head ReLU indexer scores divided by `sqrt(indexer_dim)`, top-group
//!   selection with ties broken by lowest group index, unfinished-tail token inclusion,
//!   and `1 / sqrt(head_dim)` scaled GQA attention followed by sigmoid gate.
//! * the reference `kernels/qsa.hpp` and `qsa_select.hpp` headers — compressed-key
//!   group geometry (`compression_ratio = 4`), causal query step records, and GQA
//!   mapping by integer division (`kv_head = q_head / (n_heads / n_kv_heads)`).
//!
//! This module is a correctness reference for the QSA block. It implements:
//!
//! * linear projections from hidden states for `q_proj`, `k_proj`, `v_proj` and
//!   `indexer_qk_proj`;
//! * q/k and indexer-query RMSNorm (`1 + weight`) and partial NeoX RoPE;
//! * raw indexer-key caching and mean-over-group compressed keys with RMSNorm + RoPE
//!   at the group's first position;
//! * causal complete-group scoring, top-group selection, and unfinished-tail token
//!   selection; group scores include the HF reference `1 / sqrt(indexer_dim)` positive
//!   scale, which leaves selection order unchanged relative to the reference raw score kernel;
//! * scaled GQA attention over exactly the selected tokens and sigmoid-gated output;
//! * KV storage formats: F32, INT8 (per-64-value FP16 scale, codes in `[-127, 127]`),
//!   FP8 E4M3 (per-64-value FP16 scale), Q4_0 with orthonormal FWHT-256 rotation
//!   (32-value blocks, FP16 scale, 4-bit codes), and Seal4/Seal2 block-16 codec
//!   (128-token FP16 sink, 256-token FP16 ring, 32-token seal lag, per-channel
//!   mean q4 + FWHT-128/Rademacher + 4-bit/2-bit Lloyd-Max residuals), following the reference
//!   `kernels/kv_q8.hpp`, `kernels/kv_fp8.hpp`, `kernels/kv_q4.hpp`,
//!   `src/kernels/cuda/kv_q8.cu`, `src/kernels/cuda/kv_q4.cu` and
//!   `q4lite/q4_sealkv_bw.hpp/.cu`.
//!   Quantized cells are dequantized into F32 (with the FP16 gather rounding of the
//!   reference kernels) before attention scoring/value mixing. For Q4_0, K/V are rotated
//!   with FWHT-256 on append, attention queries are rotated the same way, and the
//!   attention value mix is rotated back before the output gate. SealKV returns decoded
//!   K/V in the original model domain. Selection always uses the F32 pooled indexer keys.
//!
//! # Integration contract for `qwen4_engine`

//! `qwen4_engine` constructs one block/cache per QSA full-attention layer, converts
//! GGUF-stored norm gammas (`1 + w`) to raw `w`, and passes FWHT-128-rotated
//! activations when `qwen4exp.dense_rot=1`.
//!
//! A QSA layer should construct one [`Qwen4Qsa`] and one [`QsaCache`] per full-attention
//! layer from its architecture metadata. [`Qwen4Qsa::forward_projected`] is the natural
//! integration point for `qwen4_engine` because that engine already computes projections
//! with `Linear`: pass the existing `q_proj`, `k_proj`, `v_proj` and
//! `indexer.index_qk_proj` outputs and the raw norm weights, then feed the returned
//! `[tokens, n_heads * head_dim]` tensor directly to `o_proj`. The returned tensor has
//! already been multiplied by `sigmoid(gate)`, so the engine must not apply its plain
//! attention gate a second time.
//!
//! Expected layouts:
//!
//! * `q_proj` output: `[tokens, n_heads, 2 * head_dim]`, per head
//!   `[query (head_dim) | gate (head_dim)]`.
//! * `k_proj` / `v_proj` output: `[tokens, n_kv_heads, head_dim]`.
//! * `indexer_qk_proj` output: `[tokens, (indexer_heads + 1) * indexer_dim]`,
//!   `[indexer query heads (indexer_dim each) | one raw key (indexer_dim)]`.
//! * `q_norm` / `k_norm`: `[head_dim]`; `indexer_q_norm` / `indexer_k_norm`:
//!   `[indexer_dim]`. These are raw `*.weight` values; normalization applies `1 + w`.
//! * Linear weights for [`Qwen4Qsa::project_tokens`] are row-major `[out, hidden]`,
//!   matching `Linear { weight: [out, in] }` in this crate.
//!
//! `QsaCache` stores F32, INT8, FP8, Q4_0 or Seal4/Seal2 K/V (chosen by
//! [`Qwen4QsaConfig::kv_format`]), raw indexer keys and completed pooled indexer keys
//! and is advanced only by successful calls. INT8/FP8 are symmetric (zero point 0), use
//! one stored FP16 scale per 64-value head group (`max|x| / 127` for INT8,
//! `max|x| / 448` for FP8 E4M3), and require `head_dim % 64 == 0`. Q4_0 uses the
//! reference rotated convention (orthonormal FWHT-256 per head, signed-max q4_0 scale over
//! 32-value blocks) and requires `head_dim % 256 == 0`. Seal4/Seal2 require
//! `head_dim % 128 == 0`; tokens below 128 use the FP16 sink, tokens below
//! `sealed_until` use block-16 compressed blocks, and the remaining recent tokens use
//! the FP16 ring, with blocks sealed only once they are at least 32 tokens behind the
//! append end. `key`/`value` return dequantized `Vec<f32>` rows in the original model
//! domain for every format; internal attention for Q4_0 reads the stored rotated domain
//! and rotates the query/output around the score and value mix, while SealKV blocks are
//! decoded/inverse-rotated on read. For `qwen4_engine`, selecting a format is just
//! `config.kv_format`; no public forward/layout change is required. Token cache
//! indices are contiguous and start at zero; `forward_projected_at` / `forward_at`
//! additionally accept explicit per-token [`Qwen4Position3D`] values and cache them,
//! enabling section-wise temporal/height/width M-RoPE (`QsaPositionMode::MRope` +
//! `mrope_sections`). Text positions (`temporal == height == width`) remain exactly
//! standard half-split RoPE. Sliding-window attention, speculative rollback/verify,
//! RoPE scaling, and local/fused indexer kernels remain outside the minimal API.
//!
//! Scope: the scalar F32 loops remain the reference and CPU fallback; F32, INT8/FP8/Q4_0
//! and Seal2/Seal4 KV are implemented. On macOS, [`crate::metal_qwen`] routes large
//! projections through Metal GEMV when `tokens * output_dim * hidden_size >= 16384`
//! (one GEMV per token) and selected-token attention through Metal GQA when
//! `selected_tokens * n_heads * head_dim >= 32768` (gathered decoded F32 K/V rows in
//! `[selected, n_kv_heads, head_dim]` layout). The thread-local Metal policy (including
//! `BITINF_METAL=off`) selects Metal or the scalar path; Q4_0 FWHT-256 query/output
//! rotations and the sigmoid output gate remain in this module. Indexer selection,
//! norm/RoPE, KV codecs, and projection weights stay scalar/F32 in this API (quantized
//! projection weights are not accepted); SIMD, CUDA/HIP kernels, and performance parity
//! are not claimed.

use std::fmt;

use crate::tensors::f16_to_f32;

const KV_QUANT_GROUP: usize = 64;
const KV_FP8_MAX: f32 = 448.0;
const SEAL_BLOCK_TOKS: usize = 16;
const SEAL_SINK_TOKS: usize = 128;
const SEAL_RING_TOKS: usize = 256;
const SEAL_LAG_TOKS: usize = 32;
const SEAL_HALF_DIM: usize = 128;
const SEAL_LLOYD2: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];
#[allow(clippy::approx_constant)]
const SEAL_LLOYD4: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568,
    0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
];
const SEAL_MID2: [f32; 3] = [-0.9816, 0.0, 0.9816];
const SEAL_MID4: [f32; 15] = [
    -2.4008, -1.8435, -1.4371, -1.09925, -0.79955, -0.5224, -0.2582, 0.0, 0.2582, 0.5224, 0.79955,
    1.09925, 1.4371, 1.8435, 2.4008,
];

/// KV-cache storage formats represented by Qwen4 and the reference. All enum variants are
/// implemented by this scalar cache; unsupported configuration variants remain typed
/// errors (for example non-4 compression or bad head widths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QsaKvFormat {
    #[default]
    F32,
    Int8,
    Fp8,
    Q4,
    Seal4,
    Seal2,
}

/// Position encoding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QsaPositionMode {
    /// Text positions: all streams equal the token position (standard RoPE).
    #[default]
    Text,
    /// 3D M-RoPE using `mrope_sections` (temporal, height, width).
    MRope,
}

/// 3D M-RoPE position for one token: temporal, height, width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen4Position3D {
    pub temporal: usize,
    pub height: usize,
    pub width: usize,
}

impl Qwen4Position3D {
    pub const fn new(temporal: usize, height: usize, width: usize) -> Self {
        Self {
            temporal,
            height,
            width,
        }
    }

    /// Text position: all M-RoPE streams equal the scalar token position.
    pub const fn text(position: usize) -> Self {
        Self {
            temporal: position,
            height: position,
            width: position,
        }
    }

    /// True when all three streams are equal.
    pub fn is_text(&self) -> bool {
        self.temporal == self.height && self.height == self.width
    }
}

/// Validate M-RoPE section lengths: at least temporal/height/width sections,
/// summing to `rope_dim / 2`, with only zero trailing padding sections.
pub fn validate_mrope_sections(rope_dim: usize, sections: &[usize]) -> Result<(), String> {
    if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
        return Err(format!("rope_dim {rope_dim} must be even and positive"));
    }
    if sections.len() < 3 {
        return Err(format!(
            "M-RoPE needs at least 3 sections (temporal, height, width), got {}",
            sections.len()
        ));
    }
    let half = rope_dim / 2;
    let mut sum = 0usize;
    for (index, &section) in sections.iter().enumerate() {
        if index >= 3 && section != 0 {
            return Err(format!(
                "M-RoPE only supports temporal/height/width sections plus trailing zeros; section[{index}]={section}"
            ));
        }
        sum = sum
            .checked_add(section)
            .ok_or_else(|| "M-RoPE section sum overflow".to_string())?;
    }
    if sum != half {
        return Err(format!(
            "M-RoPE sections {sections:?} sum to {sum}, expected rope_dim/2={half}"
        ));
    }
    Ok(())
}

/// Stream position for one half-split rotary pair under validated sections.
pub fn mrope_stream_position(position: Qwen4Position3D, sections: &[usize], pair: usize) -> usize {
    let temporal = sections.first().copied().unwrap_or(0);
    let height = sections.get(1).copied().unwrap_or(0);
    if pair < temporal {
        position.temporal
    } else if pair < temporal + height {
        position.height
    } else {
        position.width
    }
}

/// Configuration for the Qwen4 QSA block.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4QsaConfig {
    /// Main attention query heads.
    pub n_heads: usize,
    /// Main attention KV heads (`n_heads` must be a multiple).
    pub n_kv_heads: usize,
    /// Width of one Q/K/V attention head.
    pub head_dim: usize,
    /// Number of rotated dimensions at the front of each head and indexer vector.
    pub rope_dim: usize,
    /// RoPE base (`rope.freq_base`), typically `1e7` for Qwen4 text.
    pub rope_theta: f64,
    /// RMSNorm epsilon used by Q/K and both indexer layernorms.
    pub rms_eps: f32,
    /// Number of indexer query heads.
    pub indexer_heads: usize,
    /// Indexer query/key width.
    pub indexer_dim: usize,
    /// Number of tokens pooled into one complete compressed indexer group.
    pub compression_ratio: usize,
    /// Total selected-token budget (groups * compression_ratio plus unfinished tail).
    pub indexer_top_k: usize,
    /// Hidden-state width for [`Qwen4Qsa::project_tokens`].
    pub hidden_size: usize,
    /// Maximum number of cached positions.
    pub max_context: usize,
    /// KV storage format; F32, INT8, FP8, Q4_0, Seal4 and Seal2 are implemented.
    pub kv_format: QsaKvFormat,
    /// Position mode (`Text` or section-wise 3D `MRope`).
    pub position_mode: QsaPositionMode,
    /// M-RoPE pair counts for temporal/height/width sections (optional trailing
    /// zero padding), required for [`QsaPositionMode::MRope`].
    pub mrope_sections: Option<Vec<usize>>,
}

impl Default for Qwen4QsaConfig {
    fn default() -> Self {
        Self {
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
            hidden_size: 2048,
            max_context: 32_768,
            kv_format: QsaKvFormat::F32,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        }
    }
}

impl Qwen4QsaConfig {
    /// Validate dimensions and reject unimplemented reference variants with typed errors.
    pub fn validate(&self) -> Result<(), QsaError> {
        match self.kv_format {
            QsaKvFormat::F32 => {}
            QsaKvFormat::Int8 | QsaKvFormat::Fp8 => {
                if !self.head_dim.is_multiple_of(KV_QUANT_GROUP) {
                    return Err(QsaError::InvalidConfig {
                        field: "head_dim",
                        message: format!(
                            "{} must be a multiple of {KV_QUANT_GROUP} for {:?} KV cache",
                            self.head_dim, self.kv_format
                        ),
                    });
                }
            }
            QsaKvFormat::Q4 => {
                if !self.head_dim.is_multiple_of(256) {
                    return Err(QsaError::InvalidConfig {
                        field: "head_dim",
                        message: format!(
                            "{} must be a multiple of 256 for Q4 KV (FWHT-256 rotated codec)",
                            self.head_dim
                        ),
                    });
                }
            }
            QsaKvFormat::Seal4 | QsaKvFormat::Seal2 => {
                if !self.head_dim.is_multiple_of(SEAL_HALF_DIM) {
                    return Err(QsaError::InvalidConfig {
                        field: "head_dim",
                        message: format!(
                            "{} must be a multiple of {SEAL_HALF_DIM} for {:?} KV cache",
                            self.head_dim, self.kv_format
                        ),
                    });
                }
            }
        }
        match self.position_mode {
            QsaPositionMode::Text => {
                if let Some(sections) = &self.mrope_sections {
                    validate_mrope_sections(self.rope_dim, sections).map_err(|detail| {
                        QsaError::UnsupportedVariant {
                            feature: "mrope_sections",
                            detail,
                        }
                    })?;
                }
            }
            QsaPositionMode::MRope => {
                let sections =
                    self.mrope_sections
                        .as_ref()
                        .ok_or_else(|| QsaError::UnsupportedVariant {
                            feature: "position_mode",
                            detail: "M-RoPE requires mrope_sections".to_string(),
                        })?;
                validate_mrope_sections(self.rope_dim, sections).map_err(|detail| {
                    QsaError::UnsupportedVariant {
                        feature: "mrope_sections",
                        detail,
                    }
                })?;
            }
        }
        if self.compression_ratio != 4 {
            return Err(QsaError::UnsupportedVariant {
                feature: "compression_ratio",
                detail: format!(
                    "compression_ratio={} is not implemented; Qwen4 QSA uses 4-token groups",
                    self.compression_ratio
                ),
            });
        }
        for (field, value) in [
            ("n_heads", self.n_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("rope_dim", self.rope_dim),
            ("indexer_heads", self.indexer_heads),
            ("indexer_dim", self.indexer_dim),
            ("hidden_size", self.hidden_size),
            ("max_context", self.max_context),
        ] {
            if value == 0 {
                return Err(QsaError::InvalidConfig {
                    field,
                    message: "must be positive".to_string(),
                });
            }
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(QsaError::InvalidConfig {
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
            return Err(QsaError::InvalidConfig {
                field: "rope_dim",
                message: format!(
                    "rope_dim {} must be even and no larger than head_dim {} and indexer_dim {}",
                    self.rope_dim, self.head_dim, self.indexer_dim
                ),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(QsaError::InvalidConfig {
                field: "rope_theta",
                message: "must be finite and positive".to_string(),
            });
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(QsaError::InvalidConfig {
                field: "rms_eps",
                message: "must be finite and positive".to_string(),
            });
        }
        if self.indexer_top_k == 0 {
            return Err(QsaError::InvalidConfig {
                field: "indexer_top_k",
                message: "must be positive".to_string(),
            });
        }
        if !self.indexer_top_k.is_multiple_of(self.compression_ratio) {
            return Err(QsaError::UnsupportedVariant {
                feature: "indexer_top_k",
                detail: format!(
                    "indexer_top_k={} is not divisible by compression_ratio={}",
                    self.indexer_top_k, self.compression_ratio
                ),
            });
        }
        Ok(())
    }
}

/// Typed failures of the scalar Qwen4 QSA block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QsaError {
    /// A dimension or scalar parameter is invalid.
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    /// A recognized reference/Qwen4 variant is not implemented by this scalar block.
    UnsupportedVariant {
        feature: &'static str,
        detail: String,
    },
    /// A supplied tensor has the wrong element count.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A dimension arithmetic operation overflowed.
    SizeOverflow { what: &'static str },
    /// The cache was built for a different configuration.
    ConfigMismatch,
    /// Appending this many tokens would exceed the configured context bound.
    ContextLengthExceeded {
        position: usize,
        tokens: usize,
        max_context: usize,
    },
    /// A query position is outside the current cache length.
    PositionOutOfBounds { position: usize, len: usize },
    /// A cached token index is outside the current cache length.
    TokenOutOfBounds { token: usize, len: usize },
    /// A pooled-group index is outside the completed group count.
    GroupOutOfBounds { group: usize, len: usize },
    /// Internal cache invariants are inconsistent.
    InvalidCacheState { message: String },
    /// A floating-point input contains NaN or infinity.
    NonFinite { what: &'static str, index: usize },
    /// A bounded allocation failed.
    AllocationFailed { what: &'static str, elements: usize },
}

impl fmt::Display for QsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, message } => {
                write!(f, "invalid QSA config {field}: {message}")
            }
            Self::UnsupportedVariant { feature, detail } => {
                write!(f, "unsupported QSA variant ({feature}): {detail}")
            }
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(
                f,
                "QSA shape mismatch for {what}: expected {expected}, got {actual}"
            ),
            Self::SizeOverflow { what } => write!(f, "QSA size overflow while computing {what}"),
            Self::ConfigMismatch => {
                write!(f, "QSA cache configuration does not match the attention block")
            }
            Self::ContextLengthExceeded {
                position,
                tokens,
                max_context,
            } => write!(
                f,
                "QSA append at position {position} with {tokens} tokens exceeds max_context {max_context}"
            ),
            Self::PositionOutOfBounds { position, len } => {
                write!(f, "QSA query position {position} is outside cache length {len}")
            }
            Self::TokenOutOfBounds { token, len } => {
                write!(f, "QSA token {token} is outside cache length {len}")
            }
            Self::GroupOutOfBounds { group, len } => {
                write!(f, "QSA group {group} is outside completed pool of {len}")
            }
            Self::InvalidCacheState { message } => write!(f, "invalid QSA cache state: {message}"),
            Self::NonFinite { what, index } => {
                write!(f, "non-finite QSA input in {what}[{index}]")
            }
            Self::AllocationFailed { what, elements } => {
                write!(f, "failed to allocate {elements} f32 elements for QSA {what}")
            }
        }
    }
}

impl std::error::Error for QsaError {}

/// Row-major linear projection weights for a QSA layer.
///
/// Each matrix is `[out_features, hidden_size]`; output row `o` is the dot product of
/// `weight[o]` with one hidden-state row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4QsaProjectionWeights<'a> {
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    pub indexer_qk_proj: &'a [f32],
}

/// Raw norm weights (`gamma = 1 + weight`) for a QSA layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4QsaNormWeights<'a> {
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub indexer_q_norm: &'a [f32],
    pub indexer_k_norm: &'a [f32],
}

/// Complete weight bundle for [`Qwen4Qsa::forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4QsaWeights<'a> {
    pub projections: Qwen4QsaProjectionWeights<'a>,
    pub norms: Qwen4QsaNormWeights<'a>,
}

/// Projection outputs for a contiguous chunk of tokens.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Qwen4QsaProjections {
    pub tokens: usize,
    /// `[tokens, n_heads, 2 * head_dim]`, per head `[query | gate]`.
    pub q: Vec<f32>,
    /// `[tokens, n_kv_heads, head_dim]`.
    pub k: Vec<f32>,
    /// `[tokens, n_kv_heads, head_dim]`.
    pub v: Vec<f32>,
    /// `[tokens, (indexer_heads + 1) * indexer_dim]`, `[queries | raw key]`.
    pub indexer_qk: Vec<f32>,
}

/// Result of causal indexer block selection for one query.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaSelection {
    pub query_position: usize,
    /// Number of complete compressed groups visible to this query.
    pub complete_groups: usize,
    /// Selected complete group ids in ascending order.
    pub selected_groups: Vec<usize>,
    /// First token of the unfinished tail (`complete_groups * compression_ratio`).
    pub tail_start: usize,
    /// Causal end (`query_position + 1`).
    pub tail_end: usize,
    /// Selected token ids in ascending order: complete groups first, then the tail.
    pub selected_tokens: Vec<usize>,
    /// HF reference score (`sum_heads relu(dot(q_h, k_group)) / sqrt(indexer_dim)`)
    /// for every visible complete group before top-k truncation.
    pub group_scores: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct SealBlock {
    bits: u8,
    mean_scale_f16: u16,
    mean_q4: [u8; 64],
    tok_std_f16: [u16; SEAL_BLOCK_TOKS],
    codes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
enum KvStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Int8 {
        k: Vec<i8>,
        v: Vec<i8>,
        k_scale: Vec<u16>,
        v_scale: Vec<u16>,
    },
    Fp8 {
        k: Vec<u8>,
        v: Vec<u8>,
        k_scale: Vec<u16>,
        v_scale: Vec<u16>,
    },
    Q4 {
        k: Vec<u8>,
        v: Vec<u8>,
        k_scale: Vec<u16>,
        v_scale: Vec<u16>,
    },
    Seal {
        sink_k: Vec<u16>,
        sink_v: Vec<u16>,
        ring_k: Vec<u16>,
        ring_v: Vec<u16>,
        blocks_k: Vec<Option<SealBlock>>,
        blocks_v: Vec<Option<SealBlock>>,
        sealed_until: usize,
    },
}

/// Per-layer bounded QSA cache.
///
/// K/V use the configured [`QsaKvFormat`]; raw indexer keys and completed pooled
/// indexer keys are always F32.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaCache {
    config: Qwen4QsaConfig,
    len: usize,
    kv: KvStorage,
    indexer_raw: Vec<f32>,
    indexer_pooled: Vec<f32>,
    pooled_count: usize,
    /// Per-token 3D positions in append order (len == token cache length).
    positions: Vec<Qwen4Position3D>,
}

impl QsaCache {
    /// Allocate a bounded cache for `config`.
    pub fn new(config: &Qwen4QsaConfig) -> Result<Self, QsaError> {
        config.validate()?;
        let kv_width = checked_mul("kv_width", config.n_kv_heads, config.head_dim)?;
        let kv_len = checked_mul("kv_cache", config.max_context, kv_width)?;
        let groups_per_head = config.head_dim / KV_QUANT_GROUP;
        let groups_per_token = checked_mul("kv_groups", config.n_kv_heads, groups_per_head)?;
        let scale_len = checked_mul("kv_scales", config.max_context, groups_per_token)?;
        let kv = match config.kv_format {
            QsaKvFormat::F32 => KvStorage::F32 {
                k: alloc_zeroed_f32("k_cache", kv_len)?,
                v: alloc_zeroed_f32("v_cache", kv_len)?,
            },
            QsaKvFormat::Int8 => KvStorage::Int8 {
                k: alloc_zeroed_i8("k_cache", kv_len)?,
                v: alloc_zeroed_i8("v_cache", kv_len)?,
                k_scale: alloc_zeroed_u16("k_scale_cache", scale_len)?,
                v_scale: alloc_zeroed_u16("v_scale_cache", scale_len)?,
            },
            QsaKvFormat::Fp8 => KvStorage::Fp8 {
                k: alloc_zeroed_u8("k_cache", kv_len)?,
                v: alloc_zeroed_u8("v_cache", kv_len)?,
                k_scale: alloc_zeroed_u16("k_scale_cache", scale_len)?,
                v_scale: alloc_zeroed_u16("v_scale_cache", scale_len)?,
            },
            QsaKvFormat::Q4 => {
                let blocks_per_head = config.head_dim / 32;
                let scales_per_token =
                    checked_mul("kv_q4_scales", config.n_kv_heads, blocks_per_head)?;
                let q4_scale_len =
                    checked_mul("kv_q4_scales", config.max_context, scales_per_token)?;
                let q4_code_len = checked_mul("kv_q4_codes", config.max_context, kv_width / 2)?;
                KvStorage::Q4 {
                    k: alloc_zeroed_u8("k_cache", q4_code_len)?,
                    v: alloc_zeroed_u8("v_cache", q4_code_len)?,
                    k_scale: alloc_zeroed_u16("k_scale_cache", q4_scale_len)?,
                    v_scale: alloc_zeroed_u16("v_scale_cache", q4_scale_len)?,
                }
            }
            QsaKvFormat::Seal4 | QsaKvFormat::Seal2 => {
                let sink_tokens = config.max_context.min(SEAL_SINK_TOKS);
                let ring_tokens = config.max_context.min(SEAL_RING_TOKS);
                let sink_len = checked_mul("seal_sink", sink_tokens, kv_width)?;
                let ring_len = checked_mul("seal_ring", ring_tokens, kv_width)?;
                let halves = config.head_dim / SEAL_HALF_DIM;
                let blocks_count = config.max_context.div_ceil(SEAL_BLOCK_TOKS);
                let blocks_per_plane = checked_mul(
                    "seal_blocks",
                    blocks_count,
                    checked_mul("seal_blocks_heads", config.n_kv_heads, halves)?,
                )?;
                KvStorage::Seal {
                    sink_k: alloc_zeroed_u16("seal_sink_k", sink_len)?,
                    sink_v: alloc_zeroed_u16("seal_sink_v", sink_len)?,
                    ring_k: alloc_zeroed_u16("seal_ring_k", ring_len)?,
                    ring_v: alloc_zeroed_u16("seal_ring_v", ring_len)?,
                    blocks_k: alloc_none_seal_blocks("seal_k_blocks", blocks_per_plane)?,
                    blocks_v: alloc_none_seal_blocks("seal_v_blocks", blocks_per_plane)?,
                    sealed_until: SEAL_SINK_TOKS.min(config.max_context),
                }
            }
        };
        let raw_len = checked_mul("indexer_raw_cache", config.max_context, config.indexer_dim)?;
        let max_groups = config.max_context / config.compression_ratio;
        let pooled_len = checked_mul("indexer_pooled_cache", max_groups, config.indexer_dim)?;
        Ok(Self {
            config: config.clone(),
            len: 0,
            kv,
            indexer_raw: alloc_zeroed_f32("indexer_raw_cache", raw_len)?,
            indexer_pooled: alloc_zeroed_f32("indexer_pooled_cache", pooled_len)?,
            pooled_count: 0,
            positions: Vec::new(),
        })
    }

    pub fn config(&self) -> &Qwen4QsaConfig {
        &self.config
    }

    /// Storage format of this cache's K/V rows.
    pub fn kv_format(&self) -> QsaKvFormat {
        self.config.kv_format
    }

    /// Number of token positions appended to the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn max_context(&self) -> usize {
        self.config.max_context
    }

    /// Number of complete compressed indexer groups currently pooled.
    pub fn pooled_group_count(&self) -> usize {
        self.pooled_count
    }

    /// Clear the logical cache length and completed groups. Storage stays allocated.
    pub fn reset(&mut self) {
        self.len = 0;
        self.pooled_count = 0;
        self.positions.clear();
        if let KvStorage::Seal { sealed_until, .. } = &mut self.kv {
            *sealed_until = SEAL_SINK_TOKS.min(self.config.max_context);
        }
    }

    /// 3D position cached for `token`, if present.
    pub fn position_at(&self, token: usize) -> Option<Qwen4Position3D> {
        self.positions.get(token).copied()
    }

    /// All cached per-token positions (length == [`QsaCache::len`]).
    pub fn positions(&self) -> &[Qwen4Position3D] {
        &self.positions
    }

    /// Cached K row for one token (`[n_kv_heads, head_dim]`), dequantized when the
    /// cache is INT8/FP8/Q4/Seal.
    pub fn key(&self, token: usize) -> Result<Vec<f32>, QsaError> {
        self.read_kv_row(token, false)
    }

    /// Cached V row for one token (`[n_kv_heads, head_dim]`), dequantized when the
    /// cache is INT8/FP8/Q4/Seal.
    pub fn value(&self, token: usize) -> Result<Vec<f32>, QsaError> {
        self.read_kv_row(token, true)
    }

    fn read_kv_row(&self, token: usize, is_value: bool) -> Result<Vec<f32>, QsaError> {
        let len = self.len;
        if token >= len {
            return Err(QsaError::TokenOutOfBounds { token, len });
        }
        let width = checked_mul("kv_width", self.config.n_kv_heads, self.config.head_dim)?;
        let mut row = alloc_zeroed_f32("kv_read", width)?;
        for kv_head in 0..self.config.n_kv_heads {
            let start = kv_head * self.config.head_dim;
            self.read_kv_head(
                token,
                kv_head,
                is_value,
                &mut row[start..start + self.config.head_dim],
            )?;
        }
        if self.config.kv_format == QsaKvFormat::Q4 {
            // The Q4 storage domain is FWHT-256 rotated; expose rows in the model's
            // original K/V domain, matching the round-trip of the reference Q4 attention.
            for chunk in row.as_chunks_mut::<256>().0 {
                fwht256_in_place(chunk)?;
            }
        }
        Ok(row)
    }

    fn read_kv_head(
        &self,
        token: usize,
        kv_head: usize,
        is_value: bool,
        out: &mut [f32],
    ) -> Result<(), QsaError> {
        let len = self.len;
        if token >= len {
            return Err(QsaError::TokenOutOfBounds { token, len });
        }
        if kv_head >= self.config.n_kv_heads {
            return Err(QsaError::InvalidCacheState {
                message: format!(
                    "kv_head {kv_head} outside n_kv_heads {}",
                    self.config.n_kv_heads
                ),
            });
        }
        let head_dim = self.config.head_dim;
        if out.len() != head_dim {
            return Err(QsaError::ShapeMismatch {
                what: "kv_head_output",
                expected: head_dim,
                actual: out.len(),
            });
        }
        let width = checked_mul("kv_width", self.config.n_kv_heads, head_dim)?;
        let head_start = checked_mul("kv_head_offset", kv_head, head_dim)?;
        let token_head_start = checked_mul("kv_token_head", token, width)?
            .checked_add(head_start)
            .ok_or(QsaError::SizeOverflow {
                what: "kv_token_head",
            })?;
        match &self.kv {
            KvStorage::F32 { k, v } => {
                let source = if is_value { v } else { k };
                out.copy_from_slice(&source[token_head_start..token_head_start + head_dim]);
            }
            KvStorage::Int8 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                let codes = if is_value { v } else { k };
                let scales = if is_value { v_scale } else { k_scale };
                let groups_per_head = head_dim / KV_QUANT_GROUP;
                let groups_per_token =
                    checked_mul("kv_groups", self.config.n_kv_heads, groups_per_head)?;
                let scale_base = checked_mul("kv_scale_offset", token, groups_per_token)?
                    .checked_add(kv_head * groups_per_head)
                    .ok_or(QsaError::SizeOverflow {
                        what: "kv_scale_offset",
                    })?;
                for group in 0..groups_per_head {
                    let scale = f16_to_f32(scales[scale_base + group]);
                    let code_base = token_head_start + group * KV_QUANT_GROUP;
                    let out_base = group * KV_QUANT_GROUP;
                    for offset in 0..KV_QUANT_GROUP {
                        let value = f32::from(codes[code_base + offset]) * scale;
                        out[out_base + offset] = f16_to_f32(f32_to_f16_bits(value));
                    }
                }
            }
            KvStorage::Fp8 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                let codes = if is_value { v } else { k };
                let scales = if is_value { v_scale } else { k_scale };
                let groups_per_head = head_dim / KV_QUANT_GROUP;
                let groups_per_token =
                    checked_mul("kv_groups", self.config.n_kv_heads, groups_per_head)?;
                let scale_base = checked_mul("kv_scale_offset", token, groups_per_token)?
                    .checked_add(kv_head * groups_per_head)
                    .ok_or(QsaError::SizeOverflow {
                        what: "kv_scale_offset",
                    })?;
                for group in 0..groups_per_head {
                    let scale = f16_to_f32(scales[scale_base + group]);
                    let code_base = token_head_start + group * KV_QUANT_GROUP;
                    let out_base = group * KV_QUANT_GROUP;
                    for offset in 0..KV_QUANT_GROUP {
                        let value = fp8_e4m3_to_f32(codes[code_base + offset]) * scale;
                        out[out_base + offset] = f16_to_f32(f32_to_f16_bits(value));
                    }
                }
            }
            KvStorage::Q4 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                let codes = if is_value { v } else { k };
                let scales = if is_value { v_scale } else { k_scale };
                let blocks_per_head = head_dim / 32;
                let scales_per_token =
                    checked_mul("kv_q4_scales", self.config.n_kv_heads, blocks_per_head)?;
                let code_width = width / 2;
                let code_base = checked_mul("kv_q4_token_codes", token, code_width)?
                    .checked_add(kv_head * (head_dim / 2))
                    .ok_or(QsaError::SizeOverflow {
                        what: "kv_q4_token_codes",
                    })?;
                let scale_base = checked_mul("kv_q4_scale_offset", token, scales_per_token)?
                    .checked_add(kv_head * blocks_per_head)
                    .ok_or(QsaError::SizeOverflow {
                        what: "kv_q4_scale_offset",
                    })?;
                for block in 0..blocks_per_head {
                    let scale = f16_to_f32(scales[scale_base + block]);
                    let block_codes = &codes[code_base + block * 16..code_base + block * 16 + 16];
                    let out_base = block * 32;
                    for byte_index in 0..16 {
                        let low = (block_codes[byte_index] & 0x0f) as i32 - 8;
                        let high = (block_codes[byte_index] >> 4) as i32 - 8;
                        let low_value = low as f32 * scale;
                        let high_value = high as f32 * scale;
                        out[out_base + byte_index] = f16_to_f32(f32_to_f16_bits(low_value));
                        out[out_base + byte_index + 16] = f16_to_f32(f32_to_f16_bits(high_value));
                    }
                }
            }
            KvStorage::Seal {
                sink_k,
                sink_v,
                ring_k,
                ring_v,
                blocks_k,
                blocks_v,
                sealed_until,
            } => {
                if token < SEAL_SINK_TOKS {
                    let source = if is_value { sink_v } else { sink_k };
                    let start = checked_mul("seal_sink_offset", token, width)?
                        .checked_add(kv_head * head_dim)
                        .ok_or(QsaError::SizeOverflow {
                            what: "seal_sink_offset",
                        })?;
                    for (offset, value) in out.iter_mut().enumerate() {
                        *value = f16_to_f32(source[start + offset]);
                    }
                } else if token < *sealed_until {
                    let blocks = if is_value { blocks_v } else { blocks_k };
                    let halves = head_dim / SEAL_HALF_DIM;
                    let block_index = token / SEAL_BLOCK_TOKS;
                    let sub = token % SEAL_BLOCK_TOKS;
                    for half in 0..halves {
                        let index =
                            (block_index * self.config.n_kv_heads + kv_head) * halves + half;
                        let block = blocks
                            .get(index)
                            .and_then(|value| value.as_ref())
                            .ok_or_else(|| QsaError::InvalidCacheState {
                                message: format!(
                                    "sealed token {token} block {block_index} half {half} is missing"
                                ),
                            })?;
                        let decoded = decode_seal_block(block, sub)?;
                        out[half * SEAL_HALF_DIM..(half + 1) * SEAL_HALF_DIM]
                            .copy_from_slice(&decoded);
                    }
                } else {
                    let source = if is_value { ring_v } else { ring_k };
                    let ring_index = token & (SEAL_RING_TOKS - 1);
                    let start = checked_mul("seal_ring_offset", ring_index, width)?
                        .checked_add(kv_head * head_dim)
                        .ok_or(QsaError::SizeOverflow {
                            what: "seal_ring_offset",
                        })?;
                    if start + head_dim > source.len() {
                        return Err(QsaError::InvalidCacheState {
                            message: format!(
                                "sealed ring token {token} (slot {ring_index}) is outside ring storage"
                            ),
                        });
                    }
                    for (offset, value) in out.iter_mut().enumerate() {
                        *value = f16_to_f32(source[start + offset]);
                    }
                }
            }
        }
        Ok(())
    }

    fn write_kv_rows(
        &mut self,
        start: usize,
        tokens: usize,
        k_values: &[f32],
        v_values: &[f32],
    ) -> Result<(), QsaError> {
        let width = checked_mul("kv_width", self.config.n_kv_heads, self.config.head_dim)?;
        let expected = checked_mul("kv_values", tokens, width)?;
        check_len("k_values", k_values.len(), expected)?;
        check_len("v_values", v_values.len(), expected)?;
        let end = start
            .checked_add(tokens)
            .ok_or(QsaError::SizeOverflow { what: "kv_append" })?;
        if end > self.config.max_context {
            return Err(QsaError::ContextLengthExceeded {
                position: start,
                tokens,
                max_context: self.config.max_context,
            });
        }
        if tokens == 0 {
            return Ok(());
        }
        let head_dim = self.config.head_dim;
        let n_kv_heads = self.config.n_kv_heads;
        let groups_per_head = head_dim / KV_QUANT_GROUP;
        let groups_per_token = checked_mul("kv_groups", n_kv_heads, groups_per_head)?;
        match &mut self.kv {
            KvStorage::F32 { k, v } => {
                let begin = checked_mul("kv_start", start, width)?;
                let finish = checked_mul("kv_end", end, width)?;
                k[begin..finish].copy_from_slice(k_values);
                v[begin..finish].copy_from_slice(v_values);
            }
            KvStorage::Int8 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                for token in 0..tokens {
                    let token_index = start + token;
                    let destination_code_base = checked_mul("kv_code_offset", token_index, width)?;
                    let destination_scale_base =
                        checked_mul("kv_scale_offset", token_index, groups_per_token)?;
                    for kv_head in 0..n_kv_heads {
                        let source_head = token * width + kv_head * head_dim;
                        let destination_head = destination_code_base + kv_head * head_dim;
                        let scale_head = destination_scale_base + kv_head * groups_per_head;
                        for group in 0..groups_per_head {
                            let source = source_head + group * KV_QUANT_GROUP;
                            let destination = destination_head + group * KV_QUANT_GROUP;
                            quantize_int8_group(
                                &k_values[source..source + KV_QUANT_GROUP],
                                &mut k[destination..destination + KV_QUANT_GROUP],
                                &mut k_scale[scale_head + group],
                            );
                            quantize_int8_group(
                                &v_values[source..source + KV_QUANT_GROUP],
                                &mut v[destination..destination + KV_QUANT_GROUP],
                                &mut v_scale[scale_head + group],
                            );
                        }
                    }
                }
            }
            KvStorage::Fp8 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                for token in 0..tokens {
                    let token_index = start + token;
                    let destination_code_base = checked_mul("kv_code_offset", token_index, width)?;
                    let destination_scale_base =
                        checked_mul("kv_scale_offset", token_index, groups_per_token)?;
                    for kv_head in 0..n_kv_heads {
                        let source_head = token * width + kv_head * head_dim;
                        let destination_head = destination_code_base + kv_head * head_dim;
                        let scale_head = destination_scale_base + kv_head * groups_per_head;
                        for group in 0..groups_per_head {
                            let source = source_head + group * KV_QUANT_GROUP;
                            let destination = destination_head + group * KV_QUANT_GROUP;
                            quantize_fp8_group(
                                &k_values[source..source + KV_QUANT_GROUP],
                                &mut k[destination..destination + KV_QUANT_GROUP],
                                &mut k_scale[scale_head + group],
                            );
                            quantize_fp8_group(
                                &v_values[source..source + KV_QUANT_GROUP],
                                &mut v[destination..destination + KV_QUANT_GROUP],
                                &mut v_scale[scale_head + group],
                            );
                        }
                    }
                }
            }
            KvStorage::Q4 {
                k,
                v,
                k_scale,
                v_scale,
            } => {
                let mut rotated = alloc_zeroed_f32("q4_rotation", head_dim)?;
                write_q4_plane(
                    start,
                    tokens,
                    n_kv_heads,
                    head_dim,
                    k_values,
                    k,
                    k_scale,
                    &mut rotated,
                )?;
                write_q4_plane(
                    start,
                    tokens,
                    n_kv_heads,
                    head_dim,
                    v_values,
                    v,
                    v_scale,
                    &mut rotated,
                )?;
            }
            KvStorage::Seal {
                sink_k,
                sink_v,
                ring_k,
                ring_v,
                blocks_k,
                blocks_v,
                sealed_until,
            } => {
                let bits = if self.config.kv_format == QsaKvFormat::Seal4 {
                    4
                } else {
                    2
                };
                let max_context = self.config.max_context;
                let sink_limit = SEAL_SINK_TOKS.min(max_context);
                for token in 0..tokens {
                    let position = start + token;
                    if position < sink_limit {
                        let source = token * width;
                        let destination = checked_mul("seal_sink_offset", position, width)?;
                        for offset in 0..width {
                            sink_k[destination + offset] =
                                f32_to_f16_bits(k_values[source + offset]);
                            sink_v[destination + offset] =
                                f32_to_f16_bits(v_values[source + offset]);
                        }
                    }
                }
                let end = start + tokens;
                let target = if max_context <= SEAL_SINK_TOKS {
                    max_context
                } else {
                    (end.saturating_sub(SEAL_LAG_TOKS) & !(SEAL_BLOCK_TOKS - 1))
                        .max(SEAL_SINK_TOKS)
                        .min(max_context)
                };
                let block_begin = *sealed_until / SEAL_BLOCK_TOKS;
                let block_end = target / SEAL_BLOCK_TOKS;
                if block_end > block_begin {
                    encode_seal_plane(
                        block_begin,
                        block_end,
                        start,
                        end,
                        n_kv_heads,
                        head_dim,
                        bits,
                        k_values,
                        ring_k,
                        blocks_k,
                    )?;
                    encode_seal_plane(
                        block_begin,
                        block_end,
                        start,
                        end,
                        n_kv_heads,
                        head_dim,
                        bits,
                        v_values,
                        ring_v,
                        blocks_v,
                    )?;
                    *sealed_until = target;
                }

                let ring_tokens = ring_k.len() / width;
                for token in 0..tokens {
                    let position = start + token;
                    let ring_index = position & (SEAL_RING_TOKS - 1);
                    if ring_index >= ring_tokens {
                        return Err(QsaError::InvalidCacheState {
                            message: format!(
                                "sealed ring slot {ring_index} outside ring of {ring_tokens} tokens"
                            ),
                        });
                    }
                    let source = token * width;
                    let destination = ring_index * width;
                    for offset in 0..width {
                        ring_k[destination + offset] = f32_to_f16_bits(k_values[source + offset]);
                        ring_v[destination + offset] = f32_to_f16_bits(v_values[source + offset]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Raw indexer key for one token (`[indexer_dim]`), before pooling/normalization/RoPE.
    pub fn raw_indexer_key(&self, token: usize) -> Result<&[f32], QsaError> {
        let len = self.len;
        if token >= len {
            return Err(QsaError::TokenOutOfBounds { token, len });
        }
        let dim = self.config.indexer_dim;
        let start = checked_mul("raw_indexer_offset", token, dim)?;
        Ok(&self.indexer_raw[start..start + dim])
    }

    /// Normalized and RoPE-rotated pooled key for a completed compressed group.
    pub fn pooled_key(&self, group: usize) -> Result<&[f32], QsaError> {
        let len = self.pooled_count;
        if group >= len {
            return Err(QsaError::GroupOutOfBounds { group, len });
        }
        let dim = self.config.indexer_dim;
        let start = checked_mul("pooled_group_offset", group, dim)?;
        Ok(&self.indexer_pooled[start..start + dim])
    }

    /// Select complete groups and unfinished-tail tokens for a query position.
    ///
    /// `query_indexer_q` is the already RMSNormed and RoPE-rotated indexer query
    /// `[indexer_heads, indexer_dim]`. Selection follows the HF reference: score every
    /// complete block with `sum_heads relu(dot) / sqrt(indexer_dim)`, choose the highest
    /// `indexer_top_k / compression_ratio` groups with ties to the lowest group id, then
    /// append the unfinished group's tokens up to the causal position.
    pub fn select_tokens(
        &self,
        query_indexer_q: &[f32],
        query_position: usize,
    ) -> Result<QsaSelection, QsaError> {
        if query_position >= self.len {
            return Err(QsaError::PositionOutOfBounds {
                position: query_position,
                len: self.len,
            });
        }
        let config = &self.config;
        let expected = checked_mul("indexer_query", config.indexer_heads, config.indexer_dim)?;
        check_len("query_indexer_q", query_indexer_q.len(), expected)?;
        ensure_finite("query_indexer_q", query_indexer_q)?;

        let n_kv = query_position + 1;
        let complete_groups = n_kv / config.compression_ratio;
        if complete_groups > self.pooled_count {
            return Err(QsaError::InvalidCacheState {
                message: format!(
                    "query needs {complete_groups} complete groups but cache has {}",
                    self.pooled_count
                ),
            });
        }
        let dim = config.indexer_dim;
        let score_scale = (dim as f32).sqrt();
        let mut group_scores = Vec::with_capacity(complete_groups);
        for group in 0..complete_groups {
            let key_start = checked_mul("pooled_group_offset", group, dim)?;
            let key = &self.indexer_pooled[key_start..key_start + dim];
            let mut sum = 0.0f32;
            for head in 0..config.indexer_heads {
                let q_start = checked_mul("indexer_head_offset", head, dim)?;
                let query = &query_indexer_q[q_start..q_start + dim];
                let mut dot = 0.0f32;
                for (&q, &k) in query.iter().zip(key) {
                    dot += q * k;
                }
                if dot > 0.0 {
                    sum += dot;
                }
            }
            group_scores.push(sum / score_scale);
        }

        let top_groups = config.indexer_top_k / config.compression_ratio;
        let keep = top_groups.min(complete_groups);
        let mut selected_groups: Vec<usize> = (0..complete_groups).collect();
        if keep < complete_groups {
            selected_groups.sort_by(|&a, &b| {
                group_scores[b]
                    .total_cmp(&group_scores[a])
                    .then_with(|| a.cmp(&b))
            });
            selected_groups.truncate(keep);
            selected_groups.sort_unstable();
        }
        let tail_start = complete_groups * config.compression_ratio;
        let tail_end = n_kv;
        let selected_capacity = selected_groups
            .len()
            .checked_mul(config.compression_ratio)
            .and_then(|count| count.checked_add(tail_end - tail_start))
            .ok_or(QsaError::SizeOverflow {
                what: "selected_tokens",
            })?;
        let mut selected_tokens = Vec::new();
        selected_tokens
            .try_reserve_exact(selected_capacity)
            .map_err(|_| QsaError::AllocationFailed {
                what: "selected_tokens",
                elements: selected_capacity,
            })?;
        for &group in &selected_groups {
            let start = group * config.compression_ratio;
            for offset in 0..config.compression_ratio {
                selected_tokens.push(start + offset);
            }
        }
        for token in tail_start..tail_end {
            selected_tokens.push(token);
        }
        Ok(QsaSelection {
            query_position,
            complete_groups,
            selected_groups,
            tail_start,
            tail_end,
            selected_tokens,
            group_scores,
        })
    }
}

/// Scalar Qwen4 QSA block.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Qsa {
    config: Qwen4QsaConfig,
}

impl Qwen4Qsa {
    /// Validate `config` and construct the block.
    pub fn new(config: Qwen4QsaConfig) -> Result<Self, QsaError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Construct the reference Qwen4-35B-A3B geometry with a 32K default bound.
    pub fn qwen4_default() -> Result<Self, QsaError> {
        Self::new(Qwen4QsaConfig::default())
    }

    pub fn config(&self) -> &Qwen4QsaConfig {
        &self.config
    }

    pub fn new_cache(&self) -> Result<QsaCache, QsaError> {
        QsaCache::new(&self.config)
    }

    /// Project `tokens` hidden-state rows through q/k/v and `indexer_qk_proj`.
    pub fn project_tokens(
        &self,
        weights: &Qwen4QsaProjectionWeights<'_>,
        hidden_states: &[f32],
        tokens: usize,
    ) -> Result<Qwen4QsaProjections, QsaError> {
        let config = &self.config;
        let q_out = checked_mul(
            "q_projection",
            checked_mul("q_projection_heads", config.n_heads, 2)?,
            config.head_dim,
        )?;
        let kv_out = checked_mul("kv_projection", config.n_kv_heads, config.head_dim)?;
        let indexer_out = checked_mul(
            "indexer_projection",
            config.indexer_heads + 1,
            config.indexer_dim,
        )?;
        let q_weight_len = checked_mul("q_proj_weight", q_out, config.hidden_size)?;
        let k_weight_len = checked_mul("k_proj_weight", kv_out, config.hidden_size)?;
        let v_weight_len = checked_mul("v_proj_weight", kv_out, config.hidden_size)?;
        let indexer_weight_len =
            checked_mul("indexer_qk_proj_weight", indexer_out, config.hidden_size)?;
        check_len("q_proj_weight", weights.q_proj.len(), q_weight_len)?;
        check_len("k_proj_weight", weights.k_proj.len(), k_weight_len)?;
        check_len("v_proj_weight", weights.v_proj.len(), v_weight_len)?;
        check_len(
            "indexer_qk_proj_weight",
            weights.indexer_qk_proj.len(),
            indexer_weight_len,
        )?;
        let hidden_len = checked_mul("hidden_states", tokens, config.hidden_size)?;
        check_len("hidden_states", hidden_states.len(), hidden_len)?;
        ensure_finite("hidden_states", hidden_states)?;

        let q_len = checked_mul("q_projection", tokens, q_out)?;
        let kv_len = checked_mul("kv_projection", tokens, kv_out)?;
        let indexer_len = checked_mul("indexer_projection", tokens, indexer_out)?;
        let mut q = alloc_zeroed_f32("q_projection", q_len)?;
        let mut k = alloc_zeroed_f32("k_projection", kv_len)?;
        let mut v = alloc_zeroed_f32("v_projection", kv_len)?;
        let mut indexer_qk = alloc_zeroed_f32("indexer_projection", indexer_len)?;
        linear_rows(
            hidden_states,
            tokens,
            config.hidden_size,
            weights.q_proj,
            q_out,
            &mut q,
        );
        linear_rows(
            hidden_states,
            tokens,
            config.hidden_size,
            weights.k_proj,
            kv_out,
            &mut k,
        );
        linear_rows(
            hidden_states,
            tokens,
            config.hidden_size,
            weights.v_proj,
            kv_out,
            &mut v,
        );
        linear_rows(
            hidden_states,
            tokens,
            config.hidden_size,
            weights.indexer_qk_proj,
            indexer_out,
            &mut indexer_qk,
        );
        ensure_finite("q_projection", &q)?;
        ensure_finite("k_projection", &k)?;
        ensure_finite("v_projection", &v)?;
        ensure_finite("indexer_projection", &indexer_qk)?;
        Ok(Qwen4QsaProjections {
            tokens,
            q,
            k,
            v,
            indexer_qk,
        })
    }

    /// Run QSA attention over already-computed projections at the next contiguous
    /// text positions (`Qwen4Position3D::text(cache.len + token)`).
    pub fn forward_projected(
        &self,
        norms: &Qwen4QsaNormWeights<'_>,
        projections: &Qwen4QsaProjections,
        cache: &mut QsaCache,
    ) -> Result<Vec<f32>, QsaError> {
        let start = cache.len;
        let positions: Vec<Qwen4Position3D> = (start..start + projections.tokens)
            .map(Qwen4Position3D::text)
            .collect();
        self.forward_projected_at(norms, projections, &positions, cache)
    }

    /// Run QSA attention over already-computed projections with explicit per-token
    /// 3D M-RoPE positions (`positions.len() == projections.tokens`).
    ///
    /// On success the cache advances by `projections.tokens`, stores the positions,
    /// and returns `[tokens, n_heads * head_dim]` with the per-head sigmoid gate.
    pub fn forward_projected_at(
        &self,
        norms: &Qwen4QsaNormWeights<'_>,
        projections: &Qwen4QsaProjections,
        positions: &[Qwen4Position3D],
        cache: &mut QsaCache,
    ) -> Result<Vec<f32>, QsaError> {
        if cache.config != self.config {
            return Err(QsaError::ConfigMismatch);
        }
        let config = &self.config;
        let token_count = projections.tokens;
        check_len("positions", positions.len(), token_count)?;
        if config.position_mode == QsaPositionMode::Text
            && positions.iter().any(|position| !position.is_text())
        {
            return Err(QsaError::UnsupportedVariant {
                feature: "position_mode",
                detail: "non-text 3D positions require QsaPositionMode::MRope and mrope_sections"
                    .to_string(),
            });
        }
        if config.position_mode == QsaPositionMode::MRope && config.mrope_sections.is_none() {
            return Err(QsaError::UnsupportedVariant {
                feature: "position_mode",
                detail: "M-RoPE requires mrope_sections".to_string(),
            });
        }
        let q_out = checked_mul(
            "q_projection",
            checked_mul("q_projection_heads", config.n_heads, 2)?,
            config.head_dim,
        )?;
        let kv_width = checked_mul("kv_width", config.n_kv_heads, config.head_dim)?;
        let indexer_q_width =
            checked_mul("indexer_query", config.indexer_heads, config.indexer_dim)?;
        let indexer_out = checked_mul(
            "indexer_projection",
            config.indexer_heads + 1,
            config.indexer_dim,
        )?;
        check_len("q_norm", norms.q_norm.len(), config.head_dim)?;
        check_len("k_norm", norms.k_norm.len(), config.head_dim)?;
        check_len(
            "indexer_q_norm",
            norms.indexer_q_norm.len(),
            config.indexer_dim,
        )?;
        check_len(
            "indexer_k_norm",
            norms.indexer_k_norm.len(),
            config.indexer_dim,
        )?;
        check_len(
            "q_projection",
            projections.q.len(),
            checked_mul("q_projection", token_count, q_out)?,
        )?;
        check_len(
            "k_projection",
            projections.k.len(),
            checked_mul("kv_projection", token_count, kv_width)?,
        )?;
        check_len(
            "v_projection",
            projections.v.len(),
            checked_mul("kv_projection", token_count, kv_width)?,
        )?;
        check_len(
            "indexer_projection",
            projections.indexer_qk.len(),
            checked_mul("indexer_projection", token_count, indexer_out)?,
        )?;
        ensure_finite("q_norm", norms.q_norm)?;
        ensure_finite("k_norm", norms.k_norm)?;
        ensure_finite("indexer_q_norm", norms.indexer_q_norm)?;
        ensure_finite("indexer_k_norm", norms.indexer_k_norm)?;
        ensure_finite("q_projection", &projections.q)?;
        ensure_finite("k_projection", &projections.k)?;
        ensure_finite("v_projection", &projections.v)?;
        ensure_finite("indexer_projection", &projections.indexer_qk)?;

        let start = cache.len;
        let new_len = start
            .checked_add(token_count)
            .ok_or(QsaError::SizeOverflow {
                what: "cache_length",
            })?;
        if new_len > config.max_context {
            return Err(QsaError::ContextLengthExceeded {
                position: start,
                tokens: token_count,
                max_context: config.max_context,
            });
        }
        if token_count == 0 {
            return Ok(Vec::new());
        }
        let old_len = start;
        let old_pooled = cache.pooled_count;
        let result = self.forward_projected_inner(
            norms,
            projections,
            positions,
            cache,
            old_len,
            new_len,
            q_out,
            kv_width,
            indexer_q_width,
            indexer_out,
            old_pooled,
        );
        match result {
            Ok(output) => {
                cache.positions.extend_from_slice(positions);
                Ok(output)
            }
            Err(error) => {
                cache.len = old_len;
                cache.pooled_count = old_pooled;
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_projected_inner(
        &self,
        norms: &Qwen4QsaNormWeights<'_>,
        projections: &Qwen4QsaProjections,
        positions: &[Qwen4Position3D],
        cache: &mut QsaCache,
        old_len: usize,
        new_len: usize,
        q_out: usize,
        kv_width: usize,
        indexer_q_width: usize,
        indexer_out: usize,
        old_pooled: usize,
    ) -> Result<Vec<f32>, QsaError> {
        let config = &self.config;
        let tokens = projections.tokens;
        let head_dim = config.head_dim;
        let indexer_dim = config.indexer_dim;
        let q_normed_len = checked_mul("q_normed", tokens, config.n_heads * head_dim)?;
        let k_normed_len = checked_mul("k_normed", tokens, kv_width)?;
        let indexer_q_len = checked_mul("indexer_q_normed", tokens, indexer_q_width)?;
        let raw_key_len = checked_mul("indexer_raw", tokens, indexer_dim)?;
        let output_len = checked_mul("qsa_output", tokens, config.n_heads * head_dim)?;
        let mut q_normed = alloc_zeroed_f32("q_normed", q_normed_len)?;
        let mut k_normed = alloc_zeroed_f32("k_normed", k_normed_len)?;
        let mut indexer_q = alloc_zeroed_f32("indexer_q_normed", indexer_q_len)?;
        let mut raw_keys = alloc_zeroed_f32("indexer_raw", raw_key_len)?;
        let mut output = alloc_zeroed_f32("qsa_output", output_len)?;

        for (token, &token_position) in positions.iter().enumerate() {
            for head in 0..config.n_heads {
                let raw_start = token * q_out + head * 2 * head_dim;
                let dst_start = (token * config.n_heads + head) * head_dim;
                q_normed[dst_start..dst_start + head_dim]
                    .copy_from_slice(&projections.q[raw_start..raw_start + head_dim]);
                normalize_rope_in_place(
                    &mut q_normed[dst_start..dst_start + head_dim],
                    norms.q_norm,
                    token_position,
                    config,
                );
            }
            for kv_head in 0..config.n_kv_heads {
                let raw_start = token * kv_width + kv_head * head_dim;
                let dst_start = raw_start;
                k_normed[dst_start..dst_start + head_dim]
                    .copy_from_slice(&projections.k[raw_start..raw_start + head_dim]);
                normalize_rope_in_place(
                    &mut k_normed[dst_start..dst_start + head_dim],
                    norms.k_norm,
                    token_position,
                    config,
                );
            }
            let indexer_base = token * indexer_out;
            for head in 0..config.indexer_heads {
                let raw_start = indexer_base + head * indexer_dim;
                let dst_start = token * indexer_q_width + head * indexer_dim;
                indexer_q[dst_start..dst_start + indexer_dim]
                    .copy_from_slice(&projections.indexer_qk[raw_start..raw_start + indexer_dim]);
                normalize_rope_in_place(
                    &mut indexer_q[dst_start..dst_start + indexer_dim],
                    norms.indexer_q_norm,
                    token_position,
                    config,
                );
            }
            let raw_key_start = indexer_base + config.indexer_heads * indexer_dim;
            let dst_raw_start = token * indexer_dim;
            raw_keys[dst_raw_start..dst_raw_start + indexer_dim].copy_from_slice(
                &projections.indexer_qk[raw_key_start..raw_key_start + indexer_dim],
            );
        }

        cache.write_kv_rows(old_len, tokens, &k_normed, &projections.v)?;
        let raw_start = checked_mul("raw_cache_start", old_len, indexer_dim)?;
        let raw_end = checked_mul("raw_cache_end", new_len, indexer_dim)?;
        cache.indexer_raw[raw_start..raw_end].copy_from_slice(&raw_keys);
        cache.len = new_len;

        let new_pooled = new_len / config.compression_ratio;
        for group in old_pooled..new_pooled {
            let group_raw_start = group * config.compression_ratio * indexer_dim;
            let dst_start = group * indexer_dim;
            let dst = &mut cache.indexer_pooled[dst_start..dst_start + indexer_dim];
            dst.fill(0.0);
            for token in 0..config.compression_ratio {
                let token_start = group_raw_start + token * indexer_dim;
                let raw = &cache.indexer_raw[token_start..token_start + indexer_dim];
                for (sum, &value) in dst.iter_mut().zip(raw) {
                    *sum += value;
                }
            }
            let inv_count = 1.0f32 / config.compression_ratio as f32;
            for value in dst.iter_mut() {
                *value *= inv_count;
            }
            let group_start = group * config.compression_ratio;
            let group_position = if group_start < old_len {
                cache.positions[group_start]
            } else {
                positions[group_start - old_len]
            };
            normalize_rope_in_place(dst, norms.indexer_k_norm, group_position, config);
        }
        cache.pooled_count = new_pooled;

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let kv_head_ratio = config.n_heads / config.n_kv_heads;
        let mut attention = vec![0.0f32; config.n_heads * head_dim];
        let mut logits = Vec::new();
        let mut key_buf = alloc_zeroed_f32("attention_key", head_dim)?;
        let mut value_buf = alloc_zeroed_f32("attention_value", head_dim)?;
        let is_q4 = config.kv_format == QsaKvFormat::Q4;
        for token in 0..tokens {
            let position = old_len + token;
            let query_qi_start = token * indexer_q_width;
            let selection = cache.select_tokens(
                &indexer_q[query_qi_start..query_qi_start + indexer_q_width],
                position,
            )?;
            let query_base = token * config.n_heads * head_dim;
            let head_width = config.n_heads * head_dim;
            let metal_output = if !selection.selected_tokens.is_empty()
                && crate::metal_qwen::attention_gqa_eligible(
                    selection.selected_tokens.len(),
                    config.n_heads,
                    config.n_kv_heads,
                    head_dim,
                ) {
                let kv_row_width = config.n_kv_heads * head_dim;
                let mut selected_keys =
                    Vec::with_capacity(selection.selected_tokens.len() * kv_row_width);
                let mut selected_values =
                    Vec::with_capacity(selection.selected_tokens.len() * kv_row_width);
                for &selected in &selection.selected_tokens {
                    for kv_head in 0..config.n_kv_heads {
                        cache.read_kv_head(selected, kv_head, false, &mut key_buf)?;
                        selected_keys.extend_from_slice(&key_buf);
                    }
                    for kv_head in 0..config.n_kv_heads {
                        cache.read_kv_head(selected, kv_head, true, &mut value_buf)?;
                        selected_values.extend_from_slice(&value_buf);
                    }
                }
                let mut rotated_queries = Vec::new();
                let query_slice: &[f32] = if is_q4 {
                    rotated_queries
                        .extend_from_slice(&q_normed[query_base..query_base + head_width]);
                    for head in 0..config.n_heads {
                        fwht256_in_place(
                            &mut rotated_queries[head * head_dim..(head + 1) * head_dim],
                        )?;
                    }
                    &rotated_queries
                } else {
                    &q_normed[query_base..query_base + head_width]
                };
                match crate::metal_qwen::attention_gqa(
                    query_slice,
                    &selected_keys,
                    &selected_values,
                    config.n_heads,
                    config.n_kv_heads,
                    head_dim,
                    scale,
                ) {
                    Some(mut values) => {
                        if is_q4 {
                            for head in 0..config.n_heads {
                                fwht256_in_place(
                                    &mut values[head * head_dim..(head + 1) * head_dim],
                                )?;
                            }
                        }
                        Some(values)
                    }
                    None => None,
                }
            } else {
                None
            };
            if let Some(values) = metal_output {
                output[query_base..query_base + head_width].copy_from_slice(&values);
            } else {
                attention.fill(0.0);
                logits.resize(selection.selected_tokens.len(), 0.0);
                for head in 0..config.n_heads {
                    let query_original =
                        &q_normed[query_base + head * head_dim..query_base + (head + 1) * head_dim];
                    let mut rotated_query = Vec::new();
                    let query: &[f32] = if is_q4 {
                        rotated_query.extend_from_slice(query_original);
                        fwht256_in_place(&mut rotated_query)?;
                        &rotated_query
                    } else {
                        query_original
                    };
                    let kv_head = head / kv_head_ratio;
                    let mut max_logit = f32::NEG_INFINITY;
                    for (index, &selected) in selection.selected_tokens.iter().enumerate() {
                        cache.read_kv_head(selected, kv_head, false, &mut key_buf)?;
                        let mut dot = 0.0f32;
                        for (&q, &k) in query.iter().zip(&key_buf) {
                            dot += q * k;
                        }
                        let logit = dot * scale;
                        logits[index] = logit;
                        if logit > max_logit {
                            max_logit = logit;
                        }
                    }
                    if selection.selected_tokens.is_empty() {
                        continue;
                    }
                    let mut sum_exp = 0.0f32;
                    for logit in &mut logits {
                        *logit = (*logit - max_logit).exp();
                        sum_exp += *logit;
                    }
                    let out_start = query_base + head * head_dim;
                    let out_head = &mut output[out_start..out_start + head_dim];
                    if sum_exp > 0.0 {
                        for (index, &selected) in selection.selected_tokens.iter().enumerate() {
                            let weight = logits[index] / sum_exp;
                            cache.read_kv_head(selected, kv_head, true, &mut value_buf)?;
                            for (slot, &v) in out_head.iter_mut().zip(&value_buf) {
                                *slot += weight * v;
                            }
                        }
                    }
                    if is_q4 {
                        // Value mixing happened in the FWHT-256 rotated domain; undo the
                        // orthonormal rotation before applying the output gate.
                        fwht256_in_place(out_head)?;
                    }
                }
            }
            for head in 0..config.n_heads {
                let gate_start = token * q_out + head * 2 * head_dim + head_dim;
                let gate = &projections.q[gate_start..gate_start + head_dim];
                let out_start = query_base + head * head_dim;
                for (out, &raw_gate) in output[out_start..out_start + head_dim].iter_mut().zip(gate)
                {
                    *out *= sigmoid(raw_gate);
                }
            }
        }
        Ok(output)
    }

    /// Project hidden states and run QSA attention in one call at text positions.
    pub fn forward(
        &self,
        weights: &Qwen4QsaWeights<'_>,
        hidden_states: &[f32],
        tokens: usize,
        cache: &mut QsaCache,
    ) -> Result<Vec<f32>, QsaError> {
        let projections = self.project_tokens(&weights.projections, hidden_states, tokens)?;
        self.forward_projected(&weights.norms, &projections, cache)
    }

    /// Project hidden states and run QSA attention with explicit per-token 3D
    /// M-RoPE positions (`positions.len() == tokens`).
    pub fn forward_at(
        &self,
        weights: &Qwen4QsaWeights<'_>,
        hidden_states: &[f32],
        positions: &[Qwen4Position3D],
        cache: &mut QsaCache,
    ) -> Result<Vec<f32>, QsaError> {
        let projections =
            self.project_tokens(&weights.projections, hidden_states, positions.len())?;
        self.forward_projected_at(&weights.norms, &projections, positions, cache)
    }
}

fn checked_mul(what: &'static str, left: usize, right: usize) -> Result<usize, QsaError> {
    left.checked_mul(right)
        .ok_or(QsaError::SizeOverflow { what })
}

fn check_len(what: &'static str, actual: usize, expected: usize) -> Result<(), QsaError> {
    if actual != expected {
        return Err(QsaError::ShapeMismatch {
            what,
            expected,
            actual,
        });
    }
    Ok(())
}

fn ensure_finite(what: &'static str, values: &[f32]) -> Result<(), QsaError> {
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(QsaError::NonFinite { what, index });
    }
    Ok(())
}

fn alloc_zeroed_f32(what: &'static str, elements: usize) -> Result<Vec<f32>, QsaError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| QsaError::AllocationFailed { what, elements })?;
    values.resize(elements, 0.0);
    Ok(values)
}

fn alloc_zeroed_i8(what: &'static str, elements: usize) -> Result<Vec<i8>, QsaError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| QsaError::AllocationFailed { what, elements })?;
    values.resize(elements, 0);
    Ok(values)
}

fn alloc_zeroed_u8(what: &'static str, elements: usize) -> Result<Vec<u8>, QsaError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| QsaError::AllocationFailed { what, elements })?;
    values.resize(elements, 0);
    Ok(values)
}

fn alloc_zeroed_u16(what: &'static str, elements: usize) -> Result<Vec<u16>, QsaError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| QsaError::AllocationFailed { what, elements })?;
    values.resize(elements, 0);
    Ok(values)
}

fn round_shift_right(value: u32, shift: u32) -> u32 {
    debug_assert!((1..32).contains(&shift));
    let half = 1u32 << (shift - 1);
    let mask = (1u32 << shift) - 1;
    let remainder = value & mask;
    let mut quotient = value >> shift;
    if remainder > half || (remainder == half && (quotient & 1) != 0) {
        quotient += 1;
    }
    quotient
}

/// Round an f32 to IEEE binary16 bits (round-to-nearest-even), matching
/// `f16_from_f32` used by the reference KV scale/scratch paths for finite values.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }
    let half_exponent = exponent - 112;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let with_hidden = mantissa | 0x0080_0000;
        let shifted = round_shift_right(with_hidden, (14 - half_exponent) as u32);
        return sign | shifted as u16;
    }
    let mut rounded_mantissa = round_shift_right(mantissa, 13);
    let mut half_exponent = half_exponent as u16;
    if rounded_mantissa >= 0x400 {
        rounded_mantissa = 0;
        half_exponent += 1;
        if half_exponent >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | (half_exponent << 10) | rounded_mantissa as u16
}

/// E4M3 byte -> f32, matching the reference `kv_fp8_to_f32` (subnormal step 2^-9,
/// normals with bias 7, max finite magnitude 448).
fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let magnitude = u32::from(code & 0x7f);
    let value = if magnitude < 8 {
        magnitude as f32 * (1.0f32 / 512.0f32)
    } else {
        f32::from_bits((magnitude << 20) + 0x3c00_0000)
    };
    if code & 0x80 != 0 {
        -value
    } else {
        value
    }
}

/// f32 -> E4M3 byte (round-to-nearest-even, saturating at +-448, NaN -> 0),
/// matching the reference `kv_fp8_from_f32`.
fn fp8_e4m3_from_f32(value: f32) -> u8 {
    let magnitude = if value < 0.0 { -value } else { value };
    if magnitude.is_nan() {
        return 0;
    }
    let magnitude = if magnitude > KV_FP8_MAX {
        KV_FP8_MAX
    } else {
        magnitude
    };
    let code = if magnitude < 0.015625 {
        let scaled = magnitude * 512.0;
        let mut rounded = scaled as u32;
        let remainder = scaled - rounded as f32;
        if remainder > 0.5 || (remainder == 0.5 && (rounded & 1) != 0) {
            rounded += 1;
        }
        rounded
    } else {
        let bits = magnitude.to_bits();
        let rounded = bits + 0x7ffff + ((bits >> 20) & 1);
        let code = (rounded >> 20).saturating_sub(120 << 3);
        code.min(0x7e)
    };
    (code as u8) | if value < 0.0 { 0x80 } else { 0 }
}

fn quantize_int8_group(values: &[f32], codes: &mut [i8], scale_bits: &mut u16) {
    debug_assert_eq!(values.len(), KV_QUANT_GROUP);
    let amax = values
        .iter()
        .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
    let bits = f32_to_f16_bits(amax / 127.0);
    let scale = f16_to_f32(bits);
    *scale_bits = bits;
    if scale > 0.0 {
        for (code, &value) in codes.iter_mut().zip(values) {
            *code = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    } else {
        codes.fill(0);
    }
}

fn quantize_fp8_group(values: &[f32], codes: &mut [u8], scale_bits: &mut u16) {
    debug_assert_eq!(values.len(), KV_QUANT_GROUP);
    let amax = values
        .iter()
        .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
    let bits = f32_to_f16_bits(amax / KV_FP8_MAX);
    let scale = f16_to_f32(bits);
    *scale_bits = bits;
    if scale > 0.0 {
        for (code, &value) in codes.iter_mut().zip(values) {
            *code = fp8_e4m3_from_f32(value / scale);
        }
    } else {
        codes.fill(0);
    }
}

/// Orthonormal 256-point FWHT (scale 1/16), self-inverse, matching the reference
/// `fwht256_cuda` used by the rotated Q4_0 KV codec.
fn fwht256_in_place(values: &mut [f32]) -> Result<(), QsaError> {
    if !values.len().is_multiple_of(256) {
        return Err(QsaError::InvalidConfig {
            field: "head_dim",
            message: format!(
                "FWHT-256 input length {} is not a multiple of 256",
                values.len()
            ),
        });
    }
    let scale = 1.0f32 / 16.0f32;
    for block in values.as_chunks_mut::<256>().0 {
        let mut half = 1;
        while half < 256 {
            let step = half * 2;
            for start in (0..256).step_by(step) {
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

fn quantize_q4_group(values: &[f32], codes: &mut [u8], scale_bits: &mut u16) {
    debug_assert_eq!(values.len(), 32);
    debug_assert_eq!(codes.len(), 16);
    let mut amax = values[0].abs();
    let mut max_value = values[0];
    for &value in &values[1..] {
        let magnitude = value.abs();
        if magnitude > amax || (magnitude == amax && value > max_value) {
            amax = magnitude;
            max_value = value;
        }
    }
    let scale = max_value / -8.0f32;
    *scale_bits = f32_to_f16_bits(scale);
    let inv = if scale != 0.0 { 1.0f32 / scale } else { 0.0f32 };
    for index in 0..16 {
        let low = ((values[index] * inv + 8.5f32).trunc() as i32).clamp(0, 15) as u8;
        let high = ((values[index + 16] * inv + 8.5f32).trunc() as i32).clamp(0, 15) as u8;
        codes[index] = low | (high << 4);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_q4_plane(
    start: usize,
    tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
    values: &[f32],
    codes: &mut [u8],
    scales: &mut [u16],
    rotated: &mut [f32],
) -> Result<(), QsaError> {
    let width = n_kv_heads * head_dim;
    let code_width = width / 2;
    let blocks_per_head = head_dim / 32;
    let scales_per_token = n_kv_heads * blocks_per_head;
    for token in 0..tokens {
        let token_index = start + token;
        let code_token = token_index * code_width;
        let scale_token = token_index * scales_per_token;
        for head in 0..n_kv_heads {
            let source = token * width + head * head_dim;
            rotated.copy_from_slice(&values[source..source + head_dim]);
            fwht256_in_place(rotated)?;
            let code_head = code_token + head * (head_dim / 2);
            let scale_head = scale_token + head * blocks_per_head;
            for block in 0..blocks_per_head {
                let source_block = block * 32;
                let destination = code_head + block * 16;
                quantize_q4_group(
                    &rotated[source_block..source_block + 32],
                    &mut codes[destination..destination + 16],
                    &mut scales[scale_head + block],
                );
            }
        }
    }
    Ok(())
}

fn alloc_none_seal_blocks(
    what: &'static str,
    count: usize,
) -> Result<Vec<Option<SealBlock>>, QsaError> {
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| QsaError::AllocationFailed {
            what,
            elements: count,
        })?;
    blocks.resize_with(count, || None);
    Ok(blocks)
}

fn seal_sign(index: usize) -> f32 {
    if ((index as u32).wrapping_mul(0x9e37_79b1) >> 7) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

fn fwht128_in_place(values: &mut [f32]) -> Result<(), QsaError> {
    if !values.len().is_multiple_of(SEAL_HALF_DIM) {
        return Err(QsaError::InvalidConfig {
            field: "head_dim",
            message: format!(
                "FWHT-128 input length {} is not a multiple of {SEAL_HALF_DIM}",
                values.len()
            ),
        });
    }
    let scale = 1.0f32 / (SEAL_HALF_DIM as f32).sqrt();
    for block in values.as_chunks_mut::<SEAL_HALF_DIM>().0 {
        let mut half = 1;
        while half < SEAL_HALF_DIM {
            let step = half * 2;
            for start in (0..SEAL_HALF_DIM).step_by(step) {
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

fn quant_lloyd2(value: f32) -> u8 {
    SEAL_MID2.iter().filter(|&&mid| value >= mid).count() as u8
}

fn quant_lloyd4(value: f32) -> u8 {
    SEAL_MID4.iter().filter(|&&mid| value >= mid).count() as u8
}

#[allow(clippy::needless_range_loop)]
fn encode_seal_block(
    bits: u8,
    rotated_tokens: &[[f32; SEAL_HALF_DIM]; SEAL_BLOCK_TOKS],
) -> Result<SealBlock, QsaError> {
    let mut means = [0.0f32; SEAL_HALF_DIM];
    for token in 0..SEAL_BLOCK_TOKS {
        for (mean, &value) in means.iter_mut().zip(&rotated_tokens[token]) {
            *mean += value;
        }
    }
    let inv_tokens = 1.0f32 / SEAL_BLOCK_TOKS as f32;
    for mean in &mut means {
        *mean *= inv_tokens;
    }
    let max_abs = means
        .iter()
        .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
    let mean_scale = if max_abs > 0.0 {
        max_abs / 7.5f32
    } else {
        0.0f32
    };
    let mean_scale_f16 = f32_to_f16_bits(mean_scale);
    let stored_mean_scale = f16_to_f32(mean_scale_f16);
    let inv_mean_scale = if stored_mean_scale > 0.0 {
        1.0f32 / stored_mean_scale
    } else {
        0.0f32
    };
    let mut mean_q4 = [0u8; 64];
    let mut reconstructed_means = [0.0f32; SEAL_HALF_DIM];
    for index in 0..SEAL_HALF_DIM {
        let code = (means[index] * inv_mean_scale + 7.5f32)
            .round_ties_even()
            .clamp(0.0, 15.0) as u8;
        let byte = index / 2;
        if index % 2 == 0 {
            mean_q4[byte] |= code;
        } else {
            mean_q4[byte] |= code << 4;
        }
        reconstructed_means[index] = (code as f32 - 7.5f32) * stored_mean_scale;
    }
    let code_len = match bits {
        4 => SEAL_BLOCK_TOKS * 64,
        2 => SEAL_BLOCK_TOKS * 32,
        _ => {
            return Err(QsaError::InvalidConfig {
                field: "seal_bits",
                message: format!("SealKV supports 2 or 4 bits, got {bits}"),
            });
        }
    };
    let mut codes = alloc_zeroed_u8("seal_codes", code_len)?;
    let mut tok_std_f16 = [0u16; SEAL_BLOCK_TOKS];
    for token in 0..SEAL_BLOCK_TOKS {
        let mut residuals = [0.0f32; SEAL_HALF_DIM];
        let mut variance = 0.0f32;
        for index in 0..SEAL_HALF_DIM {
            let residual = rotated_tokens[token][index] - reconstructed_means[index];
            residuals[index] = residual;
            variance += residual * residual;
        }
        let std_dev = (variance / SEAL_HALF_DIM as f32).sqrt();
        let std_bits = f32_to_f16_bits(std_dev);
        tok_std_f16[token] = std_bits;
        let stored_std = f16_to_f32(std_bits);
        let inv_std = if stored_std > 1e-12f32 {
            1.0f32 / stored_std
        } else {
            0.0f32
        };
        if bits == 4 {
            for index in 0..SEAL_HALF_DIM {
                let code = quant_lloyd4(residuals[index] * inv_std);
                let byte = token * 64 + index / 2;
                if index % 2 == 0 {
                    codes[byte] |= code;
                } else {
                    codes[byte] |= code << 4;
                }
            }
        } else {
            for index in 0..SEAL_HALF_DIM {
                let code = quant_lloyd2(residuals[index] * inv_std);
                let byte = token * 32 + index / 4;
                codes[byte] |= code << ((index % 4) * 2);
            }
        }
    }
    Ok(SealBlock {
        bits,
        mean_scale_f16,
        mean_q4,
        tok_std_f16,
        codes,
    })
}

fn decode_seal_block(
    block: &SealBlock,
    sub_token: usize,
) -> Result<[f32; SEAL_HALF_DIM], QsaError> {
    if sub_token >= SEAL_BLOCK_TOKS {
        return Err(QsaError::InvalidCacheState {
            message: format!("SealKV sub-token {sub_token} outside block of {SEAL_BLOCK_TOKS}"),
        });
    }
    let expected_codes = match block.bits {
        4 => SEAL_BLOCK_TOKS * 64,
        2 => SEAL_BLOCK_TOKS * 32,
        other => {
            return Err(QsaError::InvalidCacheState {
                message: format!("SealKV block has invalid bits={other}"),
            });
        }
    };
    if block.codes.len() != expected_codes {
        return Err(QsaError::InvalidCacheState {
            message: format!(
                "SealKV block codes length {} != expected {expected_codes}",
                block.codes.len()
            ),
        });
    }
    let mean_scale = f16_to_f32(block.mean_scale_f16);
    let std_dev = f16_to_f32(block.tok_std_f16[sub_token]);
    let mut values = [0.0f32; SEAL_HALF_DIM];
    for (index, value) in values.iter_mut().enumerate() {
        let mean_byte = block.mean_q4[index / 2];
        let mean_code = if index % 2 == 0 {
            mean_byte & 0x0f
        } else {
            mean_byte >> 4
        };
        let mean = (mean_code as f32 - 7.5f32) * mean_scale;
        let centroid = if block.bits == 4 {
            let byte = block.codes[sub_token * 64 + index / 2];
            let code = if index % 2 == 0 {
                byte & 0x0f
            } else {
                byte >> 4
            };
            SEAL_LLOYD4[code as usize]
        } else {
            let byte = block.codes[sub_token * 32 + index / 4];
            let code = (byte >> ((index % 4) * 2)) & 0x03;
            SEAL_LLOYD2[code as usize]
        };
        *value = std_dev * centroid + mean;
    }
    fwht128_in_place(&mut values)?;
    for (index, value) in values.iter_mut().enumerate() {
        *value *= seal_sign(index);
    }
    Ok(values)
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn encode_seal_plane(
    block_begin: usize,
    block_end: usize,
    start: usize,
    end: usize,
    n_kv_heads: usize,
    head_dim: usize,
    bits: u8,
    values: &[f32],
    ring: &[u16],
    blocks: &mut [Option<SealBlock>],
) -> Result<(), QsaError> {
    let width = n_kv_heads * head_dim;
    let ring_tokens = ring.len() / width;
    let halves = head_dim / SEAL_HALF_DIM;
    for block_index in block_begin..block_end {
        for kv_head in 0..n_kv_heads {
            for half in 0..halves {
                let mut rotated = [[0.0f32; SEAL_HALF_DIM]; SEAL_BLOCK_TOKS];
                for sub in 0..SEAL_BLOCK_TOKS {
                    let token_position = block_index * SEAL_BLOCK_TOKS + sub;
                    let mut token_values = [0.0f32; SEAL_HALF_DIM];
                    for (index, value) in token_values.iter_mut().enumerate() {
                        let offset = kv_head * head_dim + half * SEAL_HALF_DIM + index;
                        let source_value = if token_position >= start && token_position < end {
                            values[(token_position - start) * width + offset]
                        } else {
                            let ring_index = token_position & (SEAL_RING_TOKS - 1);
                            if ring_index >= ring_tokens {
                                return Err(QsaError::InvalidCacheState {
                                    message: format!(
                                        "SealKV ring slot {ring_index} outside {ring_tokens} tokens while sealing block {block_index}"
                                    ),
                                });
                            }
                            f16_to_f32(ring[ring_index * width + offset])
                        };
                        *value = source_value * seal_sign(index);
                    }
                    fwht128_in_place(&mut token_values)?;
                    rotated[sub] = token_values;
                }
                let block = encode_seal_block(bits, &rotated)?;
                let block_storage_index = (block_index * n_kv_heads + kv_head) * halves + half;
                let block_count = blocks.len();
                let destination = blocks.get_mut(block_storage_index).ok_or_else(|| {
                    QsaError::InvalidCacheState {
                        message: format!(
                            "SealKV block index {block_storage_index} outside {block_count} allocated blocks"
                        ),
                    }
                })?;
                *destination = Some(block);
            }
        }
    }
    Ok(())
}

fn linear_rows(
    input: &[f32],
    tokens: usize,
    input_dim: usize,
    weight: &[f32],
    output_dim: usize,
    output: &mut [f32],
) {
    if let Some(projected) =
        crate::metal_qwen::project_rows(input, tokens, input_dim, weight, output_dim)
    {
        if projected.len() == output.len() {
            output.copy_from_slice(&projected);
            return;
        }
    }
    for token in 0..tokens {
        let input_row = &input[token * input_dim..(token + 1) * input_dim];
        let output_row = &mut output[token * output_dim..(token + 1) * output_dim];
        for (destination, weight_row) in output_row.iter_mut().zip(weight.chunks_exact(input_dim)) {
            let mut sum = 0.0f32;
            for (&w, &x) in weight_row.iter().zip(input_row) {
                sum += w * x;
            }
            *destination = sum;
        }
    }
}

fn normalize_rope_in_place(
    values: &mut [f32],
    weight: &[f32],
    position: Qwen4Position3D,
    config: &Qwen4QsaConfig,
) {
    let mean_square = values.iter().map(|&value| value * value).sum::<f32>() / values.len() as f32;
    let scale = 1.0f32 / (mean_square + config.rms_eps).sqrt();
    for (value, &w) in values.iter_mut().zip(weight) {
        *value = (*value * scale) * (1.0 + w);
    }
    apply_rope_in_place(values, position, config);
}

fn apply_rope_in_place(values: &mut [f32], position: Qwen4Position3D, config: &Qwen4QsaConfig) {
    let half = config.rope_dim / 2;
    for index in 0..half {
        let stream_position = match (config.position_mode, &config.mrope_sections) {
            (QsaPositionMode::MRope, Some(sections)) => {
                mrope_stream_position(position, sections, index)
            }
            _ => position.temporal,
        };
        let exponent = (2 * index) as f64 / config.rope_dim as f64;
        let angle = stream_position as f64 / config.rope_theta.powf(exponent);
        let cos = angle.cos() as f32;
        let sin = angle.sin() as f32;
        let x1 = values[index];
        let x2 = values[index + half];
        values[index] = x1 * cos - x2 * sin;
        values[index + half] = x2 * cos + x1 * sin;
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> Qwen4QsaConfig {
        Qwen4QsaConfig {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hidden_size: 2,
            max_context: 4,
            kv_format: QsaKvFormat::F32,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        }
    }

    fn zeros(n: usize) -> Vec<f32> {
        vec![0.0; n]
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
    fn single_token_hardcoded_output_and_gate() {
        let qsa = Qwen4Qsa::new(tiny_config()).unwrap();
        let mut cache = QsaCache::new(&tiny_config()).unwrap();
        let projections = Qwen4QsaProjections {
            tokens: 1,
            q: vec![1.0, 2.0, 0.0, 0.0],
            k: vec![1.0, 0.0],
            v: vec![3.0, 4.0],
            indexer_qk: vec![0.0, 0.0, 0.0, 0.0],
        };
        let norms = Qwen4QsaNormWeights {
            q_norm: &zeros(2),
            k_norm: &zeros(2),
            indexer_q_norm: &zeros(2),
            indexer_k_norm: &zeros(2),
        };
        let output = qsa
            .forward_projected(&norms, &projections, &mut cache)
            .unwrap();
        assert_eq!(output, vec![1.5, 2.0]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.value(0).unwrap(), vec![3.0, 4.0]);
        let expected_key = 1.0f32 / (0.5f32 + 1.0e-6).sqrt();
        assert!((cache.key(0).unwrap()[0] - expected_key).abs() < 1e-6);
        assert_eq!(cache.key(0).unwrap()[1], 0.0);
    }

    #[test]
    fn projections_follow_out_by_hidden_row_major_layout() {
        let config = tiny_config();
        let qsa = Qwen4Qsa::new(config).unwrap();
        let weights = Qwen4QsaProjectionWeights {
            q_proj: &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0],
            k_proj: &[1.0, 0.0, 0.0, 1.0],
            v_proj: &[1.0, 1.0, -1.0, 2.0],
            indexer_qk_proj: &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0],
        };
        let projected = qsa.project_tokens(&weights, &[1.0, 2.0], 1).unwrap();
        assert_eq!(projected.q, vec![1.0, 2.0, 3.0, 2.0]);
        assert_eq!(projected.k, vec![1.0, 2.0]);
        assert_eq!(projected.v, vec![3.0, 3.0]);
        assert_eq!(projected.indexer_qk, vec![1.0, 2.0, 3.0, -1.0]);
    }

    #[test]
    fn selection_ties_take_lowest_groups_and_include_tail() {
        let mut config = tiny_config();
        config.indexer_top_k = 4;
        config.max_context = 12;
        let mut cache = QsaCache::new(&config).unwrap();
        cache.len = 12;
        cache.pooled_count = 3;
        for group in 0..3 {
            cache.indexer_pooled[group * 2..group * 2 + 2].copy_from_slice(&[1.0, 0.0]);
        }
        let query = [1.0, 0.0];
        let selection = cache.select_tokens(&query, 11).unwrap();
        assert_eq!(selection.complete_groups, 3);
        assert_eq!(selection.selected_groups, vec![0]);
        assert_eq!(selection.tail_start, 12);
        assert_eq!(selection.tail_end, 12);
        assert_eq!(selection.selected_tokens, vec![0, 1, 2, 3]);
        let expected_score = 1.0 / 2.0f32.sqrt();
        assert!(selection
            .group_scores
            .iter()
            .all(|score| (*score - expected_score).abs() < 1e-6));

        let selection = cache.select_tokens(&query, 9).unwrap();
        assert_eq!(selection.complete_groups, 2);
        assert_eq!(selection.selected_groups, vec![0]);
        assert_eq!(selection.tail_start, 8);
        assert_eq!(selection.tail_end, 10);
        assert_eq!(selection.selected_tokens, vec![0, 1, 2, 3, 8, 9]);

        let no_complete = cache.select_tokens(&query, 2).unwrap();
        assert_eq!(no_complete.complete_groups, 0);
        assert!(no_complete.selected_groups.is_empty());
        assert_eq!(no_complete.selected_tokens, vec![0, 1, 2]);

        let mut top_two = QsaCache::new(&Qwen4QsaConfig {
            indexer_top_k: 8,
            max_context: 12,
            ..tiny_config()
        })
        .unwrap();
        top_two.len = 12;
        top_two.pooled_count = 3;
        for group in 0..3 {
            top_two.indexer_pooled[group * 2..group * 2 + 2].copy_from_slice(&[1.0, 0.0]);
        }
        let selection = top_two.select_tokens(&query, 11).unwrap();
        assert_eq!(selection.selected_groups, vec![0, 1]);
        assert_eq!(selection.selected_tokens, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn unsupported_variants_and_shape_errors_are_typed() {
        let mut config = tiny_config();
        config.compression_ratio = 2;
        assert_eq!(
            Qwen4Qsa::new(config).unwrap_err(),
            QsaError::UnsupportedVariant {
                feature: "compression_ratio",
                detail: "compression_ratio=2 is not implemented; Qwen4 QSA uses 4-token groups"
                    .to_string(),
            }
        );

        let mut config = tiny_config();
        config.kv_format = QsaKvFormat::Q4;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::InvalidConfig {
                field: "head_dim",
                ..
            })
        ));

        let mut config = tiny_config();
        config.kv_format = QsaKvFormat::Seal4;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::InvalidConfig {
                field: "head_dim",
                ..
            })
        ));

        let mut config = tiny_config();
        config.kv_format = QsaKvFormat::Seal2;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::InvalidConfig {
                field: "head_dim",
                ..
            })
        ));

        let mut config = tiny_config();
        config.kv_format = QsaKvFormat::Int8;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::InvalidConfig {
                field: "head_dim",
                ..
            })
        ));

        let mut config = tiny_config();
        config.position_mode = QsaPositionMode::MRope;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::UnsupportedVariant {
                feature: "position_mode",
                ..
            })
        ));

        let mut config = tiny_config();
        config.indexer_top_k = 5;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::UnsupportedVariant {
                feature: "indexer_top_k",
                ..
            })
        ));

        let mut config = tiny_config();
        config.rope_dim = 1;
        assert!(matches!(
            Qwen4Qsa::new(config),
            Err(QsaError::InvalidConfig {
                field: "rope_dim",
                ..
            })
        ));

        let qsa = Qwen4Qsa::new(tiny_config()).unwrap();
        let mut cache = QsaCache::new(&tiny_config()).unwrap();
        let projections = Qwen4QsaProjections {
            tokens: 1,
            q: vec![0.0; 3],
            k: vec![0.0; 2],
            v: vec![0.0; 2],
            indexer_qk: vec![0.0; 4],
        };
        let norms = Qwen4QsaNormWeights {
            q_norm: &zeros(2),
            k_norm: &zeros(2),
            indexer_q_norm: &zeros(2),
            indexer_k_norm: &zeros(2),
        };
        assert_eq!(
            qsa.forward_projected(&norms, &projections, &mut cache)
                .unwrap_err(),
            QsaError::ShapeMismatch {
                what: "q_projection",
                expected: 4,
                actual: 3,
            }
        );
        assert_eq!(cache.len(), 0);

        let mut larger = tiny_config();
        larger.max_context = 8;
        larger.head_dim = 4;
        larger.rope_dim = 2;
        larger.indexer_dim = 4;
        larger.rope_theta = 32.0;
        let other = Qwen4Qsa::new(larger).unwrap();
        assert_eq!(
            other
                .forward_projected(&norms, &projections, &mut cache)
                .unwrap_err(),
            QsaError::ConfigMismatch
        );
    }

    #[test]
    fn context_bound_is_enforced_and_reset_clears_logical_state() {
        let qsa = Qwen4Qsa::new(tiny_config()).unwrap();
        let mut cache = qsa.new_cache().unwrap();
        let zero_norm = zeros(2);
        let norms = Qwen4QsaNormWeights {
            q_norm: &zero_norm,
            k_norm: &zero_norm,
            indexer_q_norm: &zero_norm,
            indexer_k_norm: &zero_norm,
        };
        let projections = |tokens: usize| Qwen4QsaProjections {
            tokens,
            q: vec![0.0; tokens * 4],
            k: vec![0.0; tokens * 2],
            v: vec![0.0; tokens * 2],
            indexer_qk: vec![0.0; tokens * 4],
        };
        let output = qsa
            .forward_projected(&norms, &projections(4), &mut cache)
            .unwrap();
        assert_eq!(output.len(), 8);
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.pooled_group_count(), 1);
        assert_eq!(
            qsa.forward_projected(&norms, &projections(1), &mut cache)
                .unwrap_err(),
            QsaError::ContextLengthExceeded {
                position: 4,
                tokens: 1,
                max_context: 4,
            }
        );
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.pooled_group_count(), 1);
        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.pooled_group_count(), 0);
        assert_eq!(
            cache.key(0).unwrap_err(),
            QsaError::TokenOutOfBounds { token: 0, len: 0 }
        );
    }

    #[test]
    fn chunked_and_full_prefill_match_exactly() {
        let mut config = tiny_config();
        config.max_context = 12;
        let qsa = Qwen4Qsa::new(config.clone()).unwrap();
        let hidden = deterministic_values("hidden", 12 * config.hidden_size);
        let q_weight = deterministic_values("q", 4 * config.hidden_size);
        let k_weight = deterministic_values("k", 2 * config.hidden_size);
        let v_weight = deterministic_values("v", 2 * config.hidden_size);
        let indexer_weight = deterministic_values("ix", 4 * config.hidden_size);
        let q_norm = deterministic_values("qn", 2);
        let k_norm = deterministic_values("kn", 2);
        let iq_norm = deterministic_values("iqn", 2);
        let ik_norm = deterministic_values("ikn", 2);
        let weights = Qwen4QsaWeights {
            projections: Qwen4QsaProjectionWeights {
                q_proj: &q_weight,
                k_proj: &k_weight,
                v_proj: &v_weight,
                indexer_qk_proj: &indexer_weight,
            },
            norms: Qwen4QsaNormWeights {
                q_norm: &q_norm,
                k_norm: &k_norm,
                indexer_q_norm: &iq_norm,
                indexer_k_norm: &ik_norm,
            },
        };
        let mut full_cache = qsa.new_cache().unwrap();
        let full = qsa.forward(&weights, &hidden, 12, &mut full_cache).unwrap();

        let mut chunk_cache = qsa.new_cache().unwrap();
        let mut chunked = Vec::new();
        let mut offset = 0usize;
        for count in [3usize, 2, 7] {
            let hidden_start = offset * config.hidden_size;
            let hidden_end = (offset + count) * config.hidden_size;
            let part = qsa
                .forward(
                    &weights,
                    &hidden[hidden_start..hidden_end],
                    count,
                    &mut chunk_cache,
                )
                .unwrap();
            chunked.extend_from_slice(&part);
            offset += count;
        }
        assert_eq!(chunked, full);
        assert_eq!(chunk_cache.len(), 12);
        assert_eq!(chunk_cache.pooled_group_count(), 3);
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

    #[test]
    fn matches_independent_scalar_reference() {
        let config = Qwen4QsaConfig {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-5,
            indexer_heads: 2,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hidden_size: 3,
            max_context: 12,
            kv_format: QsaKvFormat::F32,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        };
        let qsa = Qwen4Qsa::new(config.clone()).unwrap();
        let tokens = 12;
        let hidden = deterministic_values("hidden", tokens * config.hidden_size);
        let q_weight = deterministic_values(
            "q_weight",
            config.n_heads * 2 * config.head_dim * config.hidden_size,
        );
        let k_weight = deterministic_values(
            "k_weight",
            config.n_kv_heads * config.head_dim * config.hidden_size,
        );
        let v_weight = deterministic_values(
            "v_weight",
            config.n_kv_heads * config.head_dim * config.hidden_size,
        );
        let indexer_weight = deterministic_values(
            "indexer_weight",
            (config.indexer_heads + 1) * config.indexer_dim * config.hidden_size,
        );
        let q_norm = deterministic_values("q_norm", config.head_dim);
        let k_norm = deterministic_values("k_norm", config.head_dim);
        let iq_norm = deterministic_values("iq_norm", config.indexer_dim);
        let ik_norm = deterministic_values("ik_norm", config.indexer_dim);
        let weights = Qwen4QsaWeights {
            projections: Qwen4QsaProjectionWeights {
                q_proj: &q_weight,
                k_proj: &k_weight,
                v_proj: &v_weight,
                indexer_qk_proj: &indexer_weight,
            },
            norms: Qwen4QsaNormWeights {
                q_norm: &q_norm,
                k_norm: &k_norm,
                indexer_q_norm: &iq_norm,
                indexer_k_norm: &ik_norm,
            },
        };
        let mut cache = qsa.new_cache().unwrap();
        let actual = qsa.forward(&weights, &hidden, tokens, &mut cache).unwrap();
        let expected = independent_reference(&config, &hidden, &weights, tokens);
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let error = (*actual as f64 - *expected).abs();
            assert!(
                error < 2.0e-4,
                "output[{index}] actual={actual} reference={expected} error={error}"
            );
        }
    }

    fn independent_reference(
        config: &Qwen4QsaConfig,
        hidden: &[f32],
        weights: &Qwen4QsaWeights<'_>,
        tokens: usize,
    ) -> Vec<f64> {
        let h = config.hidden_size;
        let hd = config.head_dim;
        let ixh = config.indexer_heads;
        let ixd = config.indexer_dim;
        let r = config.compression_ratio;
        let n_heads = config.n_heads;
        let n_kv = config.n_kv_heads;
        let q_width = n_heads * hd;
        let kv_width = n_kv * hd;
        let ix_width = (ixh + 1) * ixd;
        let lin = |x: &[f64], weight: &[f32], out_dim: usize| -> Vec<f64> {
            let mut output = vec![0.0f64; out_dim];
            for out in 0..out_dim {
                let mut sum = 0.0f64;
                for input in 0..h {
                    sum += x[input] * f64::from(weight[out * h + input]);
                }
                output[out] = sum;
            }
            output
        };
        let rms = |x: &[f64], weight: &[f32]| -> Vec<f64> {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let scale = 1.0 / (mean + f64::from(config.rms_eps)).sqrt();
            x.iter()
                .zip(weight)
                .map(|(&v, &w)| v * scale * (1.0 + f64::from(w)))
                .collect()
        };
        let rope = |x: &mut [f64], position: usize| {
            let half = config.rope_dim / 2;
            for i in 0..half {
                let exponent = (2 * i) as f64 / config.rope_dim as f64;
                let angle = position as f64 / config.rope_theta.powf(exponent);
                let (cos, sin) = (angle.cos(), angle.sin());
                let (x1, x2) = (x[i], x[i + half]);
                x[i] = x1 * cos - x2 * sin;
                x[i + half] = x2 * cos + x1 * sin;
            }
        };

        let mut q = Vec::with_capacity(tokens * n_heads * hd);
        let mut k = Vec::with_capacity(tokens * kv_width);
        let mut v = Vec::with_capacity(tokens * kv_width);
        let mut qi = Vec::with_capacity(tokens * ixh * ixd);
        let mut raw = Vec::with_capacity(tokens * ixd);
        let mut gates = Vec::with_capacity(tokens * n_heads * hd);
        for token in 0..tokens {
            let x = (0..h)
                .map(|i| f64::from(hidden[token * h + i]))
                .collect::<Vec<_>>();
            let q_proj = lin(&x, weights.projections.q_proj, n_heads * 2 * hd);
            let k_proj = lin(&x, weights.projections.k_proj, kv_width);
            let v_proj = lin(&x, weights.projections.v_proj, kv_width);
            let ix_proj = lin(&x, weights.projections.indexer_qk_proj, ix_width);
            for head in 0..n_heads {
                let start = head * 2 * hd;
                let mut query = q_proj[start..start + hd].to_vec();
                query = rms(&query, weights.norms.q_norm);
                rope(&mut query, token);
                q.extend_from_slice(&query);
                for d in 0..hd {
                    gates.push(sigmoid_f64(q_proj[start + hd + d]));
                }
            }
            for head in 0..n_kv {
                let start = head * hd;
                let mut key = k_proj[start..start + hd].to_vec();
                key = rms(&key, weights.norms.k_norm);
                rope(&mut key, token);
                k.extend_from_slice(&key);
                v.extend_from_slice(&v_proj[start..start + hd]);
            }
            for head in 0..ixh {
                let start = head * ixd;
                let mut query = rms(&ix_proj[start..start + ixd], weights.norms.indexer_q_norm);
                rope(&mut query, token);
                qi.extend_from_slice(&query);
            }
            raw.extend_from_slice(&ix_proj[ixh * ixd..ixh * ixd + ixd]);
        }
        let mut pooled: Vec<Vec<f64>> = Vec::new();
        for group in 0..tokens / r {
            let mut mean = vec![0.0; ixd];
            for token in 0..r {
                for d in 0..ixd {
                    mean[d] += raw[(group * r + token) * ixd + d] / r as f64;
                }
            }
            let mut key = rms(&mean, weights.norms.indexer_k_norm);
            rope(&mut key, group * r);
            pooled.push(key);
        }
        let mut output = vec![0.0f64; tokens * q_width];
        let scale = 1.0 / (hd as f64).sqrt();
        let group_budget = config.indexer_top_k / r;
        for position in 0..tokens {
            let n_kv_visible = position + 1;
            let complete = n_kv_visible / r;
            let mut scores = Vec::with_capacity(complete);
            for key in pooled.iter().take(complete) {
                let mut sum = 0.0;
                for head in 0..ixh {
                    let query = &qi[position * ixh * ixd + head * ixd..][..ixd];
                    let dot = query.iter().zip(key).map(|(a, b)| a * b).sum::<f64>();
                    if dot > 0.0 {
                        sum += dot;
                    }
                }
                scores.push(sum / (ixd as f64).sqrt());
            }
            let mut order: Vec<usize> = (0..complete).collect();
            order.sort_by(|&a, &b| {
                let ordering = scores[b].partial_cmp(&scores[a]).unwrap();
                ordering.then_with(|| a.cmp(&b))
            });
            order.truncate(group_budget.min(complete));
            order.sort_unstable();
            let mut selected = Vec::new();
            for group in order {
                for offset in 0..r {
                    selected.push(group * r + offset);
                }
            }
            selected.extend(complete * r..n_kv_visible);
            let rep = n_heads / n_kv;
            for head in 0..n_heads {
                let query = &q[(position * n_heads + head) * hd..][..hd];
                let kv_head = head / rep;
                let mut logits = Vec::with_capacity(selected.len());
                for &token in &selected {
                    let key = &k[token * kv_width + kv_head * hd..][..hd];
                    let mut dot = 0.0;
                    for d in 0..hd {
                        dot += query[d] * key[d];
                    }
                    logits.push(dot * scale);
                }
                let max = logits
                    .iter()
                    .fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
                let exp = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
                let sum = exp.iter().sum::<f64>();
                let mut result = vec![0.0f64; hd];
                for (index, &token) in selected.iter().enumerate() {
                    let weight = exp[index] / sum;
                    let value = &v[token * kv_width + kv_head * hd..][..hd];
                    for d in 0..hd {
                        result[d] += weight * value[d];
                    }
                }
                let gate_offset = (position * n_heads + head) * hd;
                for d in 0..hd {
                    output[position * q_width + head * hd + d] = result[d] * gates[gate_offset + d];
                }
            }
        }
        output
    }

    fn sigmoid_f64(value: f64) -> f64 {
        1.0 / (1.0 + (-value).exp())
    }

    fn quant_config(format: QsaKvFormat) -> Qwen4QsaConfig {
        Qwen4QsaConfig {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 64,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hidden_size: 2,
            max_context: 4,
            kv_format: format,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        }
    }

    fn q4_config() -> Qwen4QsaConfig {
        Qwen4QsaConfig {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 256,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 4,
            hidden_size: 2,
            max_context: 4,
            kv_format: QsaKvFormat::Q4,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        }
    }

    fn reference_round_shift(value: u32, shift: u32) -> u32 {
        let unit = 1u32 << shift;
        let quotient = value >> shift;
        let remainder = value % unit;
        let half = unit / 2;
        if remainder > half || (remainder == half && (quotient & 1) != 0) {
            quotient + 1
        } else {
            quotient
        }
    }

    fn reference_f32_to_f16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        let mantissa = bits & 0x007f_ffff;
        if exponent == 0xff {
            return if mantissa == 0 {
                sign | 0x7c00
            } else {
                sign | 0x7e00
            };
        }
        let half_exponent = exponent - 112;
        if half_exponent >= 0x1f {
            return sign | 0x7c00;
        }
        if half_exponent <= 0 {
            if half_exponent < -10 {
                return sign;
            }
            let with_hidden = mantissa | 0x0080_0000;
            return sign | reference_round_shift(with_hidden, (14 - half_exponent) as u32) as u16;
        }
        let mut rounded = reference_round_shift(mantissa, 13);
        let mut stored_exponent = half_exponent as u16;
        if rounded >= 0x400 {
            rounded = 0;
            stored_exponent += 1;
            if stored_exponent >= 0x1f {
                return sign | 0x7c00;
            }
        }
        sign | (stored_exponent << 10) | rounded as u16
    }

    fn reference_fp8_to_f32(code: u8) -> f32 {
        let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let magnitude = code & 0x7f;
        if magnitude < 8 {
            sign * (f32::from(magnitude) / 512.0)
        } else {
            let exponent = i32::from(magnitude >> 3) - 7;
            let mantissa = 1.0 + f32::from(magnitude & 7) / 8.0;
            sign * mantissa * 2.0f32.powi(exponent)
        }
    }

    fn reference_fp8_from_f32(value: f32) -> u8 {
        if value.is_nan() {
            return 0;
        }
        let sign = if value < 0.0 { 0x80 } else { 0 };
        let magnitude = value.abs().min(448.0);
        let mut best = 0u8;
        let mut best_diff = f32::INFINITY;
        let mut best_even = true;
        for code in 0u8..=0x7e {
            let diff = (reference_fp8_to_f32(code) - magnitude).abs();
            let even = code & 1 == 0;
            if diff < best_diff || (diff == best_diff && even && !best_even) {
                best = code;
                best_diff = diff;
                best_even = even;
            }
        }
        best | sign
    }

    fn reference_quant_dequant_int8(values: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(values.len());
        for group in values.as_chunks::<64>().0 {
            let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = crate::tensors::f16_to_f32(reference_f32_to_f16_bits(amax / 127.0));
            for &value in group {
                let code = if scale > 0.0 {
                    (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                let dequant = f32::from(code) * scale;
                output.push(crate::tensors::f16_to_f32(reference_f32_to_f16_bits(
                    dequant,
                )));
            }
        }
        output
    }

    fn reference_quant_dequant_fp8(values: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(values.len());
        for group in values.as_chunks::<64>().0 {
            let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = crate::tensors::f16_to_f32(reference_f32_to_f16_bits(amax / 448.0));
            for &value in group {
                let code = if scale > 0.0 {
                    reference_fp8_from_f32(value / scale)
                } else {
                    0
                };
                let dequant = reference_fp8_to_f32(code) * scale;
                output.push(crate::tensors::f16_to_f32(reference_f32_to_f16_bits(
                    dequant,
                )));
            }
        }
        output
    }

    fn reference_fwht256(values: &mut [f32]) {
        for block in values.as_chunks_mut::<256>().0 {
            let mut half = 1;
            while half < 256 {
                let step = half * 2;
                for start in (0..256).step_by(step) {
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
                *value *= 0.0625f32;
            }
        }
    }

    fn reference_quant_dequant_q4(values: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(values.len());
        for chunk in values.as_chunks::<256>().0 {
            let mut rotated = chunk.to_vec();
            reference_fwht256(&mut rotated);
            let mut dequantized_rotated = vec![0.0f32; 256];
            for block in 0..8 {
                let block_values = &rotated[block * 32..block * 32 + 32];
                let mut amax = block_values[0].abs();
                let mut max_value = block_values[0];
                for &value in &block_values[1..] {
                    let magnitude = value.abs();
                    if magnitude > amax || (magnitude == amax && value > max_value) {
                        amax = magnitude;
                        max_value = value;
                    }
                }
                let scale = max_value / -8.0f32;
                let stored_scale = crate::tensors::f16_to_f32(reference_f32_to_f16_bits(scale));
                let inv = if scale != 0.0 { 1.0f32 / scale } else { 0.0f32 };
                for index in 0..16 {
                    let low = ((block_values[index] * inv + 8.5f32).trunc() as i32).clamp(0, 15);
                    let high =
                        ((block_values[index + 16] * inv + 8.5f32).trunc() as i32).clamp(0, 15);
                    for (code, offset) in [(low, index), (high, index + 16)] {
                        let dequant = (code as f32 - 8.0f32) * stored_scale;
                        dequantized_rotated[block * 32 + offset] =
                            crate::tensors::f16_to_f32(reference_f32_to_f16_bits(dequant));
                    }
                }
            }
            reference_fwht256(&mut dequantized_rotated);
            output.extend_from_slice(&dequantized_rotated);
        }
        output
    }

    fn reference_quantized_row(format: QsaKvFormat, values: &[f32]) -> Vec<f32> {
        match format {
            QsaKvFormat::Int8 => reference_quant_dequant_int8(values),
            QsaKvFormat::Fp8 => reference_quant_dequant_fp8(values),
            QsaKvFormat::Q4 => reference_quant_dequant_q4(values),
            other => panic!("unsupported quantized reference format {other:?}"),
        }
    }

    #[test]
    fn kv_quant_codecs_match_known_bits() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(448.0), 0x5f00);
        assert_eq!(f32_to_f16_bits(0.0), 0);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
        assert_eq!(reference_f32_to_f16_bits(448.0), 0x5f00);
        assert_eq!(reference_f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);

        assert_eq!(fp8_e4m3_from_f32(1.0), 0x38);
        assert_eq!(fp8_e4m3_from_f32(0.5), 0x30);
        assert_eq!(fp8_e4m3_from_f32(448.0), 0x7e);
        assert_eq!(fp8_e4m3_from_f32(-448.0), 0xfe);
        assert_eq!(fp8_e4m3_from_f32(0.015625), 0x08);
        assert_eq!(fp8_e4m3_from_f32(2.0f32.powi(-9)), 0x01);
        assert_eq!(fp8_e4m3_from_f32(f32::NAN), 0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xfe), -448.0);
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        for &value in &[1.0f32, 0.5, 3.0, 4.0, 8.0, 16.0, 0.015625, 2.0f32.powi(-9)] {
            let code = fp8_e4m3_from_f32(value);
            assert_eq!(code, reference_fp8_from_f32(value), "fp8 code for {value}");
            assert_eq!(fp8_e4m3_to_f32(code), reference_fp8_to_f32(code));
        }
    }

    #[test]
    fn quantized_cache_append_read_reset_and_reference_parity() {
        for format in [QsaKvFormat::Int8, QsaKvFormat::Fp8, QsaKvFormat::Q4] {
            let config = if format == QsaKvFormat::Q4 {
                q4_config()
            } else {
                quant_config(format)
            };
            let row_len = config.n_kv_heads * config.head_dim;
            let mut cache = QsaCache::new(&config).unwrap();
            assert_eq!(cache.kv_format(), format);
            let first_k = deterministic_values("quant_k0", row_len);
            let first_v = deterministic_values("quant_v0", row_len);
            let second_k = deterministic_values("quant_k1", row_len);
            let second_v = deterministic_values("quant_v1", row_len);
            let mut k_values = Vec::new();
            k_values.extend_from_slice(&first_k);
            k_values.extend_from_slice(&second_k);
            let mut v_values = Vec::new();
            v_values.extend_from_slice(&first_v);
            v_values.extend_from_slice(&second_v);
            cache.write_kv_rows(0, 2, &k_values, &v_values).unwrap();
            cache.len = 2;
            assert_eq!(
                cache.key(0).unwrap(),
                reference_quantized_row(format, &first_k)
            );
            assert_eq!(
                cache.key(1).unwrap(),
                reference_quantized_row(format, &second_k)
            );
            assert_eq!(
                cache.value(0).unwrap(),
                reference_quantized_row(format, &first_v)
            );
            assert_eq!(
                cache.value(1).unwrap(),
                reference_quantized_row(format, &second_v)
            );
            match &cache.kv {
                KvStorage::Int8 { k_scale, .. } => {
                    let expected = reference_f32_to_f16_bits(
                        first_k.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / 127.0,
                    );
                    assert_eq!(k_scale[0], expected);
                }
                KvStorage::Fp8 { k_scale, .. } => {
                    let expected = reference_f32_to_f16_bits(
                        first_k.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / 448.0,
                    );
                    assert_eq!(k_scale[0], expected);
                }
                KvStorage::Q4 { k_scale, .. } => {
                    let mut rotated = first_k.clone();
                    reference_fwht256(&mut rotated);
                    let first_block = &rotated[..32];
                    let mut amax = first_block[0].abs();
                    let mut max_value = first_block[0];
                    for &value in &first_block[1..] {
                        let magnitude = value.abs();
                        if magnitude > amax || (magnitude == amax && value > max_value) {
                            amax = magnitude;
                            max_value = value;
                        }
                    }
                    assert_eq!(k_scale[0], reference_f32_to_f16_bits(max_value / -8.0));
                }
                KvStorage::F32 { .. } | KvStorage::Seal { .. } => {
                    panic!("expected quantized Int8/Fp8/Q4 storage")
                }
            }

            cache.reset();
            assert!(cache.is_empty());
            assert_eq!(
                cache.key(0).unwrap_err(),
                QsaError::TokenOutOfBounds { token: 0, len: 0 }
            );
            let replaced_k = deterministic_values("quant_k_reset", row_len);
            let replaced_v = deterministic_values("quant_v_reset", row_len);
            cache.write_kv_rows(0, 1, &replaced_k, &replaced_v).unwrap();
            cache.len = 1;
            assert_eq!(
                cache.key(0).unwrap(),
                reference_quantized_row(format, &replaced_k)
            );
            assert_eq!(
                cache.value(0).unwrap(),
                reference_quantized_row(format, &replaced_v)
            );
            assert_eq!(
                cache.key(1).unwrap_err(),
                QsaError::TokenOutOfBounds { token: 1, len: 1 }
            );
        }
    }

    fn reference_quantized_attention(
        config: &Qwen4QsaConfig,
        projections: &Qwen4QsaProjections,
    ) -> Vec<f64> {
        let tokens = projections.tokens;
        let hd = config.head_dim;
        let nh = config.n_heads;
        let nkv = config.n_kv_heads;
        let kv_width = nkv * hd;
        let q_width = nh * 2 * hd;
        let eps = config.rms_eps;
        let norm = |values: &[f32]| -> Vec<f32> {
            let mean = values.iter().map(|&v| v * v).sum::<f32>() / values.len() as f32;
            let scale = 1.0f32 / (mean + eps).sqrt();
            values.iter().map(|&v| v * scale).collect()
        };
        let rope = |values: &mut [f32], position: usize| {
            let half = config.rope_dim / 2;
            for index in 0..half {
                let exponent = (2 * index) as f64 / config.rope_dim as f64;
                let angle = position as f64 / config.rope_theta.powf(exponent);
                let cos = angle.cos() as f32;
                let sin = angle.sin() as f32;
                let x1 = values[index];
                let x2 = values[index + half];
                values[index] = x1 * cos - x2 * sin;
                values[index + half] = x2 * cos + x1 * sin;
            }
        };
        let mut q = vec![Vec::<f32>::new(); tokens];
        let mut gates = vec![Vec::<f32>::new(); tokens];
        let mut k = Vec::with_capacity(tokens);
        let mut v = Vec::with_capacity(tokens);
        for token in 0..tokens {
            for head in 0..nh {
                let start = token * q_width + head * 2 * hd;
                let mut query = norm(&projections.q[start..start + hd]);
                rope(&mut query, token);
                q[token].extend_from_slice(&query);
                for d in 0..hd {
                    gates[token].push(sigmoid(projections.q[start + hd + d]));
                }
            }
            let mut key = norm(&projections.k[token * kv_width..(token + 1) * kv_width]);
            rope(&mut key, token);
            k.extend_from_slice(&key);
            v.extend_from_slice(&projections.v[token * kv_width..(token + 1) * kv_width]);
        }
        let k_dequant = reference_quantized_row(config.kv_format, &k);
        let v_dequant = reference_quantized_row(config.kv_format, &v);
        let scale = 1.0f64 / (hd as f64).sqrt();
        let head_ratio = nh / nkv;
        let mut output = vec![0.0f64; tokens * nh * hd];
        for token in 0..tokens {
            for head in 0..nh {
                let query = &q[token][head * hd..(head + 1) * hd];
                let kv_head = head / head_ratio;
                let mut logits = Vec::with_capacity(token + 1);
                for source in 0..=token {
                    let key_start = source * kv_width + kv_head * hd;
                    let key = &k_dequant[key_start..key_start + hd];
                    let dot = query
                        .iter()
                        .zip(key)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>();
                    logits.push(dot * scale);
                }
                let max = logits
                    .iter()
                    .fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
                let exp = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
                let sum = exp.iter().sum::<f64>();
                let mut result = vec![0.0f64; hd];
                for (source, &weight) in (0..=token).zip(&exp) {
                    let weight = weight / sum;
                    let value_start = source * kv_width + kv_head * hd;
                    let value = &v_dequant[value_start..value_start + hd];
                    for d in 0..hd {
                        result[d] += weight * f64::from(value[d]);
                    }
                }
                for d in 0..hd {
                    output[(token * nh + head) * hd + d] =
                        result[d] * f64::from(gates[token][head * hd + d]);
                }
            }
        }
        output
    }

    fn assert_quantized_attention_matches(format: QsaKvFormat) {
        let config = if format == QsaKvFormat::Q4 {
            q4_config()
        } else {
            quant_config(format)
        };
        let qsa = Qwen4Qsa::new(config.clone()).unwrap();
        let mut cache = qsa.new_cache().unwrap();
        let tokens = 2usize;
        let q_width = config.n_heads * 2 * config.head_dim;
        let kv_width = config.n_kv_heads * config.head_dim;
        let q = deterministic_values("quant_q", tokens * q_width);
        let k = deterministic_values("quant_k", tokens * kv_width);
        let v = deterministic_values("quant_v", tokens * kv_width);
        let projections = Qwen4QsaProjections {
            tokens,
            q,
            k,
            v,
            indexer_qk: vec![0.0; tokens * (config.indexer_heads + 1) * config.indexer_dim],
        };
        let q_norm = zeros(config.head_dim);
        let k_norm = zeros(config.head_dim);
        let iq_norm = zeros(config.indexer_dim);
        let ik_norm = zeros(config.indexer_dim);
        let norms = Qwen4QsaNormWeights {
            q_norm: &q_norm,
            k_norm: &k_norm,
            indexer_q_norm: &iq_norm,
            indexer_k_norm: &ik_norm,
        };
        let actual = qsa
            .forward_projected(&norms, &projections, &mut cache)
            .unwrap();
        let expected = reference_quantized_attention(&config, &projections);
        assert_eq!(actual.len(), expected.len());
        assert_eq!(cache.len(), tokens);
        let tolerance = if format == QsaKvFormat::Q4 {
            5.0e-3
        } else {
            3.0e-3
        };
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let difference = (f64::from(*actual) - *expected).abs();
            assert!(
                difference < tolerance,
                "{format:?} output[{index}]: actual={actual} reference={expected} diff={difference}"
            );
        }
    }

    #[test]
    fn int8_attention_uses_dequantized_kv_and_matches_reference() {
        assert_quantized_attention_matches(QsaKvFormat::Int8);
    }

    #[test]
    fn fp8_attention_uses_dequantized_kv_and_matches_reference() {
        assert_quantized_attention_matches(QsaKvFormat::Fp8);
    }

    #[test]
    fn q4_attention_uses_rotated_dequantized_kv_and_matches_reference() {
        assert_quantized_attention_matches(QsaKvFormat::Q4);
    }

    #[test]
    fn q4_fwht256_known_transform_and_involution() {
        let ones = [1.0f32; 256];
        let mut transformed = ones;
        fwht256_in_place(&mut transformed).unwrap();
        assert_close(
            &transformed,
            &{
                let mut expected = vec![0.0f64; 256];
                expected[0] = 16.0;
                expected
            },
            1e-5,
            "fwht256 ones",
        );
        fwht256_in_place(&mut transformed).unwrap();
        assert_close(
            &transformed,
            &ones.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            1e-5,
            "fwht256 inverse",
        );
        let original = deterministic_values("fwht256", 512);
        let mut inverse = original.clone();
        fwht256_in_place(&mut inverse).unwrap();
        let norm_after: f32 = inverse.iter().map(|v| v * v).sum();
        let norm_before: f32 = original.iter().map(|v| v * v).sum();
        assert!((norm_after - norm_before).abs() < 1e-3);
        fwht256_in_place(&mut inverse).unwrap();
        assert_close(
            &inverse,
            &original.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            2e-5,
            "fwht256 involution",
        );
    }

    fn seal_config(format: QsaKvFormat) -> Qwen4QsaConfig {
        Qwen4QsaConfig {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 128,
            rope_dim: 2,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-6,
            indexer_heads: 1,
            indexer_dim: 2,
            compression_ratio: 4,
            indexer_top_k: 256,
            hidden_size: 2,
            max_context: 192,
            kv_format: format,
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
        }
    }

    fn reference_fwht128(values: &mut [f32]) {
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
            let scale = 1.0f32 / 128.0f32.sqrt();
            for value in block.iter_mut() {
                *value *= scale;
            }
        }
    }

    fn reference_seal_sign(index: usize) -> f32 {
        if ((index as u32).wrapping_mul(0x9e37_79b1) >> 7) & 1 != 0 {
            -1.0
        } else {
            1.0
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn reference_seal_roundtrip(bits: u8, original: &[[f32; 128]; 16]) -> [[f32; 128]; 16] {
        let mut rotated = [[0.0f32; 128]; 16];
        for token in 0..16 {
            let mut values = original[token];
            for (index, value) in values.iter_mut().enumerate() {
                *value *= reference_seal_sign(index);
            }
            reference_fwht128(&mut values);
            rotated[token] = values;
        }
        let mut means = [0.0f32; 128];
        for token in 0..16 {
            for (mean, &value) in means.iter_mut().zip(&rotated[token]) {
                *mean += value / 16.0f32;
            }
        }
        let max_abs = means
            .iter()
            .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
        let mean_scale = if max_abs > 0.0 {
            max_abs / 7.5f32
        } else {
            0.0f32
        };
        let stored_mean_scale = crate::tensors::f16_to_f32(reference_f32_to_f16_bits(mean_scale));
        let inv_mean_scale = if stored_mean_scale > 0.0 {
            1.0f32 / stored_mean_scale
        } else {
            0.0f32
        };
        let mut reconstructed_means = [0.0f32; 128];
        for index in 0..128 {
            let code = (means[index] * inv_mean_scale + 7.5f32)
                .round_ties_even()
                .clamp(0.0, 15.0);
            reconstructed_means[index] = (code - 7.5f32) * stored_mean_scale;
        }
        let mut decoded = [[0.0f32; 128]; 16];
        for token in 0..16 {
            let mut residuals = [0.0f32; 128];
            let mut variance = 0.0f32;
            for index in 0..128 {
                let residual = rotated[token][index] - reconstructed_means[index];
                residuals[index] = residual;
                variance += residual * residual;
            }
            let std_bits = reference_f32_to_f16_bits((variance / 128.0f32).sqrt());
            let stored_std = crate::tensors::f16_to_f32(std_bits);
            let inv_std = if stored_std > 1e-12f32 {
                1.0f32 / stored_std
            } else {
                0.0f32
            };
            let mut values = [0.0f32; 128];
            for index in 0..128 {
                let z = residuals[index] * inv_std;
                let centroid = if bits == 4 {
                    let code = SEAL_MID4.iter().filter(|&&mid| z >= mid).count();
                    SEAL_LLOYD4[code]
                } else {
                    let code = SEAL_MID2.iter().filter(|&&mid| z >= mid).count();
                    SEAL_LLOYD2[code]
                };
                values[index] = stored_std * centroid + reconstructed_means[index];
            }
            reference_fwht128(&mut values);
            for (index, value) in values.iter_mut().enumerate() {
                *value *= reference_seal_sign(index);
            }
            decoded[token] = values;
        }
        decoded
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn seal4_and_seal2_cache_seal_read_reset_and_reference_parity() {
        for format in [QsaKvFormat::Seal4, QsaKvFormat::Seal2] {
            let bits = if format == QsaKvFormat::Seal4 { 4 } else { 2 };
            let config = seal_config(format);
            let mut cache = QsaCache::new(&config).unwrap();
            assert_eq!(cache.kv_format(), format);
            let k_values = deterministic_values("seal_k", 176 * 128);
            let v_values = deterministic_values("seal_v", 176 * 128);
            // Append 0..159 first: no block is eligible yet (lag 32); token 128 sits
            // in the unsealed ring.
            cache
                .write_kv_rows(0, 160, &k_values[..160 * 128], &v_values[..160 * 128])
                .unwrap();
            cache.len = 160;
            match &cache.kv {
                KvStorage::Seal {
                    sealed_until,
                    blocks_k,
                    ..
                } => {
                    assert_eq!(*sealed_until, 128);
                    assert!(blocks_k[8].is_none());
                }
                _ => panic!("expected Seal storage"),
            }
            let ring_expected: Vec<f32> = k_values[128 * 128..129 * 128]
                .iter()
                .map(|&value| f16_to_f32(f32_to_f16_bits(value)))
                .collect();
            assert_eq!(cache.key(128).unwrap(), ring_expected);

            // Append 160..175: block 8 (tokens 128..143) becomes eligible and must be
            // sealed from the old ring because those tokens are not in this append chunk.
            cache
                .write_kv_rows(
                    160,
                    16,
                    &k_values[160 * 128..176 * 128],
                    &v_values[160 * 128..176 * 128],
                )
                .unwrap();
            cache.len = 176;
            match &cache.kv {
                KvStorage::Seal {
                    sealed_until,
                    blocks_k,
                    ..
                } => {
                    assert_eq!(*sealed_until, 144);
                    assert!(blocks_k[8].is_some());
                }
                _ => panic!("expected Seal storage"),
            }
            let mut original = [[0.0f32; 128]; 16];
            for sub in 0..16 {
                original[sub].copy_from_slice(&k_values[(128 + sub) * 128..(129 + sub) * 128]);
                for value in &mut original[sub] {
                    // The sealing pass reads these tokens from the old FP16 ring.
                    *value = f16_to_f32(f32_to_f16_bits(*value));
                }
            }
            let reference = reference_seal_roundtrip(bits, &original);
            for sub in 0..16 {
                let actual = cache.key(128 + sub).unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(&reference[sub]).enumerate()
                {
                    let difference = (actual - expected).abs();
                    assert!(
                        difference < 8e-4,
                        "{format:?} sealed token {sub} dim {index}: actual={actual} expected={expected} diff={difference}"
                    );
                }
            }
            let value_expected: Vec<f32> = v_values[0..128]
                .iter()
                .map(|&value| f16_to_f32(f32_to_f16_bits(value)))
                .collect();
            assert_eq!(cache.value(0).unwrap(), value_expected);

            cache.reset();
            assert!(cache.is_empty());
            assert_eq!(
                cache.key(0).unwrap_err(),
                QsaError::TokenOutOfBounds { token: 0, len: 0 }
            );
            match &cache.kv {
                KvStorage::Seal { sealed_until, .. } => assert_eq!(*sealed_until, 128),
                _ => panic!("expected Seal storage"),
            }

            // Rewrite the whole range in one append (input-source sealing) after reset.
            let reset_k = deterministic_values("seal_k_reset", 176 * 128);
            let reset_v = deterministic_values("seal_v_reset", 176 * 128);
            cache.write_kv_rows(0, 176, &reset_k, &reset_v).unwrap();
            cache.len = 176;
            for sub in 0..16 {
                original[sub].copy_from_slice(&reset_k[(128 + sub) * 128..(129 + sub) * 128]);
            }
            let reference = reference_seal_roundtrip(bits, &original);
            for sub in 0..16 {
                let actual = cache.key(128 + sub).unwrap();
                for (index, (&actual, &expected)) in actual.iter().zip(&reference[sub]).enumerate()
                {
                    let difference = (actual - expected).abs();
                    assert!(
                        difference < 8e-4,
                        "{format:?} reset sealed token {sub} dim {index}: actual={actual} expected={expected} diff={difference}"
                    );
                }
            }
        }
    }

    fn reference_seal_attention(
        config: &Qwen4QsaConfig,
        cache: &QsaCache,
        projections: &Qwen4QsaProjections,
        position: usize,
    ) -> Vec<f64> {
        let hd = config.head_dim;
        let eps = config.rms_eps;
        let norm = |values: &[f32]| -> Vec<f32> {
            let mean = values.iter().map(|&v| v * v).sum::<f32>() / values.len() as f32;
            let scale = 1.0f32 / (mean + eps).sqrt();
            values.iter().map(|&v| v * scale).collect()
        };
        let rope = |values: &mut [f32], pos: usize| {
            let half = config.rope_dim / 2;
            for index in 0..half {
                let exponent = (2 * index) as f64 / config.rope_dim as f64;
                let angle = pos as f64 / config.rope_theta.powf(exponent);
                let cos = angle.cos() as f32;
                let sin = angle.sin() as f32;
                let x1 = values[index];
                let x2 = values[index + half];
                values[index] = x1 * cos - x2 * sin;
                values[index + half] = x2 * cos + x1 * sin;
            }
        };
        let mut query = norm(&projections.q[..hd]);
        rope(&mut query, position);
        let gate_offset = hd;
        let selected: Vec<usize> = (0..=position).collect();
        let scale = 1.0f64 / (hd as f64).sqrt();
        let mut logits = Vec::with_capacity(selected.len());
        for &token in &selected {
            let key = cache.key(token).unwrap();
            let dot = query
                .iter()
                .zip(&key)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            logits.push(dot * scale);
        }
        let max = logits
            .iter()
            .fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
        let exp = logits
            .iter()
            .map(|value| (value - max).exp())
            .collect::<Vec<_>>();
        let sum = exp.iter().sum::<f64>();
        let mut result = vec![0.0f64; hd];
        for (index, &token) in selected.iter().enumerate() {
            let weight = exp[index] / sum;
            let value = cache.value(token).unwrap();
            for (slot, &v) in result.iter_mut().zip(&value) {
                *slot += weight * f64::from(v);
            }
        }
        for index in 0..hd {
            result[index] *= f64::from(sigmoid(projections.q[gate_offset + index]));
        }
        result
    }

    #[test]
    fn seal_attention_uses_sink_ring_and_sealed_kv_and_matches_reference() {
        for format in [QsaKvFormat::Seal4, QsaKvFormat::Seal2] {
            let config = seal_config(format);
            let qsa = Qwen4Qsa::new(config.clone()).unwrap();
            let mut cache = qsa.new_cache().unwrap();
            let cached_k = deterministic_values("seal_attn_k", 176 * 128);
            let cached_v = deterministic_values("seal_attn_v", 176 * 128);
            cache.write_kv_rows(0, 176, &cached_k, &cached_v).unwrap();
            cache.len = 176;
            cache.pooled_count = 44;
            let projections = Qwen4QsaProjections {
                tokens: 1,
                q: deterministic_values("seal_attn_q", config.n_heads * 2 * 128),
                k: deterministic_values("seal_attn_new_k", config.n_kv_heads * 128),
                v: deterministic_values("seal_attn_new_v", config.n_kv_heads * 128),
                indexer_qk: vec![0.0; (config.indexer_heads + 1) * config.indexer_dim],
            };
            let q_norm = zeros(128);
            let k_norm = zeros(128);
            let iq_norm = zeros(config.indexer_dim);
            let ik_norm = zeros(config.indexer_dim);
            let norms = Qwen4QsaNormWeights {
                q_norm: &q_norm,
                k_norm: &k_norm,
                indexer_q_norm: &iq_norm,
                indexer_k_norm: &ik_norm,
            };
            let actual = qsa
                .forward_projected(&norms, &projections, &mut cache)
                .unwrap();
            assert_eq!(cache.len(), 177);
            let expected = reference_seal_attention(&config, &cache, &projections, 176);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                let difference = (f64::from(*actual) - *expected).abs();
                assert!(
                    difference < 5e-4,
                    "{format:?} attention[{index}]: actual={actual} reference={expected} diff={difference}"
                );
            }
        }
    }

    #[test]
    fn mrope_sections_rotate_2d_3d_positions_and_match_text_standard_rope() {
        let base = Qwen4QsaConfig {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 6,
            rope_dim: 6,
            rope_theta: 10_000.0,
            rms_eps: 1.0e-5,
            indexer_heads: 1,
            indexer_dim: 6,
            compression_ratio: 4,
            indexer_top_k: 4,
            hidden_size: 4,
            max_context: 8,
            kv_format: QsaKvFormat::F32,
            position_mode: QsaPositionMode::MRope,
            mrope_sections: Some(vec![1, 1, 1]),
        };
        assert!(Qwen4Qsa::new(base.clone()).is_ok());
        let qsa = Qwen4Qsa::new(base.clone()).unwrap();
        let norms_owned = (
            vec![0.0f32; 6],
            vec![0.0f32; 6],
            vec![0.0f32; 6],
            vec![0.0f32; 6],
        );
        let norms = Qwen4QsaNormWeights {
            q_norm: &norms_owned.0,
            k_norm: &norms_owned.1,
            indexer_q_norm: &norms_owned.2,
            indexer_k_norm: &norms_owned.3,
        };
        let projections = Qwen4QsaProjections {
            tokens: 2,
            q: (0..24).map(|i| 0.03 * i as f32 - 0.31).collect(),
            k: (0..12).map(|i| 0.07 * i as f32 - 0.37).collect(),
            v: (0..12).map(|i| 0.11 * i as f32 - 0.53).collect(),
            indexer_qk: (0..24).map(|i| 0.05 * i as f32 - 0.41).collect(),
        };

        // Independent f64 reference: RMSNorm(1+w=1) then section-wise half-split
        // rotation, where pair 0 uses temporal, pair 1 height, pair 2 width.
        let reference_key = |token: usize, position: Qwen4Position3D| -> Vec<f64> {
            let raw = &projections.k[token * 6..(token + 1) * 6];
            let mean_square = raw.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / 6.0;
            let scale = 1.0 / (mean_square + f64::from(base.rms_eps)).sqrt();
            let mut key: Vec<f64> = raw.iter().map(|v| f64::from(*v) * scale).collect();
            for pair in 0..3 {
                let stream = match pair {
                    0 => position.temporal,
                    1 => position.height,
                    _ => position.width,
                };
                let angle = stream as f64
                    / base
                        .rope_theta
                        .powf((2 * pair) as f64 / base.rope_dim as f64);
                let (sin, cos) = (angle.sin(), angle.cos());
                let (x1, x2) = (key[pair], key[pair + 3]);
                key[pair] = x1 * cos - x2 * sin;
                key[pair + 3] = x2 * cos + x1 * sin;
            }
            key
        };

        let three_d = [Qwen4Position3D::new(1, 2, 3), Qwen4Position3D::new(4, 5, 6)];
        let mut cache_3d = qsa.new_cache().unwrap();
        qsa.forward_projected_at(&norms, &projections, &three_d, &mut cache_3d)
            .unwrap();
        assert_eq!(cache_3d.position_at(0), Some(three_d[0]));
        assert_eq!(cache_3d.position_at(1), Some(three_d[1]));
        assert_eq!(cache_3d.positions(), &three_d);
        for (token, &position) in three_d.iter().enumerate() {
            let actual = cache_3d.key(token).unwrap();
            let expected = reference_key(token, position);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (f64::from(*actual) - *expected).abs() < 5e-4,
                    "3D key[{token}][{index}]: {actual} vs {expected}"
                );
            }
        }

        // 2D image-style positions still carry a temporal stream (t may be 0/1)
        // and differ from text when height/width differ.
        let two_d = [Qwen4Position3D::new(2, 2, 7), Qwen4Position3D::new(3, 3, 8)];
        let mut cache_2d = qsa.new_cache().unwrap();
        qsa.forward_projected_at(&norms, &projections, &two_d, &mut cache_2d)
            .unwrap();
        for (token, &position) in two_d.iter().enumerate() {
            let actual = cache_2d.key(token).unwrap();
            let expected = reference_key(token, position);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (f64::from(*actual) - *expected).abs() < 5e-4,
                    "2D key[{token}][{index}]: {actual} vs {expected}"
                );
            }
        }
        let mut text_reference = Qwen4QsaConfig {
            position_mode: QsaPositionMode::Text,
            mrope_sections: None,
            ..base.clone()
        };
        text_reference.position_mode = QsaPositionMode::Text;
        let text_qsa = Qwen4Qsa::new(text_reference).unwrap();
        let text_positions = [Qwen4Position3D::text(0), Qwen4Position3D::text(1)];
        let mut text_cache = text_qsa.new_cache().unwrap();
        text_qsa
            .forward_projected_at(&norms, &projections, &text_positions, &mut text_cache)
            .unwrap();
        let mut mrope_text_cache = qsa.new_cache().unwrap();
        qsa.forward_projected_at(&norms, &projections, &text_positions, &mut mrope_text_cache)
            .unwrap();
        for token in 0..2 {
            let standard = text_cache.key(token).unwrap();
            let mrope_text = mrope_text_cache.key(token).unwrap();
            for (index, (standard, mrope_text)) in standard.iter().zip(&mrope_text).enumerate() {
                assert!(
                    (f64::from(*standard) - f64::from(*mrope_text)).abs() < 1e-6,
                    "text equivalence key[{token}][{index}]: {standard} vs {mrope_text}"
                );
            }
        }

        // Typed malformed-section / unsupported-position errors.
        let mut bad = base.clone();
        bad.mrope_sections = Some(vec![2, 2, 2]);
        assert!(matches!(
            Qwen4Qsa::new(bad),
            Err(QsaError::UnsupportedVariant {
                feature: "mrope_sections",
                ..
            })
        ));
        let mut bad = base.clone();
        bad.mrope_sections = Some(vec![1, 1, 1, 1]);
        assert!(matches!(
            Qwen4Qsa::new(bad),
            Err(QsaError::UnsupportedVariant {
                feature: "mrope_sections",
                ..
            })
        ));
        assert!(matches!(
            text_qsa.forward_projected_at(&norms, &projections, &three_d, &mut text_cache),
            Err(QsaError::UnsupportedVariant {
                feature: "position_mode",
                ..
            })
        ));
        assert!(matches!(
            qsa.forward_projected_at(
                &norms,
                &projections,
                &three_d[..1],
                &mut qsa.new_cache().unwrap()
            ),
            Err(QsaError::ShapeMismatch { .. })
        ));
    }

    fn metal_fixture_values(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut state = seed;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            values.push((unit * 2.0 - 1.0) * scale);
        }
        values
    }

    fn assert_metal_close(
        actual: &[f32],
        expected: &[f32],
        atol: f32,
        rtol: f32,
        label: &str,
    ) -> f32 {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut worst = 0.0f32;
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            let tolerance = atol + rtol * expected.abs();
            assert!(
                diff <= tolerance,
                "{label}[{index}]: actual={actual} expected={expected} diff={diff:e} tolerance={tolerance:e}"
            );
            worst = worst.max(diff);
        }
        worst
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qsa_metal_projection_and_attention_match_cpu_and_toggle() {
        use crate::metal_backend::{metal_acceleration, set_metal_acceleration, MetalAcceleration};
        use crate::metal_qwen::{
            qsa_metal_attention_dispatches, qsa_metal_projection_dispatches,
            reset_qsa_metal_counters,
        };

        let fixtures = [
            (
                "F32",
                Qwen4QsaConfig {
                    n_heads: 8,
                    n_kv_heads: 2,
                    head_dim: 16,
                    rope_dim: 8,
                    rope_theta: 10_000.0,
                    rms_eps: 1.0e-5,
                    indexer_heads: 4,
                    indexer_dim: 16,
                    compression_ratio: 4,
                    indexer_top_k: 256,
                    hidden_size: 64,
                    max_context: 260,
                    kv_format: QsaKvFormat::F32,
                    position_mode: QsaPositionMode::Text,
                    mrope_sections: None,
                },
                260usize,
            ),
            (
                "Q4",
                Qwen4QsaConfig {
                    n_heads: 8,
                    n_kv_heads: 2,
                    head_dim: 256,
                    rope_dim: 16,
                    rope_theta: 10_000.0,
                    rms_eps: 1.0e-5,
                    indexer_heads: 4,
                    indexer_dim: 64,
                    compression_ratio: 4,
                    indexer_top_k: 16,
                    hidden_size: 32,
                    max_context: 20,
                    kv_format: QsaKvFormat::Q4,
                    position_mode: QsaPositionMode::Text,
                    mrope_sections: None,
                },
                20usize,
            ),
        ];

        for (fixture_index, (label, config, tokens)) in fixtures.into_iter().enumerate() {
            let q_out = config.n_heads * 2 * config.head_dim;
            let kv_out = config.n_kv_heads * config.head_dim;
            let indexer_out = (config.indexer_heads + 1) * config.indexer_dim;
            let hidden = config.hidden_size;
            let seed = 0x5a00 + fixture_index as u64 * 0x100;
            let q_proj = metal_fixture_values(seed + 1, q_out * hidden, 0.08);
            let k_proj = metal_fixture_values(seed + 2, kv_out * hidden, 0.08);
            let v_proj = metal_fixture_values(seed + 3, kv_out * hidden, 0.08);
            let indexer_qk_proj = metal_fixture_values(seed + 4, indexer_out * hidden, 0.08);
            let q_norm = metal_fixture_values(seed + 5, config.head_dim, 0.05);
            let k_norm = metal_fixture_values(seed + 6, config.head_dim, 0.05);
            let indexer_q_norm = metal_fixture_values(seed + 7, config.indexer_dim, 0.05);
            let indexer_k_norm = metal_fixture_values(seed + 8, config.indexer_dim, 0.05);
            let hidden_states = metal_fixture_values(seed + 9, tokens * hidden, 0.5);
            let weights = Qwen4QsaWeights {
                projections: Qwen4QsaProjectionWeights {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj: &v_proj,
                    indexer_qk_proj: &indexer_qk_proj,
                },
                norms: Qwen4QsaNormWeights {
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    indexer_q_norm: &indexer_q_norm,
                    indexer_k_norm: &indexer_k_norm,
                },
            };
            let qsa = Qwen4Qsa::new(config).unwrap();

            set_metal_acceleration(MetalAcceleration::CpuOnly);
            reset_qsa_metal_counters();
            let mut cpu_cache = qsa.new_cache().unwrap();
            let expected = qsa
                .forward(&weights, &hidden_states, tokens, &mut cpu_cache)
                .unwrap_or_else(|error| panic!("{label}: CPU QSA forward failed: {error}"));
            assert_eq!(cpu_cache.len(), tokens);
            assert_eq!(qsa_metal_projection_dispatches(), 0);
            assert_eq!(qsa_metal_attention_dispatches(), 0);

            set_metal_acceleration(MetalAcceleration::Auto);
            assert_eq!(
                metal_acceleration(),
                MetalAcceleration::Auto,
                "unset BITINF_METAL for this Metal evidence test"
            );
            reset_qsa_metal_counters();
            let mut metal_cache = qsa.new_cache().unwrap();
            let actual = qsa
                .forward(&weights, &hidden_states, tokens, &mut metal_cache)
                .unwrap_or_else(|error| panic!("{label}: Metal QSA forward failed: {error}"));
            let projections = qsa_metal_projection_dispatches();
            let attentions = qsa_metal_attention_dispatches();
            assert!(
                projections >= 1,
                "{label}: expected Metal projection dispatch, got {projections}"
            );
            assert!(
                attentions >= 1,
                "{label}: expected Metal attention dispatch, got {attentions}"
            );
            assert_eq!(metal_cache.len(), tokens);
            assert_eq!(metal_cache.positions(), cpu_cache.positions());
            let max_diff = assert_metal_close(
                &actual,
                &expected,
                1.0e-3,
                1.0e-3,
                &format!("{label} QSA Metal vs CPU"),
            );
            println!(
                "qsa metal fixture={label} tokens={tokens} projection_dispatches={projections} attention_dispatches={attentions} max_abs_diff={max_diff:e}"
            );
        }
        set_metal_acceleration(MetalAcceleration::Auto);
    }
}
