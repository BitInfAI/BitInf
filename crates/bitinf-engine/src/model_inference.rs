//! End-to-end model inference over a loaded GGUF model: tokenizer prompt
//! input, dense or Mixture-of-Experts transformer forward with a real KV
//! cache, sampling through [`crate::sampler::Sampler`], and stop-token /
//! stop-string handling with incremental detokenization and streaming
//! callbacks.
//!
//! # Composition
//!
//! * model loading and tensor access: [`crate::model::Model`] /
//!   [`crate::model::ModelConfig`] (`Model::open`), including the GGUF metadata
//!   (`ModelArchitecture`) that drives the forward configuration;
//! * dense model forward and KV cache: [`crate::model_forward::ModelForward`]
//!   (which builds on the [`crate::forward`] `Linear`, `RmsNorm`, `GatedFfn`,
//!   `Attention`, `KvCache` and `Rope` kernels);
//! * MoE/Qwen4 model forward and KV cache: [`crate::qwen4_forward::MoeForward`]
//!   (routed/shared experts, softmax top-k routing, standard GGUF expert
//!   stacks; its `recognize_model` profile decides whether a Qwen4 checkpoint
//!   is a supported standard layout or a rejected hybrid);
//! * sampling and text-level stops: [`crate::sampler`] (`Sampler`,
//!   `SamplerConfig`, `StopStringMatcher`);
//! * prompt encoding: [`bitinf_control::tokenizer::Tokenizer`] (when the caller
//!   uses [`ModelInferenceEngine::generate_from_text`]).
//!
//! [`ModelInferenceEngine`] wraps either `ModelForward` or `MoeForward`
//! (dispatching on `general.architecture`) for the generation loop and also
//! implements [`crate::inference::TokenForwardModel`], so it can be wrapped in
//! the generic [`crate::inference::InferenceEngine`] immediate-mode
//! orchestrator as well as used through its richer model-level generation
//! API.
//!
//! # Supported layouts and unported features
//!
//! Dense models (`llama`, `qwen`, `qwen2`, `qwen3`) are delegated to
//! [`crate::model_forward::ModelForward`]: `token_embd.weight`, per-block
//! `attn_norm`, `attn_q`/`attn_k`/`attn_v`/`attn_output` (optional biases),
//! `ffn_norm`, gated SwiGLU `ffn_gate`/`ffn_up`/`ffn_down` (or a plain SiLU
//! `ffn_up`/`ffn_down` MLP), optional Qwen3 q/k per-head RMSNorm weights,
//! `output_norm.weight` and an optional `output.weight` (tied when absent).
//!
//! Mixture-of-Experts models (`qwen3moe`, `qwen4exp`, and the other
//! architectures in [`MOE_SUPPORTED_ARCHITECTURES`]) are delegated to
//! [`crate::qwen4_forward::MoeForward`]: the same attention tensors plus
//! `ffn_gate_inp.weight` (router), stacked `ffn_gate_exps`/`ffn_up_exps`/
//! `ffn_down_exps.weight`, optional shared-expert tensors and optional
//! native-container routed experts when the corresponding `qwen4exp` metadata
//! field is present. Routing
//! follows `MoeForward`'s documented softmax top-k semantics. The standard
//! `qwen4exp` layout uses `MoeForward`. A hybrid `qwen4exp` checkpoint rejected
//! by `MoeForward` (hyper-connections, GDN/recurrent layers, PLE) is dispatched
//! to [`crate::qwen4_engine::Qwen4Engine`] when that engine can load it
//! (standard GGUF experts, hyper-connections, GDN/full-attention mix, optional
//! PLE with an in-file table). Features still rejected by `Qwen4Engine` (QSA
//! compressed/indexed attention, M-RoPE, `dense_rot=1`, MTP heads, missing PLE
//! table) surface as [`ModelInferenceError::Qwen4`]; `Qwen4Engine`'s own docs
//! list its exact coverage. `crate::qwen4_engine` landed during this task and
//! is integrated at dispatch; its own tests cover full hybrid forward math.
//!
//! RMSNorm/GQA/half-split RoPE/per-layer KV caches and weight dequantization
//! (any dtype supported by `crate::tensors`, scalar F32 compute) are shared
//! with the underlying adapters. Unported features outside both adapters are
//! reported as typed errors: MTP/next-N heads, hybrid or sliding-window
//! attention, logit soft-capping, non-default RoPE scaling, embedding scaling
//! or attention gating, multimodal/vision projectors, sigmoid expert gating,
//! more than one shared expert, and architectures beyond their lists. This
//! slice also does not render chat templates (the serve crate owns the request
//! adapter and chat template; pass a rendered prompt or raw text to tokenize),
//! run GPU/fused quantized kernels, batch or parallelize sequences,
//! evict/quantize KV caches, do speculative/draft decoding, or load
//! LoRA/adapter weights.
//!
//! # Text and stop semantics
//!
//! Generation feeds prompt token ids through the model one at a time (prefill),
//! then samples a token, detokenizes it with the caller's detokenizer
//! callback, runs the text through [`StopStringMatcher`], emits the safe text
//! delta through the streaming callback, and feeds the token back for the next
//! logits. The callback receives `(token_id, safe_text_delta)`; held-back text
//! that may begin a stop string is not emitted until it is resolved. A stop
//! token (from `stop_token_ids`) is not emitted and not counted in
//! `generated_token_ids`; a stop string match ends generation with the tokens
//! that produced it already counted, while only the text before the match is
//! emitted. On `MaxNew`, `ContextLength` or `Cancelled` any text still held
//! back by the stop matcher is appended to the returned `text` (callbacks do
//! not receive that final flush, since it has no new token id).
//!
//! Cancellation is cooperative: a [`CancelFlag`] is checked between tokens and
//! a callback returning `false` cancels after the just-delivered token, which
//! remains in `generated_token_ids` and `text`. Detokenizer errors,
//! sampling/forward errors and invalid parameters return typed
//! [`ModelInferenceError`] values; the engine resets its KV cache on the next
//! generation call (and after a failed forward).

use std::fmt;
use std::path::{Path, PathBuf};

use bitinf_control::tokenizer::{Tokenizer, TokenizerError};

use crate::forward::ForwardError;
use crate::inference::{CancelFlag, InferenceError, TokenForwardModel};
use crate::model::{Model, ModelConfig, ModelError};
use crate::model_forward::{ModelForward, ModelForwardError};
use crate::qwen4_engine::{Qwen4Engine, Qwen4EngineConfig};
use crate::qwen4_forward::{MoeForward, MoeForwardConfig, Qwen4ForwardError};
use crate::sampler::{SampleOutcome, Sampler, SamplerConfig, SamplerError, StopStringMatcher};
use crate::tensors::TensorError;

/// Architecture identifiers accepted by the dense forward adapter.
pub use crate::model_forward::SUPPORTED_ARCHITECTURES;
/// Architecture identifiers accepted by the MoE forward adapter.
pub use crate::qwen4_forward::SUPPORTED_ARCHITECTURES as MOE_SUPPORTED_ARCHITECTURES;

/// Errors from loading a model, tokenizer/request input, forward execution,
/// sampling or detokenization.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelInferenceError {
    /// The GGUF model could not be opened or a tensor was missing.
    Model(ModelError),
    /// The tokenizer failed to encode prompt text.
    Tokenizer(TokenizerError),
    /// A forward primitive failed (shape, cache, non-finite values, ...).
    Forward(ForwardError),
    /// The dense model forward adapter rejected or failed the model/token.
    ModelForward(ModelForwardError),
    /// The MoE forward adapter rejected or failed the model/token.
    MoeForward(Qwen4ForwardError),
    /// The hybrid Qwen4 trunk engine rejected or failed the model/token.
    Qwen4(Qwen4ForwardError),
    /// Sampling configuration or logits were invalid.
    Sampler(SamplerError),
    /// A tensor payload could not be dequantized or read.
    Tensor(TensorError),
    /// Model metadata or tensor shapes are not supported by this slice.
    InvalidConfig(String),
    /// A pack directory could not be used by the pack-backed engine path.
    Pack(String),
    /// No prompt token ids were supplied.
    EmptyPrompt,
    /// `max_new_tokens` was zero.
    InvalidMaxNewTokens,
    /// A prompt token id is outside the vocabulary.
    InvalidTokenId { token_id: u32, vocab_size: usize },
    /// The prompt does not fit the effective context limit.
    PromptTooLong {
        prompt_tokens: usize,
        max_context: usize,
    },
    /// A forward call would exceed the model's KV-cache context.
    ContextFull {
        position: usize,
        context_length: usize,
    },
    /// The caller's detokenizer failed for a generated token id.
    Detokenization { token_id: u32, message: String },
}

impl fmt::Display for ModelInferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(f, "model loading failed: {error}"),
            Self::Tokenizer(error) => write!(f, "tokenizer failed: {error}"),
            Self::Forward(error) => write!(f, "model forward failed: {error}"),
            Self::ModelForward(error) => write!(f, "dense model forward failed: {error}"),
            Self::MoeForward(error) => write!(f, "MoE model forward failed: {error}"),
            Self::Qwen4(error) => write!(f, "Qwen4 hybrid engine failed: {error}"),
            Self::Sampler(error) => write!(f, "sampling failed: {error}"),
            Self::Tensor(error) => write!(f, "tensor decode failed: {error}"),
            Self::InvalidConfig(message) => {
                write!(f, "unsupported or invalid model configuration: {message}")
            }
            Self::Pack(message) => write!(f, "pack model failed: {message}"),
            Self::EmptyPrompt => write!(f, "the prompt must contain at least one token"),
            Self::InvalidMaxNewTokens => write!(f, "max_new_tokens must be at least 1"),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token id {token_id} is outside the vocabulary of {vocab_size} tokens"
            ),
            Self::PromptTooLong {
                prompt_tokens,
                max_context,
            } => write!(
                f,
                "the prompt has {prompt_tokens} tokens, longer than the context limit {max_context}"
            ),
            Self::ContextFull {
                position,
                context_length,
            } => write!(
                f,
                "the KV cache is full at position {position} (context length {context_length})"
            ),
            Self::Detokenization { token_id, message } => {
                write!(f, "detokenizer failed for token id {token_id}: {message}")
            }
        }
    }
}

impl std::error::Error for ModelInferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            Self::Tokenizer(error) => Some(error),
            Self::Forward(error) => Some(error),
            Self::ModelForward(error) => Some(error),
            Self::MoeForward(error) => Some(error),
            Self::Qwen4(error) => Some(error),
            Self::Sampler(error) => Some(error),
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ModelError> for ModelInferenceError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<TokenizerError> for ModelInferenceError {
    fn from(error: TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

impl From<ForwardError> for ModelInferenceError {
    fn from(error: ForwardError) -> Self {
        Self::Forward(error)
    }
}

impl From<ModelForwardError> for ModelInferenceError {
    fn from(error: ModelForwardError) -> Self {
        Self::ModelForward(error)
    }
}

impl From<Qwen4ForwardError> for ModelInferenceError {
    fn from(error: Qwen4ForwardError) -> Self {
        Self::MoeForward(error)
    }
}

impl From<SamplerError> for ModelInferenceError {
    fn from(error: SamplerError) -> Self {
        Self::Sampler(error)
    }
}

impl From<TensorError> for ModelInferenceError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl ModelInferenceError {
    /// Convert into the generic [`InferenceError`] used by
    /// [`crate::inference::TokenForwardModel`], preserving prompt/token/config
    /// variants and wrapping richer backend errors in
    /// [`InferenceError::Backend`].
    pub fn into_inference_error(self) -> InferenceError {
        match self {
            Self::Tensor(error) => InferenceError::Tensor(error),
            Self::InvalidConfig(message) => InferenceError::InvalidConfig(message),
            Self::EmptyPrompt => InferenceError::EmptyPrompt,
            Self::InvalidMaxNewTokens => InferenceError::InvalidMaxNewTokens,
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => InferenceError::InvalidTokenId {
                token_id,
                vocab_size,
            },
            Self::PromptTooLong {
                prompt_tokens,
                max_context,
            } => InferenceError::PromptTooLong {
                prompt_tokens,
                context_length: max_context,
            },
            Self::ContextFull {
                position,
                context_length,
            } => InferenceError::ContextFull {
                position,
                context_length,
            },
            other => InferenceError::Backend(other.to_string()),
        }
    }
}

/// Which forward backend serves a loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelBackendKind {
    /// Dense transformer forward (`ModelForward`): llama/qwen families.
    Dense,
    /// Mixture-of-experts forward (`MoeForward`): qwen2moe/qwen3moe/qwen4exp
    /// and other standard MoE layouts recognized by `qwen4_forward`.
    Moe,
    /// Hybrid Qwen4 trunk (`Qwen4Engine`): hyper-connections, GDN/attention
    /// layers, optional PLE and routed/shared experts.
    Qwen4,
}

/// Resolved, validated configuration extracted from GGUF architecture metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRuntimeConfig {
    /// The GGUF `general.architecture` string (for example `llama`).
    pub architecture: String,
    /// Dense or MoE forward backend selected by the architecture.
    pub backend: ModelBackendKind,
    pub vocab_size: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub rms_eps: f32,
    pub rope_dim: usize,
    pub rope_base: f32,
    /// Routed expert count for MoE models; `None` for dense models.
    pub routed_expert_count: Option<usize>,
    /// Experts selected per token for MoE models; `None` for dense models.
    pub experts_per_token: Option<usize>,
    /// Routed expert hidden width for MoE models; `None` for dense models.
    pub expert_intermediate_size: Option<usize>,
    /// Shared expert hidden width when present; `None` for dense/no shared expert.
    pub shared_expert_intermediate_size: Option<usize>,
}

impl ModelRuntimeConfig {
    fn from_forward_config(config: &crate::model_forward::ModelForwardConfig) -> Self {
        Self {
            architecture: config.architecture.clone(),
            backend: ModelBackendKind::Dense,
            vocab_size: config.vocab_size,
            context_length: config.context_length,
            d_model: config.hidden_size,
            n_layers: config.num_layers,
            n_heads: config.num_heads,
            n_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            ffn_dim: config.intermediate_size,
            rms_eps: config.rms_eps,
            rope_dim: config.rope_dim,
            rope_base: config.rope_base,
            routed_expert_count: None,
            experts_per_token: None,
            expert_intermediate_size: None,
            shared_expert_intermediate_size: None,
        }
    }

    fn from_moe_config(config: &MoeForwardConfig) -> Self {
        Self {
            architecture: config.architecture.clone(),
            backend: ModelBackendKind::Moe,
            vocab_size: config.vocab_size,
            context_length: config.context_length,
            d_model: config.hidden_size,
            n_layers: config.num_layers,
            n_heads: config.num_heads,
            n_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            ffn_dim: config.expert_intermediate_size,
            rms_eps: config.rms_eps,
            rope_dim: config.rope_dim,
            rope_base: config.rope_base,
            routed_expert_count: Some(config.routed_expert_count),
            experts_per_token: Some(config.experts_per_token),
            expert_intermediate_size: Some(config.expert_intermediate_size),
            shared_expert_intermediate_size: config.shared_expert_intermediate_size,
        }
    }

    fn from_qwen4_config(config: &Qwen4EngineConfig) -> Self {
        Self {
            architecture: config.architecture.clone(),
            backend: ModelBackendKind::Qwen4,
            vocab_size: config.vocab_size,
            context_length: config.context_length,
            d_model: config.hidden_size,
            n_layers: config.num_layers,
            n_heads: config.num_heads,
            n_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            ffn_dim: config.expert_intermediate_size,
            rms_eps: config.rms_eps,
            rope_dim: config.rope_dim,
            rope_base: config.rope_base,
            routed_expert_count: Some(config.routed_expert_count),
            experts_per_token: Some(config.experts_per_token),
            expert_intermediate_size: Some(config.expert_intermediate_size),
            shared_expert_intermediate_size: config.shared_expert_intermediate_size,
        }
    }
}

/// Generation parameters for [`ModelInferenceEngine`].
#[derive(Debug, Clone)]
pub struct ModelGenerateParams {
    /// Maximum number of new tokens (must be at least 1).
    pub max_new_tokens: usize,
    /// Token ids that end generation without being emitted.
    pub stop_token_ids: Vec<u32>,
    /// Text stop strings handled by [`StopStringMatcher`]; empty strings are
    /// dropped by the matcher. An empty list disables text stops.
    pub stop_strings: Vec<String>,
    /// Sampling configuration passed to [`Sampler::new`].
    /// `stop_token_ids` from this struct is the authoritative stop-token list;
    /// any `sampling.stop_token_ids` value is replaced with it.
    pub sampling: SamplerConfig,
    /// Optional cooperative cancellation flag.
    pub cancel: Option<CancelFlag>,
    /// Optional cap on prompt + generated positions. `None` uses the model's
    /// context length; `Some(limit)` uses `min(limit, model context)`.
    pub max_context_tokens: Option<usize>,
}

impl Default for ModelGenerateParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            sampling: SamplerConfig::default(),
            cancel: None,
            max_context_tokens: None,
        }
    }
}

/// Why model-level generation stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelFinishReason {
    /// A sampled token matched stop_token_ids; the token was not emitted.
    StopToken { token_id: u32 },
    /// The detokenized text matched a stop string.
    StopString { matched: String },
    /// `max_new_tokens` tokens were emitted.
    MaxNew,
    /// Prompt + generated tokens reached the effective context limit.
    ContextLength,
    /// Cancellation was requested before or during generation.
    Cancelled,
}

/// Result of model-level generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelGenerateOutput {
    /// Generated token ids in emission order (a stop token is excluded; the
    /// tokens that formed a stop string are included).
    pub generated_token_ids: Vec<u32>,
    /// Text emitted before any stop string, plus any stop-matcher flush on a
    /// non-stop-string finish.
    pub text: String,
    pub finish_reason: ModelFinishReason,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// File name of the dense packed payload.
pub const PACK_DENSE_FILE: &str = "dense.bin";
/// File name of the native expert table.
pub const PACK_NATIVE_EXPERTS_FILE: &str = "native_experts.txt";
/// File name of the packed tensor index.
pub const PACK_INDEX_FILE: &str = "index.txt";

/// Whether `path` looks like a pack directory with a dense payload and either a
/// native expert table or a packed tensor index.
pub fn is_pack_directory(path: &Path) -> bool {
    path.is_dir()
        && path.join(PACK_DENSE_FILE).is_file()
        && (path.join(PACK_NATIVE_EXPERTS_FILE).is_file() || path.join(PACK_INDEX_FILE).is_file())
}

/// Resolve the pack directory for a local model path.
///
/// An explicit directory is validated and used as-is. Without one, a model at
/// `.../models/<NAME>/<shard>.gguf` is matched against
/// `<ancestor>/packs/<lowercase-name>` for the model directory name and file
/// stem, nearest ancestor first; a model already inside a pack directory also
/// matches. `None` means the caller should use the ordinary GGUF path.
pub fn resolve_pack_directory(
    model_path: impl AsRef<Path>,
    explicit: Option<&Path>,
) -> Result<Option<PathBuf>, ModelInferenceError> {
    if let Some(directory) = explicit {
        if !directory.is_dir() {
            return Err(ModelInferenceError::Pack(format!(
                "explicit pack directory {} does not exist or is not a directory",
                directory.display()
            )));
        }
        if !is_pack_directory(directory) {
            return Err(ModelInferenceError::Pack(format!(
                "explicit pack directory {} lacks {PACK_DENSE_FILE} and a {PACK_NATIVE_EXPERTS_FILE} or {PACK_INDEX_FILE} table",
                directory.display()
            )));
        }
        return Ok(Some(directory.to_path_buf()));
    }

    let model_path = model_path.as_ref();
    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    if is_pack_directory(parent) {
        return Ok(Some(parent.to_path_buf()));
    }
    let mut names = Vec::new();
    if let Some(name) = parent.file_name().and_then(|name| name.to_str()) {
        names.push(name.to_ascii_lowercase());
    }
    if let Some(stem) = model_path.file_stem().and_then(|stem| stem.to_str()) {
        let lower = stem.to_ascii_lowercase();
        if !names.contains(&lower) {
            names.push(lower);
        }
    }
    for ancestor in parent.ancestors().take(6) {
        for name in &names {
            let candidate = ancestor.join("packs").join(name);
            if is_pack_directory(&candidate) {
                return Ok(Some(candidate));
            }
        }
    }
    Ok(None)
}

/// End-to-end CPU inference engine over a loaded GGUF model.
///
/// Wraps [`crate::model_forward::ModelForward`] for the dense transformer
/// forward and per-layer KV caches, and adds prompt tokenization, sampling,
/// stop-token/stop-string handling, cancellation and streaming callbacks.
/// Construct with [`ModelInferenceEngine::load`] or
/// [`ModelInferenceEngine::from_model`]; each generation call resets the cache.
#[derive(Debug)]
enum ForwardBackend {
    Dense(Box<ModelForward>),
    Moe(Box<MoeForward>),
    Qwen4(Box<Qwen4Engine>),
}

#[derive(Debug)]
pub struct ModelInferenceEngine {
    backend: ForwardBackend,
    config: ModelRuntimeConfig,
}

impl ModelInferenceEngine {
    /// Open a GGUF model from `path` and dispatch it to the dense
    /// [`ModelForward`] or the MoE [`MoeForward`] backend according to its
    /// `general.architecture`.
    ///
    /// Supported MoE architectures (`qwen3moe`, `qwen4exp`, ...) first try
    /// `MoeForward`; a hybrid `qwen4exp` checkpoint it rejects is dispatched to
    /// [`Qwen4Engine`] and its typed [`ModelInferenceError::Qwen4`] errors.
    pub fn load(path: impl Into<PathBuf>) -> Result<Self, ModelInferenceError> {
        let model_path = path.into();
        Self::load_with_pack(&model_path, None)
    }

    /// Open a model, dispatching to the pack-backed engine when a pack
    /// directory is supplied or auto-detected for `model_path`.
    ///
    /// Explicit pack directories are validated before loading. Without one,
    /// `.../models/<NAME>/<shard>.gguf` is matched against
    /// `<ancestor>/packs/<lowercase-name>` (see [`resolve_pack_directory`]).
    /// With no pack, the ordinary GGUF dense/MoE/Qwen4 dispatch is unchanged.
    pub fn load_with_pack(
        model_path: impl AsRef<Path>,
        pack_dir: Option<&Path>,
    ) -> Result<Self, ModelInferenceError> {
        let model_path = model_path.as_ref();
        if let Some(pack) = resolve_pack_directory(model_path, pack_dir)? {
            return Self::load_pack(model_path, &pack);
        }
        let config = ModelConfig::from_env(model_path.to_path_buf())?;
        let model = Model::open(config)?;
        Self::from_model(&model)
    }

    /// Load a pack-backed model directory through the Qwen4 engine's positional
    /// pack path: the GGUF supplies metadata and external rows, while dense and
    /// expert payloads are read lazily from the pack directory.
    fn load_pack(model_path: &Path, pack_dir: &Path) -> Result<Self, ModelInferenceError> {
        let engine =
            Qwen4Engine::open_packed(pack_dir, model_path).map_err(ModelInferenceError::Qwen4)?;
        let config = ModelRuntimeConfig::from_qwen4_config(engine.config());
        Ok(Self {
            backend: ForwardBackend::Qwen4(Box::new(engine)),
            config,
        })
    }

    /// Build the generation engine from an already loaded [`Model`].
    ///
    /// Architecture dispatch: `qwen4_forward::SUPPORTED_ARCHITECTURES` select
    /// [`MoeForward::from_model`]; every other model is handed to
    /// [`ModelForward::from_model`], which reports its typed unsupported
    /// architecture/shape errors.
    pub fn from_model(model: &Model) -> Result<Self, ModelInferenceError> {
        let architecture = model.architecture().architecture.clone();
        if crate::qwen4_forward::SUPPORTED_ARCHITECTURES.contains(&architecture.as_str()) {
            match MoeForward::from_model(model) {
                Ok(forward) => {
                    let config = ModelRuntimeConfig::from_moe_config(forward.config());
                    return Ok(Self {
                        backend: ForwardBackend::Moe(Box::new(forward)),
                        config,
                    });
                }
                Err(moe_error) => {
                    // A `qwen4exp` checkpoint with hybrid features rejected by
                    // the standard MoE adapter belongs to Qwen4Engine when that
                    // engine can load it; report the Qwen4 engine's typed error
                    // otherwise (its unsupported QSA/M-RoPE/dense_rot rules and
                    // missing metadata are more specific for hybrid models).
                    if architecture == "qwen4exp" {
                        let engine =
                            Qwen4Engine::from_model(model).map_err(ModelInferenceError::Qwen4)?;
                        let config = ModelRuntimeConfig::from_qwen4_config(engine.config());
                        return Ok(Self {
                            backend: ForwardBackend::Qwen4(Box::new(engine)),
                            config,
                        });
                    }
                    return Err(ModelInferenceError::MoeForward(moe_error));
                }
            }
        }
        let forward = ModelForward::from_model(model)?;
        let config = ModelRuntimeConfig::from_forward_config(forward.config());
        Ok(Self {
            backend: ForwardBackend::Dense(Box::new(forward)),
            config,
        })
    }

    /// The resolved model configuration.
    pub fn config(&self) -> &ModelRuntimeConfig {
        &self.config
    }

    /// Which forward backend is active.
    pub fn backend_kind(&self) -> ModelBackendKind {
        self.config.backend
    }

    /// The dense forward adapter, when this is a dense model.
    pub fn dense_forward(&self) -> Option<&ModelForward> {
        match &self.backend {
            ForwardBackend::Dense(forward) => Some(forward.as_ref()),
            ForwardBackend::Moe(_) | ForwardBackend::Qwen4(_) => None,
        }
    }

    /// The MoE forward adapter, when this is a standard MoE model.
    pub fn moe_forward(&self) -> Option<&MoeForward> {
        match &self.backend {
            ForwardBackend::Moe(forward) => Some(forward.as_ref()),
            ForwardBackend::Dense(_) | ForwardBackend::Qwen4(_) => None,
        }
    }

    /// The hybrid Qwen4 engine, when this is a hybrid `qwen4exp` model.
    pub fn qwen4_engine(&self) -> Option<&Qwen4Engine> {
        match &self.backend {
            ForwardBackend::Qwen4(engine) => Some(engine.as_ref()),
            ForwardBackend::Dense(_) | ForwardBackend::Moe(_) => None,
        }
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        match &self.backend {
            ForwardBackend::Dense(forward) => forward.vocab_size(),
            ForwardBackend::Moe(forward) => forward.vocab_size(),
            ForwardBackend::Qwen4(engine) => engine.vocab_size(),
        }
    }

    /// Maximum number of positions in each layer's KV cache.
    pub fn context_length(&self) -> usize {
        match &self.backend {
            ForwardBackend::Dense(forward) => forward.context_length(),
            ForwardBackend::Moe(forward) => forward.context_length(),
            ForwardBackend::Qwen4(engine) => engine.context_length(),
        }
    }

    /// Number of positions currently cached in each layer.
    pub fn cache_len(&self) -> usize {
        match &self.backend {
            ForwardBackend::Dense(forward) => forward.position(),
            ForwardBackend::Moe(forward) => forward.position(),
            ForwardBackend::Qwen4(engine) => engine.position(),
        }
    }

    /// Clear every layer's KV cache. The next token starts at position 0.
    pub fn reset_cache(&mut self) {
        match &mut self.backend {
            ForwardBackend::Dense(forward) => forward.reset_cache(),
            ForwardBackend::Moe(forward) => forward.reset_cache(),
            ForwardBackend::Qwen4(engine) => engine.reset_cache(),
        }
    }

    /// Run one token through the loaded model, appending to every layer's KV
    /// cache and returning next-token logits.
    ///
    /// Both forward adapters accept the token at the cache's current position
    /// and roll partial cache updates back on failure, so a failed call leaves
    /// the engine ready at its previous position.
    pub fn forward_logits(&mut self, token_id: u32) -> Result<Vec<f32>, ModelInferenceError> {
        match &mut self.backend {
            ForwardBackend::Dense(forward) => {
                let position = forward.position();
                match forward.forward_token(token_id as usize, position) {
                    Ok(logits) => Ok(logits),
                    Err(ModelForwardError::TokenOutOfRange {
                        token_id,
                        vocab_size,
                    }) => Err(ModelInferenceError::InvalidTokenId {
                        token_id: u32::try_from(token_id).unwrap_or(u32::MAX),
                        vocab_size,
                    }),
                    Err(ModelForwardError::ContextLengthExceeded {
                        position,
                        context_length,
                    }) => Err(ModelInferenceError::ContextFull {
                        position,
                        context_length,
                    }),
                    Err(error) => Err(ModelInferenceError::ModelForward(error)),
                }
            }
            ForwardBackend::Moe(forward) => {
                let position = forward.position();
                match forward.forward_token(token_id as usize, position) {
                    Ok(logits) => Ok(logits),
                    Err(Qwen4ForwardError::TokenOutOfRange {
                        token_id,
                        vocab_size,
                    }) => Err(ModelInferenceError::InvalidTokenId {
                        token_id: u32::try_from(token_id).unwrap_or(u32::MAX),
                        vocab_size,
                    }),
                    Err(Qwen4ForwardError::ContextLengthExceeded {
                        position,
                        context_length,
                    }) => Err(ModelInferenceError::ContextFull {
                        position,
                        context_length,
                    }),
                    Err(error) => Err(ModelInferenceError::MoeForward(error)),
                }
            }
            ForwardBackend::Qwen4(engine) => {
                let position = engine.position();
                match engine.forward_token(token_id as usize, position) {
                    Ok(logits) => Ok(logits),
                    Err(Qwen4ForwardError::TokenOutOfRange {
                        token_id,
                        vocab_size,
                    }) => Err(ModelInferenceError::InvalidTokenId {
                        token_id: u32::try_from(token_id).unwrap_or(u32::MAX),
                        vocab_size,
                    }),
                    Err(Qwen4ForwardError::ContextLengthExceeded {
                        position,
                        context_length,
                    }) => Err(ModelInferenceError::ContextFull {
                        position,
                        context_length,
                    }),
                    Err(error) => Err(ModelInferenceError::Qwen4(error)),
                }
            }
        }
    }

    /// Run the prompt tokens through one prefill pass and return the final
    /// token's logits. Default is the sequential per-token path; when
    /// `BITINF_PREFILL_BATCH=1` and the backend is Qwen4, it uses
    /// `Qwen4Engine::prefill`.
    pub fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>, ModelInferenceError> {
        if prefill_batch_enabled() {
            if let ForwardBackend::Qwen4(engine) = &mut self.backend {
                let tokens: Vec<usize> = prompt_ids.iter().map(|&id| id as usize).collect();
                let position = engine.position();
                return engine
                    .prefill(&tokens, position)
                    .map_err(ModelInferenceError::Qwen4);
            }
        }
        let mut logits = Vec::new();
        for &token_id in prompt_ids {
            logits = self.forward_logits(token_id)?;
        }
        Ok(logits)
    }

    /// Encode rendered prompt text with `tokenizer` and run model-level
    /// generation.
    ///
    /// Chat-template rendering is the serving layer's job; this method
    /// tokenizes exactly the text it is given (`parse_special = true`, like
    /// the reference chat-prompt path).
    pub fn generate_from_text<D, F>(
        &mut self,
        tokenizer: &Tokenizer,
        prompt_text: &str,
        params: &ModelGenerateParams,
        detokenize: D,
        on_token: F,
    ) -> Result<ModelGenerateOutput, ModelInferenceError>
    where
        D: FnMut(u32) -> Result<String, ModelInferenceError>,
        F: FnMut(u32, &str) -> bool,
    {
        let prompt_ids = tokenizer.encode(prompt_text, true)?;
        self.generate_from_token_ids(&prompt_ids, params, detokenize, on_token)
    }

    /// Run model-level generation from prompt token ids.
    ///
    /// See the module docs for stop-token/stop-string, callback, context-limit
    /// and cancellation semantics. Validation happens before the KV cache is
    /// reset; every valid call starts from an empty cache.
    pub fn generate_from_token_ids<D, F>(
        &mut self,
        prompt_ids: &[u32],
        params: &ModelGenerateParams,
        mut detokenize: D,
        mut on_token: F,
    ) -> Result<ModelGenerateOutput, ModelInferenceError>
    where
        D: FnMut(u32) -> Result<String, ModelInferenceError>,
        F: FnMut(u32, &str) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(ModelInferenceError::EmptyPrompt);
        }
        if params.max_new_tokens == 0 {
            return Err(ModelInferenceError::InvalidMaxNewTokens);
        }
        let vocab_size = self.config.vocab_size;
        for &token_id in prompt_ids {
            if token_id as usize >= vocab_size {
                return Err(ModelInferenceError::InvalidTokenId {
                    token_id,
                    vocab_size,
                });
            }
        }
        let effective_context = match params.max_context_tokens {
            Some(0) => {
                return Err(ModelInferenceError::InvalidConfig(
                    "max_context_tokens must be at least 1 when set".to_string(),
                ))
            }
            Some(limit) => limit.min(self.config.context_length),
            None => self.config.context_length,
        };
        if prompt_ids.len() > effective_context {
            return Err(ModelInferenceError::PromptTooLong {
                prompt_tokens: prompt_ids.len(),
                max_context: effective_context,
            });
        }

        let mut sampler_config = params.sampling.clone();
        // The dedicated list is authoritative; the sampler sees the same
        // stop-token set, so it can end a step without recording the token.
        sampler_config.stop_token_ids = params.stop_token_ids.clone();
        let mut sampler = Sampler::new(sampler_config)?;
        let mut stop_strings = StopStringMatcher::new(&params.stop_strings);

        let cancelled = || params.cancel.as_ref().is_some_and(CancelFlag::is_cancelled);
        self.reset_cache();
        if cancelled() {
            return Ok(ModelGenerateOutput {
                generated_token_ids: Vec::new(),
                text: String::new(),
                finish_reason: ModelFinishReason::Cancelled,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: 0,
            });
        }

        let batch_prefill = prefill_batch_enabled();
        if batch_prefill {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                eprintln!("bitinf: BITINF_PREFILL_BATCH=1 (batched prefill enabled)");
            });
        }
        let mut prefill_cancelled = false;
        let mut logits = if batch_prefill && !cancelled() {
            self.prefill_logits(prompt_ids)?
        } else {
            let mut logits = Vec::new();
            for &token_id in prompt_ids {
                if cancelled() {
                    prefill_cancelled = true;
                    break;
                }
                logits = self.forward_logits(token_id)?;
            }
            logits
        };
        if prefill_cancelled {
            return Ok(ModelGenerateOutput {
                generated_token_ids: Vec::new(),
                text: String::new(),
                finish_reason: ModelFinishReason::Cancelled,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: 0,
            });
        }
        if logits.len() != vocab_size {
            return Err(ModelInferenceError::InvalidConfig(format!(
                "forward produced {} logits, expected vocabulary size {vocab_size}",
                logits.len()
            )));
        }

        let mut generated_token_ids = Vec::new();
        let mut text = String::new();
        let finish_reason = loop {
            if cancelled() {
                break ModelFinishReason::Cancelled;
            }
            if generated_token_ids.len() >= params.max_new_tokens {
                break ModelFinishReason::MaxNew;
            }
            if prompt_ids.len().saturating_add(generated_token_ids.len()) >= effective_context {
                break ModelFinishReason::ContextLength;
            }

            match sampler.step(&logits)? {
                SampleOutcome::Stopped { token_id, .. } => {
                    break ModelFinishReason::StopToken { token_id };
                }
                SampleOutcome::Token(token_id) => {
                    let delta = detokenize(token_id)?;
                    generated_token_ids.push(token_id);
                    let safe = stop_strings.push(&delta);
                    if !safe.is_empty() {
                        text.push_str(&safe);
                    }
                    let keep_going = on_token(token_id, &safe);
                    if !keep_going || cancelled() {
                        break ModelFinishReason::Cancelled;
                    }
                    if let Some(matched) = stop_strings.hit() {
                        break ModelFinishReason::StopString {
                            matched: matched.to_string(),
                        };
                    }
                    if generated_token_ids.len() >= params.max_new_tokens {
                        break ModelFinishReason::MaxNew;
                    }
                    if prompt_ids.len().saturating_add(generated_token_ids.len())
                        >= effective_context
                    {
                        break ModelFinishReason::ContextLength;
                    }
                    logits = self.forward_logits(token_id)?;
                    if logits.len() != vocab_size {
                        return Err(ModelInferenceError::InvalidConfig(format!(
                            "forward produced {} logits, expected vocabulary size {vocab_size}",
                            logits.len()
                        )));
                    }
                }
            }
        };

        if !matches!(finish_reason, ModelFinishReason::StopString { .. })
            && stop_strings.hit().is_none()
        {
            let tail = stop_strings.flush();
            if !tail.is_empty() {
                text.push_str(&tail);
            }
        }

        Ok(ModelGenerateOutput {
            generated_tokens: generated_token_ids.len(),
            generated_token_ids,
            text,
            finish_reason,
            prompt_tokens: prompt_ids.len(),
        })
    }
}

fn prefill_batch_enabled() -> bool {
    std::env::var("BITINF_PREFILL_BATCH")
        .map(|value| !matches!(value.trim(), "0" | "false" | "False" | "off" | "OFF"))
        .unwrap_or(false)
}

impl TokenForwardModel for ModelInferenceEngine {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn context_length(&self) -> usize {
        self.config.context_length
    }

    fn reset_cache(&mut self) {
        ModelInferenceEngine::reset_cache(self);
    }

    fn forward_token(&mut self, token_id: u32) -> Result<Vec<f32>, InferenceError> {
        self.forward_logits(token_id)
            .map_err(ModelInferenceError::into_inference_error)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::inference::{FinishReason, GenerateParams, InferenceEngine};

    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitinf-model-inference-{}-{}-{}",
                std::process::id(),
                tag,
                NEXT_TEMP.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn push_string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    struct GgufBuilder {
        metadata: Vec<u8>,
        metadata_count: u64,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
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

        fn tensor_f32(mut self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            assert_eq!(values.len(), rows * cols);
            // GGUF dims are stored innermost-first: [cols, rows].
            self.tensors.push((
                name.to_string(),
                vec![cols as u64, rows as u64],
                0,
                f32_bytes(values),
            ));
            self
        }

        fn tensor_f32_1d(mut self, name: &str, values: &[f32]) -> Self {
            self.tensors.push((
                name.to_string(),
                vec![values.len() as u64],
                0,
                f32_bytes(values),
            ));
            self
        }

        fn tensor_f32_3d(
            mut self,
            name: &str,
            dim0: usize,
            dim1: usize,
            dim2: usize,
            values: &[f32],
        ) -> Self {
            assert_eq!(values.len(), dim0 * dim1 * dim2);
            // Model shape [dim0, dim1, dim2] is stored by GGUF as [dim2, dim1, dim0].
            self.tensors.push((
                name.to_string(),
                vec![dim2 as u64, dim1 as u64, dim0 as u64],
                0,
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
            let mut offsets = Vec::with_capacity(self.tensors.len());
            for (_, _, _, data) in &self.tensors {
                offsets.push(payload.len() as u64);
                payload.extend_from_slice(data);
            }
            for ((name, dims, ggml_type, _), offset) in self.tensors.iter().zip(offsets) {
                push_string(&mut header, name);
                header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for dim in dims {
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

    fn identity_matrix(size: usize) -> Vec<f32> {
        (0..size * size)
            .map(|index| {
                if index / size == index % size {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn advance_matrix(size: usize) -> Vec<f32> {
        let mut values = vec![0.0f32; size * size];
        for column in 0..size {
            values[((column + 1) % size) * size + column] = 1.0;
        }
        values
    }

    /// Tiny synthetic Llama GGUF: vocab 6, d_model 6, 1 layer, 2 heads,
    /// head_dim 3, context 8, ffn 6. Zero attention/FFN matrices and identity
    /// norms leave the residual stream as the token embedding; the LM head
    /// either reproduces the current token or advances to the next token.
    fn tiny_gguf(architecture: &str, advance: bool, include_attn_q: bool) -> Vec<u8> {
        let size = 6usize;
        let zeros = vec![0.0f32; size * size];
        let ones = vec![1.0f32; size];
        let output = if advance {
            advance_matrix(size)
        } else {
            identity_matrix(size)
        };
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", architecture)
            .metadata_str("general.name", "tiny model inference fixture")
            .metadata_u32(&format!("{architecture}.embedding_length"), size as u32)
            .metadata_u32(&format!("{architecture}.block_count"), 1)
            .metadata_u32(&format!("{architecture}.context_length"), 8)
            .metadata_u32(&format!("{architecture}.attention.head_count"), 2)
            .metadata_u32(&format!("{architecture}.attention.head_count_kv"), 2)
            .metadata_u32(&format!("{architecture}.attention.key_length"), 3)
            .metadata_u32(&format!("{architecture}.attention.value_length"), 3)
            .metadata_u32(&format!("{architecture}.rope.dimension_count"), 2)
            .metadata_f32(&format!("{architecture}.rope.freq_base"), 10_000.0)
            .metadata_u32(&format!("{architecture}.feed_forward_length"), size as u32)
            .metadata_f32(
                &format!("{architecture}.attention.layer_norm_rms_epsilon"),
                1e-5,
            )
            .metadata_u32(&format!("{architecture}.vocab_size"), size as u32)
            .metadata_string_array("tokenizer.ggml.tokens", &["h", "e", "l", "o", "x", "?"])
            .tensor_f32("token_embd.weight", size, size, &identity_matrix(size))
            .tensor_f32_1d("blk.0.attn_norm.weight", &ones)
            .tensor_f32("blk.0.attn_k.weight", size, size, &zeros)
            .tensor_f32("blk.0.attn_v.weight", size, size, &zeros)
            .tensor_f32("blk.0.attn_output.weight", size, size, &zeros)
            .tensor_f32_1d("blk.0.ffn_norm.weight", &ones)
            .tensor_f32("blk.0.ffn_gate.weight", size, size, &zeros)
            .tensor_f32("blk.0.ffn_up.weight", size, size, &zeros)
            .tensor_f32("blk.0.ffn_down.weight", size, size, &zeros)
            .tensor_f32_1d("output_norm.weight", &ones)
            .tensor_f32("output.weight", size, size, &output);
        if include_attn_q {
            builder = builder.tensor_f32("blk.0.attn_q.weight", size, size, &zeros);
        }
        builder.build()
    }

    fn pseudo_values(count: usize, state: &mut u64) -> Vec<f32> {
        (0..count)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((*state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
            })
            .collect()
    }

    /// Non-zero 2-layer GQA fixture: vocab 5, d_model 4, 2 query heads, 1 KV
    /// head (head_dim 2), ffn 8, context 16, untied LM head.
    fn nonzero_gguf() -> Vec<u8> {
        let vocab = 5usize;
        let d_model = 4usize;
        let head_dim = 2usize;
        let n_kv_heads = 1usize;
        let ffn = 8usize;
        let kv_dim = n_kv_heads * head_dim;
        let ones = vec![1.0f32; d_model];
        let mut state = 0x0BAD_5EED_1234_5678u64;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "llama")
            .metadata_u32("llama.embedding_length", d_model as u32)
            .metadata_u32("llama.block_count", 2)
            .metadata_u32("llama.context_length", 16)
            .metadata_u32("llama.attention.head_count", 2)
            .metadata_u32("llama.attention.head_count_kv", n_kv_heads as u32)
            .metadata_u32("llama.attention.key_length", head_dim as u32)
            .metadata_u32("llama.attention.value_length", head_dim as u32)
            .metadata_u32("llama.rope.dimension_count", head_dim as u32)
            .metadata_f32("llama.rope.freq_base", 10_000.0)
            .metadata_u32("llama.feed_forward_length", ffn as u32)
            .metadata_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("llama.vocab_size", vocab as u32)
            .tensor_f32(
                "token_embd.weight",
                vocab,
                d_model,
                &pseudo_values(vocab * d_model, &mut state),
            )
            .tensor_f32_1d("output_norm.weight", &ones)
            .tensor_f32(
                "output.weight",
                vocab,
                d_model,
                &pseudo_values(vocab * d_model, &mut state),
            );
        for layer in 0..2 {
            let prefix = format!("blk.{layer}");
            builder = builder
                .tensor_f32_1d(&format!("{prefix}.attn_norm.weight"), &ones)
                .tensor_f32(
                    &format!("{prefix}.attn_q.weight"),
                    d_model,
                    d_model,
                    &pseudo_values(d_model * d_model, &mut state),
                )
                .tensor_f32(
                    &format!("{prefix}.attn_k.weight"),
                    kv_dim,
                    d_model,
                    &pseudo_values(kv_dim * d_model, &mut state),
                )
                .tensor_f32(
                    &format!("{prefix}.attn_v.weight"),
                    kv_dim,
                    d_model,
                    &pseudo_values(kv_dim * d_model, &mut state),
                )
                .tensor_f32(
                    &format!("{prefix}.attn_output.weight"),
                    d_model,
                    d_model,
                    &pseudo_values(d_model * d_model, &mut state),
                )
                .tensor_f32_1d(&format!("{prefix}.ffn_norm.weight"), &ones)
                .tensor_f32(
                    &format!("{prefix}.ffn_gate.weight"),
                    ffn,
                    d_model,
                    &pseudo_values(ffn * d_model, &mut state),
                )
                .tensor_f32(
                    &format!("{prefix}.ffn_up.weight"),
                    ffn,
                    d_model,
                    &pseudo_values(ffn * d_model, &mut state),
                )
                .tensor_f32(
                    &format!("{prefix}.ffn_down.weight"),
                    d_model,
                    ffn,
                    &pseudo_values(d_model * ffn, &mut state),
                );
        }
        builder.build()
    }

    /// Tiny synthetic standard-layout MoE GGUF (qwen3moe/qwen4exp):
    /// vocab 6, hidden 4, 1 layer, 2 query heads, 1 KV head (head_dim 2),
    /// 2 routed experts, top-1, expert FFN 4, context 16. Attention and
    /// expert matrices are zero, so the residual stream is the embedding.
    /// `advance` makes the LM head cycle token ids 0->1->2->3->0; otherwise
    /// every step predicts token 3. `hybrid` adds a hyper-connection metadata
    /// key that `MoeForward` reports as an unsupported hybrid Qwen4 feature.
    fn tiny_moe_gguf(architecture: &str, advance: bool, hybrid: bool) -> Vec<u8> {
        let vocab = 6usize;
        let hidden = 4usize;
        let experts = 2usize;
        let expert_ff = 4usize;
        let kv_dim = 2usize;
        let ones = vec![1.0f32; hidden];

        let mut embedding = vec![0.0f32; vocab * hidden];
        if advance {
            for row in 0..4 {
                embedding[row * hidden + row] = 1.0;
            }
            embedding[4 * hidden] = 1.0;
            embedding[5 * hidden + 1] = 1.0;
        } else {
            for row in 0..vocab {
                embedding[row * hidden] = 1.0;
            }
        }
        let mut output = vec![0.0f32; vocab * hidden];
        if advance {
            for column in 0..4 {
                output[((column + 1) % 4) * hidden + column] = 1.0;
            }
        } else {
            output[3 * hidden] = 1.0;
        }

        let zeros = |count: usize| vec![0.0f32; count];
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", architecture)
            .metadata_str("general.name", "tiny MoE inference fixture")
            .metadata_u32(&format!("{architecture}.embedding_length"), hidden as u32)
            .metadata_u32(&format!("{architecture}.block_count"), 1)
            .metadata_u32(&format!("{architecture}.context_length"), 16)
            .metadata_u32(&format!("{architecture}.attention.head_count"), 2)
            .metadata_u32(&format!("{architecture}.attention.head_count_kv"), 1)
            .metadata_u32(&format!("{architecture}.attention.key_length"), 2)
            .metadata_u32(&format!("{architecture}.attention.value_length"), 2)
            .metadata_u32(&format!("{architecture}.rope.dimension_count"), 2)
            .metadata_f32(&format!("{architecture}.rope.freq_base"), 10_000.0)
            .metadata_f32(
                &format!("{architecture}.attention.layer_norm_rms_epsilon"),
                1e-5,
            )
            .metadata_u32(&format!("{architecture}.expert_count"), experts as u32)
            .metadata_u32(&format!("{architecture}.expert_used_count"), 1)
            .metadata_u32(
                &format!("{architecture}.expert_feed_forward_length"),
                expert_ff as u32,
            )
            .metadata_u32(&format!("{architecture}.vocab_size"), vocab as u32)
            .metadata_string_array("tokenizer.ggml.tokens", &["h", "e", "l", "o", "x", "?"]);
        if hybrid {
            builder = builder.metadata_u32(&format!("{architecture}.hyper_connection.count"), 4);
        }
        builder
            .tensor_f32("token_embd.weight", vocab, hidden, &embedding)
            .tensor_f32_1d("blk.0.attn_norm.weight", &ones)
            .tensor_f32(
                "blk.0.attn_q.weight",
                hidden,
                hidden,
                &zeros(hidden * hidden),
            )
            .tensor_f32(
                "blk.0.attn_k.weight",
                kv_dim,
                hidden,
                &zeros(kv_dim * hidden),
            )
            .tensor_f32(
                "blk.0.attn_v.weight",
                kv_dim,
                hidden,
                &zeros(kv_dim * hidden),
            )
            .tensor_f32(
                "blk.0.attn_output.weight",
                hidden,
                hidden,
                &zeros(hidden * hidden),
            )
            .tensor_f32_1d("blk.0.ffn_norm.weight", &ones)
            .tensor_f32(
                "blk.0.ffn_gate_inp.weight",
                experts,
                hidden,
                &zeros(experts * hidden),
            )
            .tensor_f32_3d(
                "blk.0.ffn_gate_exps.weight",
                experts,
                expert_ff,
                hidden,
                &zeros(experts * expert_ff * hidden),
            )
            .tensor_f32_3d(
                "blk.0.ffn_up_exps.weight",
                experts,
                expert_ff,
                hidden,
                &zeros(experts * expert_ff * hidden),
            )
            .tensor_f32_3d(
                "blk.0.ffn_down_exps.weight",
                experts,
                hidden,
                expert_ff,
                &zeros(experts * hidden * expert_ff),
            )
            .tensor_f32_1d("output_norm.weight", &ones)
            .tensor_f32("output.weight", vocab, hidden, &output)
            .build()
    }

    fn write_tokenizer(dir: &Path) {
        fs::create_dir_all(dir).expect("create tokenizer dir");
        let vocab = serde_json::json!({
            "h": 0, "e": 1, "l": 2, "o": 3, "x": 4, "?": 5
        });
        fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&vocab).expect("serialize vocab"),
        )
        .expect("write vocab");
        fs::write(dir.join("merges.txt"), "").expect("write merges");
        fs::write(
            dir.join("token_type.json"),
            serde_json::to_string(&vec![0_i64; 6]).expect("serialize token types"),
        )
        .expect("write token types");
    }

    fn load_tiny(advance: bool) -> (TempDir, ModelInferenceEngine) {
        let dir = TempDir::new("model");
        let path = dir.path().join("tiny.gguf");
        fs::write(&path, tiny_gguf("llama", advance, true)).expect("write tiny gguf");
        let engine = ModelInferenceEngine::load(&path).expect("load tiny model");
        (dir, engine)
    }

    #[test]
    fn loads_synthetic_gguf_and_generates_from_tokenized_text() {
        let (dir, mut engine) = load_tiny(false);
        let config = engine.config().clone();
        assert_eq!(config.architecture, "llama");
        assert_eq!(config.vocab_size, 6);
        assert_eq!(config.context_length, 8);
        assert_eq!(config.d_model, 6);
        assert_eq!(config.n_heads, 2);
        assert_eq!(config.n_kv_heads, 2);
        assert_eq!(config.head_dim, 3);
        assert_eq!(config.n_layers, 1);

        let tokenizer_dir = dir.path().join("tokenizer");
        write_tokenizer(&tokenizer_dir);
        let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load tokenizer fixture");
        assert_eq!(
            tokenizer.encode("hello", true).expect("encode"),
            vec![0, 1, 2, 2, 3]
        );

        let params = ModelGenerateParams {
            max_new_tokens: 3,
            ..ModelGenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_from_text(
                &tokenizer,
                "hello",
                &params,
                |token_id| {
                    let bytes = tokenizer.token_bytes(token_id)?;
                    String::from_utf8(bytes).map_err(|error| ModelInferenceError::Detokenization {
                        token_id,
                        message: error.to_string(),
                    })
                },
                |token_id, text| {
                    emitted.push((token_id, text.to_string()));
                    true
                },
            )
            .expect("generation succeeds");

        assert_eq!(output.generated_token_ids, vec![3, 3, 3]);
        assert_eq!(output.text, "ooo");
        assert_eq!(output.generated_tokens, 3);
        assert_eq!(output.prompt_tokens, 5);
        assert_eq!(output.finish_reason, ModelFinishReason::MaxNew);
        assert_eq!(
            emitted,
            vec![
                (3, "o".to_string()),
                (3, "o".to_string()),
                (3, "o".to_string())
            ]
        );
        assert_eq!(
            tokenizer
                .decode(&output.generated_token_ids)
                .expect("decode generated ids"),
            "ooo"
        );
        // Prefill (5) plus the two generated tokens fed back for next logits.
        assert_eq!(engine.cache_len(), 7);
    }

    #[test]
    fn stop_string_spans_multiple_tokens_through_the_detokenizer() {
        let (_dir, mut engine) = load_tiny(true);
        let params = ModelGenerateParams {
            max_new_tokens: 8,
            stop_strings: vec!["STOP".to_string()],
            ..ModelGenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_from_token_ids(
                &[3],
                &params,
                |token_id| match token_id {
                    4 => Ok("hi".to_string()),
                    5 => Ok("ST".to_string()),
                    0 => Ok("OP".to_string()),
                    other => Err(ModelInferenceError::Detokenization {
                        token_id: other,
                        message: "unexpected test token".to_string(),
                    }),
                },
                |token_id, text| {
                    emitted.push((token_id, text.to_string()));
                    true
                },
            )
            .expect("generation succeeds");

        assert_eq!(output.generated_token_ids, vec![4, 5, 0]);
        assert_eq!(output.text, "hi");
        assert_eq!(output.generated_tokens, 3);
        assert_eq!(
            output.finish_reason,
            ModelFinishReason::StopString {
                matched: "STOP".to_string()
            }
        );
        assert_eq!(
            emitted,
            vec![
                (4, "hi".to_string()),
                (5, String::new()),
                (0, String::new())
            ]
        );
        // The token that completed the stop string is not fed back.
        assert_eq!(engine.cache_len(), 3);
    }

    #[test]
    fn stop_token_ends_generation_without_being_emitted() {
        let (_dir, mut engine) = load_tiny(true);
        let params = ModelGenerateParams {
            max_new_tokens: 5,
            stop_token_ids: vec![5],
            ..ModelGenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_from_token_ids(
                &[3],
                &params,
                |token_id| Ok(format!("t{token_id}")),
                |token_id, text| {
                    emitted.push((token_id, text.to_string()));
                    true
                },
            )
            .expect("generation succeeds");

        assert_eq!(output.generated_token_ids, vec![4]);
        assert_eq!(output.generated_tokens, 1);
        assert_eq!(
            output.finish_reason,
            ModelFinishReason::StopToken { token_id: 5 }
        );
        assert_eq!(output.text, "t4");
        assert_eq!(emitted, vec![(4, "t4".to_string())]);
        // Prefill (1) plus the first generated token fed back; the stop token
        // is neither emitted nor forwarded.
        assert_eq!(engine.cache_len(), 2);
    }

    #[test]
    fn cancellation_max_new_and_context_limits_are_honored() {
        let (_dir, mut engine) = load_tiny(true);
        let detokenize = |token_id: u32| Ok(format!("t{token_id}"));

        let cancelling = ModelGenerateParams {
            max_new_tokens: 5,
            ..ModelGenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_from_token_ids(&[3], &cancelling, detokenize, |token_id, text| {
                emitted.push((token_id, text.to_string()));
                false
            })
            .expect("callback cancel is a normal outcome");
        assert_eq!(output.generated_token_ids, vec![4]);
        assert_eq!(output.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(emitted, vec![(4, "t4".to_string())]);

        let cancelled_flag = CancelFlag::new();
        cancelled_flag.cancel();
        let pre_cancelled = ModelGenerateParams {
            max_new_tokens: 5,
            cancel: Some(cancelled_flag),
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[3], &pre_cancelled, detokenize, |_, _| true)
            .expect("pre-cancelled generation is a normal outcome");
        assert!(output.generated_token_ids.is_empty());
        assert_eq!(output.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(engine.cache_len(), 0);

        let context_limited = ModelGenerateParams {
            max_new_tokens: 5,
            max_context_tokens: Some(2),
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[3], &context_limited, detokenize, |_, _| true)
            .expect("context-limited generation succeeds");
        assert_eq!(output.generated_token_ids, vec![4]);
        assert_eq!(output.finish_reason, ModelFinishReason::ContextLength);
        assert_eq!(engine.cache_len(), 1);

        let two_tokens = ModelGenerateParams {
            max_new_tokens: 2,
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[3], &two_tokens, detokenize, |_, _| true)
            .expect("max_new generation succeeds");
        assert_eq!(output.generated_token_ids, vec![4, 5]);
        assert_eq!(output.finish_reason, ModelFinishReason::MaxNew);
        assert_eq!(engine.cache_len(), 2);
    }

    #[test]
    fn loaded_model_implements_the_real_token_forward_model_adapter() {
        let (_dir, engine) = load_tiny(true);
        let mut wrapped: InferenceEngine<ModelInferenceEngine> = InferenceEngine::new(engine);
        let params = GenerateParams {
            max_new_tokens: 2,
            ..GenerateParams::default()
        };
        let output = wrapped
            .generate_tokens(&[3], &params, |_| true)
            .expect("generic orchestrator drives the loaded model");
        assert_eq!(output.tokens, vec![4, 5]);
        assert_eq!(output.finish_reason, FinishReason::MaxNew);
        assert_eq!(wrapped.model().cache_len(), 2);
        assert_eq!(wrapped.model().config().architecture, "llama");
    }

    #[test]
    fn invalid_models_prompts_and_detokenizers_return_typed_errors() {
        let dir = TempDir::new("errors");
        let unsupported_path = dir.path().join("gemma.gguf");
        fs::write(&unsupported_path, tiny_gguf("gemma", false, true)).expect("write");
        let error = ModelInferenceEngine::load(&unsupported_path).expect_err("unsupported arch");
        assert!(
            matches!(
                &error,
                ModelInferenceError::ModelForward(
                    ModelForwardError::UnsupportedArchitecture { architecture }
                ) if architecture == "gemma"
            ),
            "{error:?}"
        );

        let missing_path = dir.path().join("missing.gguf");
        fs::write(&missing_path, tiny_gguf("llama", false, false)).expect("write");
        let error = ModelInferenceEngine::load(&missing_path).expect_err("missing attn_q");
        assert!(
            matches!(
                error,
                ModelInferenceError::ModelForward(ModelForwardError::MissingTensor { .. })
            ),
            "unexpected error: {error:?}"
        );

        let (_tiny_dir, mut engine) = load_tiny(true);
        let params = ModelGenerateParams::default();
        let detok = |token_id: u32| Ok(format!("t{token_id}"));

        assert!(matches!(
            engine.generate_from_token_ids(&[], &params, detok, |_, _| true),
            Err(ModelInferenceError::EmptyPrompt)
        ));
        assert!(matches!(
            engine.generate_from_token_ids(&[6], &params, detok, |_, _| true),
            Err(ModelInferenceError::InvalidTokenId {
                token_id: 6,
                vocab_size: 6
            })
        ));
        let zero_tokens = ModelGenerateParams {
            max_new_tokens: 0,
            ..ModelGenerateParams::default()
        };
        assert!(matches!(
            engine.generate_from_token_ids(&[3], &zero_tokens, detok, |_, _| true),
            Err(ModelInferenceError::InvalidMaxNewTokens)
        ));
        let too_long = vec![0u32; 9];
        assert!(matches!(
            engine.generate_from_token_ids(&too_long, &params, detok, |_, _| true),
            Err(ModelInferenceError::PromptTooLong {
                prompt_tokens: 9,
                max_context: 8
            })
        ));
        let mut invalid_sampling = ModelGenerateParams::default();
        invalid_sampling.sampling.temperature = -1.0;
        assert!(matches!(
            engine.generate_from_token_ids(&[3], &invalid_sampling, detok, |_, _| true),
            Err(ModelInferenceError::Sampler(_))
        ));
        let zero_context = ModelGenerateParams {
            max_context_tokens: Some(0),
            ..ModelGenerateParams::default()
        };
        assert!(matches!(
            engine.generate_from_token_ids(&[3], &zero_context, detok, |_, _| true),
            Err(ModelInferenceError::InvalidConfig(_))
        ));
        let detokenizer_error = engine
            .generate_from_token_ids(
                &[3],
                &params,
                |token_id| {
                    Err(ModelInferenceError::Detokenization {
                        token_id,
                        message: "no text".to_string(),
                    })
                },
                |_, _| true,
            )
            .expect_err("detokenizer error propagates");
        assert_eq!(
            detokenizer_error,
            ModelInferenceError::Detokenization {
                token_id: 4,
                message: "no text".to_string()
            }
        );
    }

    #[test]
    fn nonzero_multi_layer_gqa_forward_is_deterministic_across_cache_reset() {
        let dir = TempDir::new("nonzero");
        let path = dir.path().join("nonzero.gguf");
        fs::write(&path, nonzero_gguf()).expect("write nonzero gguf");
        let mut engine = ModelInferenceEngine::load(&path).expect("load nonzero model");
        assert_eq!(engine.config().n_layers, 2);
        assert_eq!(engine.config().n_kv_heads, 1);
        assert_eq!(engine.config().head_dim, 2);
        assert_eq!(engine.config().ffn_dim, 8);

        let mut logits = Vec::new();
        for token in [1u32, 2, 3] {
            logits = engine.forward_logits(token).expect("forward token");
            assert_eq!(logits.len(), 5);
            assert!(logits.iter().all(|value| value.is_finite()), "{logits:?}");
        }
        assert_eq!(engine.cache_len(), 3);
        let first = logits.clone();

        engine.reset_cache();
        assert_eq!(engine.cache_len(), 0);
        let mut replay = Vec::new();
        for token in [1u32, 2, 3] {
            replay = engine.forward_logits(token).expect("replay forward");
        }
        assert_eq!(
            replay, first,
            "RoPE/attention/FFN forward must be deterministic"
        );

        let params = ModelGenerateParams {
            max_new_tokens: 3,
            ..ModelGenerateParams::default()
        };
        let first_run = engine
            .generate_from_token_ids(
                &[1, 2],
                &params,
                |token_id| Ok(format!("{token_id}")),
                |_, _| true,
            )
            .expect("nonzero model generation");
        let second_run = engine
            .generate_from_token_ids(
                &[1, 2],
                &params,
                |token_id| Ok(format!("{token_id}")),
                |_, _| true,
            )
            .expect("repeat nonzero model generation");
        assert_eq!(
            first_run.generated_token_ids,
            second_run.generated_token_ids
        );
        assert_eq!(first_run.text, second_run.text);
        assert_eq!(first_run.finish_reason, ModelFinishReason::MaxNew);
        assert_eq!(first_run.generated_tokens, 3);
    }

    #[test]
    fn moe_models_load_and_stream_tokens_for_both_standard_layouts() {
        for architecture in ["qwen3moe", "qwen4exp"] {
            let dir = TempDir::new(architecture);
            let path = dir.path().join("tiny-moe.gguf");
            fs::write(&path, tiny_moe_gguf(architecture, true, false)).expect("write moe gguf");
            let mut engine = ModelInferenceEngine::load(&path).expect("load moe model");

            assert_eq!(engine.backend_kind(), ModelBackendKind::Moe);
            assert_eq!(engine.config().backend, ModelBackendKind::Moe);
            assert!(engine.dense_forward().is_none());
            assert!(engine.moe_forward().is_some());
            let config = engine.config();
            assert_eq!(config.architecture, architecture);
            assert_eq!(config.vocab_size, 6);
            assert_eq!(config.context_length, 16);
            assert_eq!(config.d_model, 4);
            assert_eq!(config.n_heads, 2);
            assert_eq!(config.n_kv_heads, 1);
            assert_eq!(config.head_dim, 2);
            assert_eq!(config.ffn_dim, 4);
            assert_eq!(config.routed_expert_count, Some(2));
            assert_eq!(config.experts_per_token, Some(1));
            assert_eq!(config.expert_intermediate_size, Some(4));
            assert_eq!(config.shared_expert_intermediate_size, None);

            let tokenizer_dir = dir.path().join("tokenizer");
            write_tokenizer(&tokenizer_dir);
            let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load tokenizer");
            assert_eq!(tokenizer.encode("h", true).expect("encode"), vec![0]);

            let params = ModelGenerateParams {
                max_new_tokens: 3,
                ..ModelGenerateParams::default()
            };
            let mut emitted = Vec::new();
            let output = engine
                .generate_from_text(
                    &tokenizer,
                    "h",
                    &params,
                    |token_id| {
                        let bytes = tokenizer.token_bytes(token_id)?;
                        String::from_utf8(bytes).map_err(|error| {
                            ModelInferenceError::Detokenization {
                                token_id,
                                message: error.to_string(),
                            }
                        })
                    },
                    |token_id, text| {
                        emitted.push((token_id, text.to_string()));
                        true
                    },
                )
                .expect("moe generation succeeds");
            assert_eq!(output.generated_token_ids, vec![1, 2, 3]);
            assert_eq!(output.text, "elo");
            assert_eq!(
                emitted,
                vec![
                    (1, "e".to_string()),
                    (2, "l".to_string()),
                    (3, "o".to_string())
                ]
            );
            assert_eq!(output.finish_reason, ModelFinishReason::MaxNew);
            // Prefill (1) plus the two generated tokens fed back for next logits.
            assert_eq!(engine.cache_len(), 3);

            let second = engine
                .generate_from_text(
                    &tokenizer,
                    "h",
                    &params,
                    |token_id| {
                        let bytes = tokenizer.token_bytes(token_id)?;
                        String::from_utf8(bytes).map_err(|error| {
                            ModelInferenceError::Detokenization {
                                token_id,
                                message: error.to_string(),
                            }
                        })
                    },
                    |_, _| true,
                )
                .expect("repeat moe generation");
            assert_eq!(second.generated_token_ids, output.generated_token_ids);
            assert_eq!(second.text, output.text);
        }
    }

    #[test]
    fn moe_stop_tokens_stop_strings_and_cancellation_are_honored() {
        let dir = TempDir::new("moe-stops");
        let path = dir.path().join("tiny-moe.gguf");
        fs::write(&path, tiny_moe_gguf("qwen3moe", true, false)).expect("write moe gguf");
        let mut engine = ModelInferenceEngine::load(&path).expect("load moe model");
        let detok = |token_id: u32| Ok(format!("t{token_id}"));

        let stop_token = ModelGenerateParams {
            max_new_tokens: 5,
            stop_token_ids: vec![2],
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[0], &stop_token, detok, |_, _| true)
            .expect("stop-token generation succeeds");
        assert_eq!(output.generated_token_ids, vec![1]);
        assert_eq!(
            output.finish_reason,
            ModelFinishReason::StopToken { token_id: 2 }
        );
        assert_eq!(output.text, "t1");
        assert_eq!(engine.cache_len(), 2);

        let stop_string = ModelGenerateParams {
            max_new_tokens: 8,
            stop_strings: vec!["STOP".to_string()],
            ..ModelGenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_from_token_ids(
                &[0],
                &stop_string,
                |token_id| match token_id {
                    1 => Ok("ST".to_string()),
                    2 => Ok("OP".to_string()),
                    other => Ok(format!("t{other}")),
                },
                |token_id, text| {
                    emitted.push((token_id, text.to_string()));
                    true
                },
            )
            .expect("stop-string generation succeeds");
        assert_eq!(output.generated_token_ids, vec![1, 2]);
        assert_eq!(output.text, "");
        assert_eq!(
            output.finish_reason,
            ModelFinishReason::StopString {
                matched: "STOP".to_string()
            }
        );
        assert_eq!(emitted, vec![(1, String::new()), (2, String::new())]);
        assert_eq!(engine.cache_len(), 2);

        let params = ModelGenerateParams {
            max_new_tokens: 5,
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[0], &params, detok, |_, _| false)
            .expect("callback cancellation is a normal outcome");
        assert_eq!(output.generated_token_ids, vec![1]);
        assert_eq!(output.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(engine.cache_len(), 1);

        let flag = CancelFlag::new();
        flag.cancel();
        let pre_cancelled = ModelGenerateParams {
            max_new_tokens: 5,
            cancel: Some(flag),
            ..ModelGenerateParams::default()
        };
        let output = engine
            .generate_from_token_ids(&[0], &pre_cancelled, detok, |_, _| true)
            .expect("pre-cancelled generation is a normal outcome");
        assert!(output.generated_token_ids.is_empty());
        assert_eq!(output.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(engine.cache_len(), 0);
    }

    #[test]
    fn hybrid_qwen4_dispatches_to_the_qwen4_engine() {
        let dir = TempDir::new("qwen4-hybrid");
        let path = dir.path().join("hybrid.gguf");
        fs::write(&path, tiny_moe_gguf("qwen4exp", false, true)).expect("write hybrid gguf");
        let error = ModelInferenceEngine::load(&path).expect_err("incomplete hybrid fixture");
        // MoeForward rejects the hyper-connection feature; dispatch falls
        // through to Qwen4Engine, whose metadata validation reports the next
        // missing piece for this incomplete fixture.
        match &error {
            ModelInferenceError::Qwen4(Qwen4ForwardError::MissingMetadata { key }) => {
                assert!(key.contains("hyper_connection.low_rank"), "{key}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(error.to_string().contains("Qwen4 hybrid engine failed"));
    }

    fn live_generate(
        engine: &mut ModelInferenceEngine,
        tokenizer: &Tokenizer,
        prompt_ids: &[u32],
        params: &ModelGenerateParams,
    ) -> Result<(ModelGenerateOutput, String, Vec<u32>), ModelInferenceError> {
        let mut streamed = Vec::new();
        let output = engine.generate_from_token_ids(
            prompt_ids,
            params,
            |token_id| {
                let bytes = tokenizer.token_bytes(token_id)?;
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            },
            |token_id, _delta| {
                streamed.push(token_id);
                true
            },
        )?;
        let text = tokenizer.decode(&output.generated_token_ids)?;
        Ok((output, text, streamed))
    }

    #[test]
    #[ignore = "requires the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF and tokenizer files"]
    fn live_qwen2_5_0_5b_instruct_q4_k_m_generates_coherently() {
        let model_path = std::env::var("BITINF_REAL_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from("/tmp/bitinf-real-model/qwen2.5-0.5b-instruct-q4_k_m.gguf")
            });
        let tokenizer_dir = std::env::var("BITINF_REAL_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/bitinf-real-model/tokenizer"));
        if !model_path.is_file() {
            eprintln!(
                "skipping live test: model file not present at {}",
                model_path.display()
            );
            return;
        }
        let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load real tokenizer");
        let mut engine = ModelInferenceEngine::load(&model_path).expect("load real model");
        let config = engine.config().clone();
        eprintln!("real model config: {config:?}");
        assert_eq!(config.backend, ModelBackendKind::Dense);
        assert_eq!(config.architecture, "qwen2");
        assert_eq!(config.vocab_size, 151936);
        assert_eq!(config.d_model, 896);
        assert_eq!(config.n_layers, 24);
        assert_eq!(config.n_heads, 14);
        assert_eq!(config.n_kv_heads, 2);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.ffn_dim, 4864);

        let prompt = "<|im_start|>user\nWhat is 2+2? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n";
        let prompt_ids = tokenizer.encode(prompt, true).expect("encode chat prompt");
        eprintln!(
            "prompt tokens: {} ids {:?}...",
            prompt_ids.len(),
            &prompt_ids[..prompt_ids.len().min(12)]
        );
        let params = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let mut streamed = Vec::new();
        let output = engine
            .generate_from_token_ids(
                &prompt_ids,
                &params,
                |token_id| {
                    let bytes = tokenizer.token_bytes(token_id)?;
                    Ok(String::from_utf8_lossy(&bytes).into_owned())
                },
                |token_id, _delta| {
                    streamed.push(token_id);
                    true
                },
            )
            .expect("real greedy generation");
        let text = tokenizer
            .decode(&output.generated_token_ids)
            .expect("decode generated ids");
        eprintln!("generated ids: {:?}", output.generated_token_ids);
        eprintln!("finish: {:?}", output.finish_reason);
        eprintln!("text: {text:?}");
        assert_eq!(streamed, output.generated_token_ids);
        assert!(!output.generated_token_ids.is_empty());
        assert!(output.generated_token_ids.len() <= 24);
        let lower = text.to_lowercase();
        assert!(
            lower.contains('4') || lower.contains("four"),
            "expected a coherent 2+2 answer, got {text:?}"
        );
        eprintln!(
            "real model cache position after generation: {}",
            engine.cache_len()
        );
    }

    #[test]
    #[ignore = "requires the local Qwen2.5-0.5B-Instruct Q4_K_M GGUF and tokenizer files"]
    fn live_qwen2_5_extended_prompts_sampling_stops_cancel_long_context_and_timing() {
        let model_path = std::env::var("BITINF_REAL_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from("/tmp/bitinf-real-model/qwen2.5-0.5b-instruct-q4_k_m.gguf")
            });
        let tokenizer_dir = std::env::var("BITINF_REAL_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/bitinf-real-model/tokenizer"));
        if !model_path.is_file() {
            eprintln!(
                "skipping live test: model file not present at {}",
                model_path.display()
            );
            return;
        }
        let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load real tokenizer");
        let load_started = std::time::Instant::now();
        let mut engine = ModelInferenceEngine::load(&model_path).expect("load real model");
        let load_elapsed = load_started.elapsed();
        eprintln!(
            "timing load: {} ms (config {:?})",
            load_elapsed.as_millis(),
            engine.config().architecture
        );

        let render = |user: &str| {
            format!(
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            )
        };
        let greedy = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };

        // Math prompt: deterministic greedy answer, also compared with llama.cpp.
        let math_prompt = render("What is 2+2? Answer in one short sentence.");
        let math_ids = tokenizer.encode(&math_prompt, true).expect("encode math");
        let math_started = std::time::Instant::now();
        let (math_out, math_text, math_streamed) =
            live_generate(&mut engine, &tokenizer, &math_ids, &greedy).expect("math generation");
        let math_elapsed = math_started.elapsed();
        eprintln!(
            "math: prompt_tokens={} generated_ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            math_ids.len(),
            math_out.generated_token_ids,
            math_text,
            math_out.finish_reason,
            math_elapsed.as_millis(),
            math_out.generated_tokens as f64 / math_elapsed.as_secs_f64().max(1e-6)
        );
        assert_eq!(math_streamed, math_out.generated_token_ids);
        assert_eq!(math_text, "2+2 equals 4.");
        assert_eq!(
            math_out.finish_reason,
            ModelFinishReason::StopToken { token_id: 151645 }
        );

        // Coding prompt.
        let coding_prompt =
            render("Write a Rust function that adds two integers. Reply with only the code.");
        let coding_ids = tokenizer
            .encode(&coding_prompt, true)
            .expect("encode coding");
        let coding_started = std::time::Instant::now();
        let (coding_out, coding_text, _) =
            live_generate(&mut engine, &tokenizer, &coding_ids, &greedy)
                .expect("coding generation");
        let coding_elapsed = coding_started.elapsed();
        eprintln!(
            "coding: prompt_tokens={} generated_ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            coding_ids.len(),
            coding_out.generated_token_ids,
            coding_text,
            coding_out.finish_reason,
            coding_elapsed.as_millis(),
            coding_out.generated_tokens as f64 / coding_elapsed.as_secs_f64().max(1e-6)
        );
        assert!(!coding_out.generated_token_ids.is_empty());
        let coding_lower = coding_text.to_lowercase();
        assert!(
            coding_lower.contains("fn")
                || coding_lower.contains("add")
                || coding_lower.contains("rust"),
            "coding output should look like a Rust answer: {coding_text:?}"
        );

        // CJK prompt.
        let cjk_prompt = render("请用一句话解释什么是量子纠缠。");
        let cjk_ids = tokenizer.encode(&cjk_prompt, true).expect("encode cjk");
        let cjk_started = std::time::Instant::now();
        let (cjk_out, cjk_text, _) =
            live_generate(&mut engine, &tokenizer, &cjk_ids, &greedy).expect("cjk generation");
        let cjk_elapsed = cjk_started.elapsed();
        eprintln!(
            "cjk: prompt_tokens={} generated_ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            cjk_ids.len(),
            cjk_out.generated_token_ids,
            cjk_text,
            cjk_out.finish_reason,
            cjk_elapsed.as_millis(),
            cjk_out.generated_tokens as f64 / cjk_elapsed.as_secs_f64().max(1e-6)
        );
        assert!(!cjk_out.generated_token_ids.is_empty());
        assert!(
            cjk_text.chars().any(|character| character as u32 > 0x2E80),
            "CJK prompt should produce CJK text: {cjk_text:?}"
        );

        // Greedy token/text comparison against llama.cpp (same rendered prompt).
        let llama_completion = Path::new("/opt/homebrew/bin/llama-completion");
        if llama_completion.is_file() {
            let reference = std::process::Command::new(llama_completion)
                .args([
                    "-m",
                    &model_path.to_string_lossy(),
                    "-p",
                    &math_prompt,
                    "-n",
                    "24",
                    "--temp",
                    "0",
                    "--seed",
                    "0",
                    "-c",
                    "512",
                    "-no-cnv",
                    "--no-display-prompt",
                ])
                .output()
                .expect("run llama-completion");
            assert!(
                reference.status.success(),
                "llama-completion failed: {}",
                String::from_utf8_lossy(&reference.stderr)
            );
            let raw_reference = String::from_utf8_lossy(&reference.stdout);
            let reference_text = raw_reference
                .trim()
                .trim_end_matches("[end of text]")
                .trim()
                .to_string();
            eprintln!("llama-completion math text: {reference_text:?}");
            assert_eq!(reference_text, math_text);
        } else {
            eprintln!("skipping llama-completion comparison: binary not present");
        }

        // Sampled generation with a fixed seed must be deterministic inside BitInf.
        let sampling = SamplerConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            seed: 1234,
            ..SamplerConfig::default()
        };
        let sampled = ModelGenerateParams {
            max_new_tokens: 16,
            stop_token_ids: vec![151645, 151643],
            sampling,
            ..ModelGenerateParams::default()
        };
        let sample1_started = std::time::Instant::now();
        let (sample1, sample1_text, _) =
            live_generate(&mut engine, &tokenizer, &math_ids, &sampled).expect("sample run 1");
        let sample1_elapsed = sample1_started.elapsed();
        let sample2_started = std::time::Instant::now();
        let (sample2, sample2_text, _) =
            live_generate(&mut engine, &tokenizer, &math_ids, &sampled).expect("sample run 2");
        let sample2_elapsed = sample2_started.elapsed();
        eprintln!(
            "sampled seed=1234: run1_ids={:?} run1_text={:?} run1_ms={} tok_per_s={:.2}; run2_ids={:?} run2_text={:?} run2_ms={}",
            sample1.generated_token_ids,
            sample1_text,
            sample1_elapsed.as_millis(),
            sample1.generated_tokens as f64 / sample1_elapsed.as_secs_f64().max(1e-6),
            sample2.generated_token_ids,
            sample2_text,
            sample2_elapsed.as_millis()
        );
        assert_eq!(sample1.generated_token_ids, sample2.generated_token_ids);
        assert_eq!(sample1_text, sample2_text);

        // Stop string: the deterministic math answer contains ".".
        let stop_string = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            stop_strings: vec![".".to_string()],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let (stop_out, stop_text, _) =
            live_generate(&mut engine, &tokenizer, &math_ids, &stop_string).expect("stop string");
        eprintln!(
            "stop string '.': ids={:?} text={:?} finish={:?}",
            stop_out.generated_token_ids, stop_text, stop_out.finish_reason
        );
        assert_eq!(
            stop_out.finish_reason,
            ModelFinishReason::StopString {
                matched: ".".to_string()
            }
        );
        // The stop string token is in generated_token_ids (and decodes to the
        // full text), while only text before the match is emitted.
        assert_eq!(stop_out.text, "2+2 equals 4");
        assert_eq!(stop_text, "2+2 equals 4.");

        // Cancellation through the callback (first token kept) and pre-cancel flag.
        let mut seen = Vec::new();
        let cancelled = engine
            .generate_from_token_ids(
                &math_ids,
                &greedy,
                |token_id| {
                    let bytes = tokenizer.token_bytes(token_id)?;
                    Ok(String::from_utf8_lossy(&bytes).into_owned())
                },
                |token_id, _delta| {
                    seen.push(token_id);
                    false
                },
            )
            .expect("callback cancellation");
        eprintln!(
            "cancel callback: ids={:?} finish={:?}",
            cancelled.generated_token_ids, cancelled.finish_reason
        );
        assert_eq!(cancelled.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(seen, cancelled.generated_token_ids);
        assert_eq!(seen.len(), 1);

        let flag = CancelFlag::new();
        flag.cancel();
        let pre_cancelled = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            cancel: Some(flag),
            ..ModelGenerateParams::default()
        };
        let pre_cancelled_out = engine
            .generate_from_token_ids(
                &math_ids,
                &pre_cancelled,
                |token_id| Ok(format!("{token_id}")),
                |_, _| true,
            )
            .expect("pre-cancel");
        assert!(pre_cancelled_out.generated_token_ids.is_empty());
        assert_eq!(
            pre_cancelled_out.finish_reason,
            ModelFinishReason::Cancelled
        );
        assert_eq!(engine.cache_len(), 0);

        // Long-ish prompt (>= 512 prompt tokens) with a short decode.
        let mut long_user = String::new();
        let long_ids = loop {
            long_user.push_str("The quick brown fox jumps over the lazy dog. ");
            let ids = tokenizer
                .encode(&render(&long_user), true)
                .expect("encode long prompt");
            if ids.len() >= 516 {
                break ids;
            }
        };
        assert!(
            long_ids.len() >= 512,
            "long prompt token count {}",
            long_ids.len()
        );
        let long_params = ModelGenerateParams {
            max_new_tokens: 2,
            stop_token_ids: vec![151645, 151643],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let long_started = std::time::Instant::now();
        let (long_out, long_text, _) =
            live_generate(&mut engine, &tokenizer, &long_ids, &long_params)
                .expect("long generated");
        let long_elapsed = long_started.elapsed();
        eprintln!(
            "long prompt: prompt_tokens={} generated_ids={:?} text={:?} finish={:?} elapsed_ms={} prompt_tok_per_s={:.2}",
            long_ids.len(),
            long_out.generated_token_ids,
            long_text,
            long_out.finish_reason,
            long_elapsed.as_millis(),
            long_ids.len() as f64 / long_elapsed.as_secs_f64().max(1e-6)
        );
        assert_eq!(long_out.prompt_tokens, long_ids.len());
        assert!(!long_out.generated_token_ids.is_empty());
        assert!(long_out.generated_tokens <= 2);
    }

    #[test]
    #[ignore = "requires the local Qwen3-0.6B Q8_0 GGUF and tokenizer files"]
    fn live_qwen3_0_6b_q8_0_thinking_qk_norm_greedy_sampling_and_stops() {
        let model_path = std::env::var("BITINF_QWEN3_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/bitinf-real-model-qwen3/Qwen3-0.6B-Q8_0.gguf"));
        let tokenizer_dir = std::env::var("BITINF_QWEN3_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/bitinf-real-model-qwen3/tokenizer"));
        if !model_path.is_file() {
            eprintln!(
                "skipping live Qwen3 test: model not present at {}",
                model_path.display()
            );
            return;
        }

        // Confirm the fixture really contains Q8_0 quantized tensors and that
        // the dense Qwen3 path loads per-head q/k RMSNorm weights.
        let header = bitinf_control::gguf::GgufFile::from_path(&model_path).expect("gguf header");
        let q8_tensors = header
            .tensors
            .iter()
            .filter(|tensor| tensor.ggml_type_name() == Some("Q8_0"))
            .count();
        eprintln!(
            "Qwen3 GGUF: {} tensors, {} Q8_0",
            header.tensors.len(),
            q8_tensors
        );
        assert!(q8_tensors > 0, "expected Q8_0 tensors in Qwen3 fixture");

        let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load Qwen3 tokenizer");
        let load_started = std::time::Instant::now();
        let mut engine = ModelInferenceEngine::load(&model_path).expect("load Qwen3 model");
        eprintln!(
            "Qwen3 load: {} ms; config={:?}; has_qk_norm={}",
            load_started.elapsed().as_millis(),
            engine.config(),
            engine
                .dense_forward()
                .expect("Qwen3 uses dense ModelForward")
                .config()
                .has_qk_norm
        );
        assert_eq!(engine.config().architecture, "qwen3");
        assert_eq!(engine.config().backend, ModelBackendKind::Dense);
        assert!(
            engine
                .dense_forward()
                .expect("dense Qwen3")
                .config()
                .has_qk_norm,
            "Qwen3 must exercise the per-head q/k RMSNorm path"
        );

        let render = |user: &str, thinking_disabled: bool| {
            let suffix = if thinking_disabled {
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            } else {
                "<|im_start|>assistant\n"
            };
            format!("<|im_start|>user\n{user}<|im_end|>\n{suffix}")
        };

        let no_think_prompt = render("What is 2+2? Answer in one short sentence.", true);
        let no_think_ids = tokenizer
            .encode(&no_think_prompt, true)
            .expect("encode Qwen3 no-think prompt");
        eprintln!(
            "Qwen3 no-think prompt tokens={} tail={:?}",
            no_think_ids.len(),
            &no_think_ids[no_think_ids.len().saturating_sub(5)..]
        );
        let greedy = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let math_started = std::time::Instant::now();
        let (math_out, math_text, math_streamed) =
            live_generate(&mut engine, &tokenizer, &no_think_ids, &greedy)
                .expect("Qwen3 no-think generation");
        let math_elapsed = math_started.elapsed();
        eprintln!(
            "Qwen3 no-think greedy: ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            math_out.generated_token_ids,
            math_text,
            math_out.finish_reason,
            math_elapsed.as_millis(),
            math_out.generated_tokens as f64 / math_elapsed.as_secs_f64().max(1e-6)
        );
        assert_eq!(math_streamed, math_out.generated_token_ids);
        assert!(!math_out.generated_token_ids.is_empty());
        assert!(math_text.contains('4'), "Qwen3 math answer: {math_text:?}");

        // Greedy token/text comparison against llama.cpp for the same prompt.
        let llama_completion = Path::new("/opt/homebrew/bin/llama-completion");
        if llama_completion.is_file() {
            let reference = std::process::Command::new(llama_completion)
                .args([
                    "-m",
                    &model_path.to_string_lossy(),
                    "-p",
                    &no_think_prompt,
                    "-n",
                    "24",
                    "--temp",
                    "0",
                    "--seed",
                    "0",
                    "-c",
                    "512",
                    "-no-cnv",
                    "--no-display-prompt",
                ])
                .output()
                .expect("run llama-completion");
            assert!(
                reference.status.success(),
                "llama-completion failed: {}",
                String::from_utf8_lossy(&reference.stderr)
            );
            let raw_reference = String::from_utf8_lossy(&reference.stdout);
            let reference_text = raw_reference
                .trim()
                .trim_end_matches("[end of text]")
                .trim()
                .to_string();
            eprintln!("llama-completion Qwen3 no-think text: {reference_text:?}");
            assert_eq!(reference_text, math_text);
        } else {
            eprintln!("skipping llama-completion comparison: binary not present");
        }

        // Default Qwen3 chat-template prompt (thinking enabled).
        let think_prompt = render("What is 2+2? Answer in one short sentence.", false);
        let think_ids = tokenizer
            .encode(&think_prompt, true)
            .expect("encode Qwen3 thinking prompt");
        let think_started = std::time::Instant::now();
        let (think_out, think_text, _) =
            live_generate(&mut engine, &tokenizer, &think_ids, &greedy)
                .expect("Qwen3 thinking generation");
        let think_elapsed = think_started.elapsed();
        eprintln!(
            "Qwen3 thinking greedy: ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            think_out.generated_token_ids,
            think_text,
            think_out.finish_reason,
            think_elapsed.as_millis(),
            think_out.generated_tokens as f64 / think_elapsed.as_secs_f64().max(1e-6)
        );
        assert!(!think_out.generated_token_ids.is_empty());
        assert!(
            think_text.contains("<think>"),
            "default Qwen3 template should enter thinking mode: {think_text:?}"
        );

        // Sampled generation with a fixed seed is deterministic within BitInf.
        let sampling = SamplerConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            seed: 1234,
            ..SamplerConfig::default()
        };
        let sampled = ModelGenerateParams {
            max_new_tokens: 16,
            stop_token_ids: vec![151645, 151643],
            sampling,
            ..ModelGenerateParams::default()
        };
        let (sample1, sample1_text, _) =
            live_generate(&mut engine, &tokenizer, &no_think_ids, &sampled)
                .expect("Qwen3 sampled run 1");
        let (sample2, sample2_text, _) =
            live_generate(&mut engine, &tokenizer, &no_think_ids, &sampled)
                .expect("Qwen3 sampled run 2");
        eprintln!(
            "Qwen3 sampled seed=1234: run1_ids={:?} run1_text={:?}; run2_ids={:?} run2_text={:?}",
            sample1.generated_token_ids, sample1_text, sample2.generated_token_ids, sample2_text
        );
        assert_eq!(sample1.generated_token_ids, sample2.generated_token_ids);
        assert_eq!(sample1_text, sample2_text);

        // Stop string ("." is in the deterministic answer).
        let stop_string = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            stop_strings: vec![".".to_string()],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let (stop_out, stop_decoded, _) =
            live_generate(&mut engine, &tokenizer, &no_think_ids, &stop_string)
                .expect("Qwen3 stop string");
        eprintln!(
            "Qwen3 stop string '.': ids={:?} decoded={:?} emitted_text={:?} finish={:?}",
            stop_out.generated_token_ids, stop_decoded, stop_out.text, stop_out.finish_reason
        );
        assert_eq!(
            stop_out.finish_reason,
            ModelFinishReason::StopString {
                matched: ".".to_string()
            }
        );
        assert_eq!(stop_out.text, math_text.trim_end_matches('.'));

        // Stop token and cancellation.
        let (stop_token_out, stop_token_text, _) =
            live_generate(&mut engine, &tokenizer, &no_think_ids, &greedy)
                .expect("Qwen3 stop token");
        eprintln!(
            "Qwen3 stop token: finish={:?} text={:?}",
            stop_token_out.finish_reason, stop_token_text
        );
        assert_eq!(
            stop_token_out.finish_reason,
            ModelFinishReason::StopToken { token_id: 151645 }
        );

        let mut seen = Vec::new();
        let cancelled = engine
            .generate_from_token_ids(
                &no_think_ids,
                &greedy,
                |token_id| {
                    let bytes = tokenizer.token_bytes(token_id)?;
                    Ok(String::from_utf8_lossy(&bytes).into_owned())
                },
                |token_id, _delta| {
                    seen.push(token_id);
                    false
                },
            )
            .expect("Qwen3 callback cancellation");
        eprintln!(
            "Qwen3 cancel callback: ids={:?} finish={:?}",
            cancelled.generated_token_ids, cancelled.finish_reason
        );
        assert_eq!(cancelled.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(seen, cancelled.generated_token_ids);
        assert_eq!(seen.len(), 1);

        let flag = CancelFlag::new();
        flag.cancel();
        let pre_cancelled = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![151645, 151643],
            cancel: Some(flag),
            ..ModelGenerateParams::default()
        };
        let pre_cancelled_out = engine
            .generate_from_token_ids(
                &no_think_ids,
                &pre_cancelled,
                |token_id| Ok(format!("{token_id}")),
                |_, _| true,
            )
            .expect("Qwen3 pre-cancel");
        assert!(pre_cancelled_out.generated_token_ids.is_empty());
        assert_eq!(
            pre_cancelled_out.finish_reason,
            ModelFinishReason::Cancelled
        );
        assert_eq!(engine.cache_len(), 0);
    }

    #[test]
    #[ignore = "requires the local SmolLM2-135M-Instruct Q4_K_M GGUF and tokenizer files"]
    fn live_smollm2_135m_q4_k_m_greedy_sampling_stops_cancel_and_timing() {
        let model_path = std::env::var("BITINF_SMOLLM2_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from("/tmp/bitinf-real-model-smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf")
            });
        let tokenizer_dir = std::env::var("BITINF_SMOLLM2_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp/bitinf-real-model-smollm2/tokenizer"));
        if !model_path.is_file() {
            eprintln!(
                "skipping live SmolLM2 test: model not present at {}",
                model_path.display()
            );
            return;
        }

        let header = bitinf_control::gguf::GgufFile::from_path(&model_path).expect("gguf header");
        let q4 = header
            .tensors
            .iter()
            .filter(|tensor| tensor.ggml_type_name() == Some("Q4_K"))
            .count();
        let q5 = header
            .tensors
            .iter()
            .filter(|tensor| tensor.ggml_type_name() == Some("Q5_K"))
            .count();
        let q6 = header
            .tensors
            .iter()
            .filter(|tensor| tensor.ggml_type_name() == Some("Q6_K"))
            .count();
        eprintln!(
            "SmolLM2 GGUF: {} tensors; Q4_K={} Q5_K={} Q6_K={}",
            header.tensors.len(),
            q4,
            q5,
            q6
        );
        let mut type_counts: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        for tensor in &header.tensors {
            if let Some(name) = tensor.ggml_type_name() {
                *type_counts.entry(name).or_default() += 1;
            }
        }
        eprintln!("SmolLM2 tensor types: {type_counts:?}");
        assert!(q4 + q5 + q6 > 0, "expected Q4_K_M quantized tensors");

        let tokenizer = Tokenizer::from_dir(&tokenizer_dir).expect("load SmolLM2 tokenizer");
        let load_started = std::time::Instant::now();
        let mut engine = ModelInferenceEngine::load(&model_path).expect("load SmolLM2 model");
        eprintln!(
            "SmolLM2 load: {} ms; config={:?}",
            load_started.elapsed().as_millis(),
            engine.config()
        );
        assert_eq!(engine.config().architecture, "llama");
        assert_eq!(engine.config().backend, ModelBackendKind::Dense);

        let prompt = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWhat is 2+2? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n";
        let prompt_ids = tokenizer
            .encode(prompt, true)
            .expect("encode SmolLM2 prompt");
        eprintln!(
            "SmolLM2 prompt tokens={} tail={:?}",
            prompt_ids.len(),
            &prompt_ids[prompt_ids.len().saturating_sub(6)..]
        );
        let greedy = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![2, 0],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let math_started = std::time::Instant::now();
        let (math_out, math_text, math_streamed) =
            live_generate(&mut engine, &tokenizer, &prompt_ids, &greedy)
                .expect("SmolLM2 greedy generation");
        let math_elapsed = math_started.elapsed();
        eprintln!(
            "SmolLM2 greedy: ids={:?} text={:?} finish={:?} elapsed_ms={} tok_per_s={:.2}",
            math_out.generated_token_ids,
            math_text,
            math_out.finish_reason,
            math_elapsed.as_millis(),
            math_out.generated_tokens as f64 / math_elapsed.as_secs_f64().max(1e-6)
        );
        assert_eq!(math_streamed, math_out.generated_token_ids);
        assert!(!math_out.generated_token_ids.is_empty());
        assert!(
            math_text.contains('4'),
            "SmolLM2 math answer: {math_text:?}"
        );

        let llama_completion = Path::new("/opt/homebrew/bin/llama-completion");
        if llama_completion.is_file() {
            let reference = std::process::Command::new(llama_completion)
                .args([
                    "-m",
                    &model_path.to_string_lossy(),
                    "-p",
                    prompt,
                    "-n",
                    "24",
                    "--temp",
                    "0",
                    "--seed",
                    "0",
                    "-c",
                    "512",
                    "-no-cnv",
                    "--no-display-prompt",
                ])
                .output()
                .expect("run llama-completion");
            assert!(
                reference.status.success(),
                "llama-completion failed: {}",
                String::from_utf8_lossy(&reference.stderr)
            );
            let raw_reference = String::from_utf8_lossy(&reference.stdout);
            let reference_text = raw_reference
                .trim()
                .trim_end_matches("[end of text]")
                .trim()
                .to_string();
            eprintln!("llama-completion SmolLM2 text: {reference_text:?}");
            assert_eq!(reference_text, math_text);
        } else {
            eprintln!("skipping llama-completion comparison: binary not present");
        }

        let sampling = SamplerConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            seed: 1234,
            ..SamplerConfig::default()
        };
        let sampled = ModelGenerateParams {
            max_new_tokens: 16,
            stop_token_ids: vec![2, 0],
            sampling,
            ..ModelGenerateParams::default()
        };
        let (sample1, sample1_text, _) =
            live_generate(&mut engine, &tokenizer, &prompt_ids, &sampled)
                .expect("SmolLM2 sampled run 1");
        let (sample2, sample2_text, _) =
            live_generate(&mut engine, &tokenizer, &prompt_ids, &sampled)
                .expect("SmolLM2 sampled run 2");
        eprintln!(
            "SmolLM2 sampled seed=1234: run1_ids={:?} run1_text={:?}; run2_ids={:?} run2_text={:?}",
            sample1.generated_token_ids, sample1_text, sample2.generated_token_ids, sample2_text
        );
        assert_eq!(sample1.generated_token_ids, sample2.generated_token_ids);
        assert_eq!(sample1_text, sample2_text);

        let stop_string = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![2, 0],
            stop_strings: vec![".".to_string()],
            sampling: SamplerConfig::default(),
            ..ModelGenerateParams::default()
        };
        let (stop_out, stop_decoded, _) =
            live_generate(&mut engine, &tokenizer, &prompt_ids, &stop_string)
                .expect("SmolLM2 stop string");
        eprintln!(
            "SmolLM2 stop string '.': ids={:?} decoded={:?} emitted={:?} finish={:?}",
            stop_out.generated_token_ids, stop_decoded, stop_out.text, stop_out.finish_reason
        );
        assert_eq!(
            stop_out.finish_reason,
            ModelFinishReason::StopString {
                matched: ".".to_string()
            }
        );
        assert_eq!(stop_out.text, math_text.trim_end_matches('.'));

        let (stop_token_out, stop_token_text, _) =
            live_generate(&mut engine, &tokenizer, &prompt_ids, &greedy)
                .expect("SmolLM2 stop token");
        eprintln!(
            "SmolLM2 stop token: finish={:?} text={:?}",
            stop_token_out.finish_reason, stop_token_text
        );
        assert_eq!(
            stop_token_out.finish_reason,
            ModelFinishReason::StopToken { token_id: 2 }
        );

        let mut seen = Vec::new();
        let cancelled = engine
            .generate_from_token_ids(
                &prompt_ids,
                &greedy,
                |token_id| {
                    let bytes = tokenizer.token_bytes(token_id)?;
                    Ok(String::from_utf8_lossy(&bytes).into_owned())
                },
                |token_id, _delta| {
                    seen.push(token_id);
                    false
                },
            )
            .expect("SmolLM2 callback cancellation");
        eprintln!(
            "SmolLM2 cancel callback: ids={:?} finish={:?}",
            cancelled.generated_token_ids, cancelled.finish_reason
        );
        assert_eq!(cancelled.finish_reason, ModelFinishReason::Cancelled);
        assert_eq!(seen, cancelled.generated_token_ids);
        assert_eq!(seen.len(), 1);

        let flag = CancelFlag::new();
        flag.cancel();
        let pre_cancelled = ModelGenerateParams {
            max_new_tokens: 24,
            stop_token_ids: vec![2, 0],
            cancel: Some(flag),
            ..ModelGenerateParams::default()
        };
        let pre_cancelled_out = engine
            .generate_from_token_ids(
                &prompt_ids,
                &pre_cancelled,
                |token_id| Ok(format!("{token_id}")),
                |_, _| true,
            )
            .expect("SmolLM2 pre-cancel");
        assert!(pre_cancelled_out.generated_token_ids.is_empty());
        assert_eq!(
            pre_cancelled_out.finish_reason,
            ModelFinishReason::Cancelled
        );
        assert_eq!(engine.cache_len(), 0);
    }

    #[test]
    fn pack_directory_detection_prefers_explicit_then_nearest_packs_dir() {
        let root = TempDir::new("packs");
        let model_dir = root.path().join("models").join("Qwen4-Test");
        fs::create_dir_all(&model_dir).expect("create model dir");
        let model_path = model_dir.join("Qwen4-Test-Q4.gguf");
        fs::write(&model_path, b"fixture").expect("write fake model");

        assert_eq!(
            resolve_pack_directory(&model_path, None).expect("no pack"),
            None
        );

        // Root-level `packs/<lowercase-name>`.
        let root_pack = root.path().join("packs").join("qwen4-test");
        fs::create_dir_all(&root_pack).expect("create root pack");
        fs::write(root_pack.join("dense.bin"), b"dense").expect("dense");
        fs::write(root_pack.join("native_experts.txt"), b"experts").expect("experts");
        assert_eq!(
            resolve_pack_directory(&model_path, None).expect("root pack"),
            Some(root_pack.clone())
        );

        // A nearer `models/<NAME>/packs/<name>` wins over the root pack.
        let sibling_pack = model_dir.join("packs").join("qwen4-test");
        fs::create_dir_all(&sibling_pack).expect("create sibling pack");
        fs::write(sibling_pack.join("dense.bin"), b"dense").expect("dense");
        fs::write(sibling_pack.join("index.txt"), b"index").expect("index");
        assert_eq!(
            resolve_pack_directory(&model_path, None).expect("sibling pack"),
            Some(sibling_pack)
        );

        // Explicit pack override.
        let explicit = root.path().join("explicit-pack");
        fs::create_dir_all(&explicit).expect("create explicit pack");
        fs::write(explicit.join("dense.bin"), b"dense").expect("dense");
        fs::write(explicit.join("native_experts.txt"), b"experts").expect("experts");
        assert_eq!(
            resolve_pack_directory(&model_path, Some(&explicit)).expect("explicit pack"),
            Some(explicit.clone())
        );

        // Invalid explicit directories are typed errors, never a silent GGUF fallback.
        let error = resolve_pack_directory(&model_path, Some(&root.path().join("missing")))
            .expect_err("missing explicit pack");
        assert!(matches!(error, ModelInferenceError::Pack(_)));
        let error = resolve_pack_directory(&model_path, Some(model_dir.as_path()))
            .expect_err("incomplete explicit pack");
        assert!(matches!(error, ModelInferenceError::Pack(_)));

        // A model inside the pack directory itself is detected.
        let direct_model = explicit.join("model.gguf");
        assert_eq!(
            resolve_pack_directory(&direct_model, None).expect("direct pack"),
            Some(explicit)
        );
    }
}
