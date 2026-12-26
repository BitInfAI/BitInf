//! CPU inference orchestration: prompt prefill, incremental token generation,
//! KV-cached toy transformer forward and deterministic sampling.
//!
//! # Scope and integration with sibling modules
//!
//! At the time this slice was written, `crate::model`, `crate::forward` and
//! `crate::sampler` were still module placeholders. This file therefore
//! defines the minimal interfaces needed by the orchestration loop, and
//! documents where they should move when those modules land:
//!
//! * [`TokenForwardModel`] is the forward contract. [`InferenceEngine`] only
//!   needs `vocab_size`, `context_length`, `reset_cache` and `forward_token`
//!   (one token appended to the model's KV cache, returning the next-token
//!   logits). When `forward.rs`/`model.rs` provide a real model, implement this
//!   trait for it (or wrap it in an adapter); no caller of
//!   [`InferenceEngine::generate_tokens`] needs to change.
//! * [`Sampler`] is the sampling contract (`sample(&mut self, logits)`). When
//!   `sampler.rs` lands, move this implementation there and re-export it (or
//!   adapt the new sampler to the same [`SamplingParams`] fields). The toy
//!   implementation here is deterministic for a given seed and is unit tested
//!   against fixed logits.
//! * [`ToyTransformer`] is a small single-sequence CPU transformer built on
//!   [`crate::tensors::matvec`] (F32 weight matrices) with a real per-layer
//!   K/V cache. It is a correctness/reference model for tests, not a
//!   performance path: no GPU kernels, quantization-aware activations batch
//!   decoding or parallel attention are implemented.
//!
//! `generate_tokens` validates the prompt/params, prefills the prompt through
//! the model cache, then repeatedly samples a token, emits it through the
//! callback and feeds it back for the next logits. It supports `max_new`,
//! stop-token termination, an explicit [`CancelFlag`], a callback returning
//! `false` to cancel, and context-length termination. Engine/model failures
//! are returned as [`InferenceError`]; cancellation is a normal
//! [`FinishReason::Cancelled`] outcome with the tokens emitted so far.
//!
//! Stop tokens are not emitted: if the sampler picks one, generation ends with
//! [`FinishReason::Stop`] and neither the callback nor `GenerateOutput::tokens`
//! receives that stop token. A token returned with callback `true` is already
//! in `GenerateOutput::tokens`; if the callback returns `false` (or the
//! callback sets the cancel flag), that token is kept and the finish reason is
//! `Cancelled`.

use std::cmp::Ordering;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Arc;

use crate::tensors::{matvec, DType, Tensor, TensorError};

/// A cloneable cancellation flag shared between a caller and a generation
/// loop. Cancellation is checked before prefill work that can be skipped, and
/// before every subsequent token.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag {
    cancelled: Arc<AtomicBool>,
}

impl CancelFlag {
    /// Create an un-cancelled flag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Idempotent and visible to every clone.
    pub fn cancel(&self) {
        self.cancelled.store(true, AtomicOrdering::SeqCst);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(AtomicOrdering::SeqCst)
    }
}

/// Errors from model validation, forward execution or generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferenceError {
    /// A tensor operation or shape validation failed.
    Tensor(TensorError),
    /// The model configuration or its weight shapes are inconsistent.
    InvalidConfig(String),
    /// A prompt or generated token id is outside the vocabulary.
    InvalidTokenId { token_id: u32, vocab_size: usize },
    /// The prompt token id list is empty.
    EmptyPrompt,
    /// `max_new_tokens` is zero.
    InvalidMaxNewTokens,
    /// A sampling parameter or a logits vector is invalid.
    InvalidSampling(String),
    /// The prompt itself is longer than the model's context.
    PromptTooLong {
        prompt_tokens: usize,
        context_length: usize,
    },
    /// A direct `forward_token` call would exceed the KV-cache context.
    ContextFull {
        position: usize,
        context_length: usize,
    },
    /// A richer backend (for example a loaded-model forward) failed; the
    /// message carries that backend's typed error.
    Backend(String),
}

impl fmt::Display for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(f, "tensor operation failed: {error}"),
            Self::InvalidConfig(message) => write!(f, "invalid model configuration: {message}"),
            Self::InvalidTokenId {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token id {token_id} is outside the vocabulary of {vocab_size} tokens"
            ),
            Self::EmptyPrompt => write!(f, "the prompt must contain at least one token id"),
            Self::InvalidMaxNewTokens => write!(f, "max_new_tokens must be at least 1"),
            Self::InvalidSampling(message) => write!(f, "invalid sampling parameters: {message}"),
            Self::PromptTooLong {
                prompt_tokens,
                context_length,
            } => write!(
                f,
                "the prompt has {prompt_tokens} tokens, longer than the context length {context_length}"
            ),
            Self::ContextFull {
                position,
                context_length,
            } => write!(
                f,
                "the KV cache is full at position {position} (context length {context_length})"
            ),
            Self::Backend(message) => write!(f, "model backend failed: {message}"),
        }
    }
}

impl std::error::Error for InferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for InferenceError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// Sampling controls. `temperature == 0` (or any non-positive value) means
/// greedy argmax; positive temperatures sample from the peaked/top-k/top-p
/// distribution using the deterministic RNG seeded by `seed`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    /// Keep at most this many highest-logit candidates. `Some(0)` is
    /// rejected; use `None` for no top-k cut.
    pub top_k: Option<usize>,
    /// Nucleus threshold in `(0, 1]`; `None` means no nucleus cut.
    pub top_p: Option<f32>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            seed: 0,
        }
    }
}

/// Minimal deterministic SplitMix64 generator; no external RNG dependency.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 24 bits of precision (exact in f32).
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 / (1u32 << 24) as f32
    }
}

/// Toy model sampler: greedy or temperature + top-k + top-p with a seeded
/// deterministic RNG. See the module docs for extraction to `sampler.rs`.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    rng: SplitMix64,
}

impl Sampler {
    /// Validate sampling parameters and seed a fresh sampler.
    pub fn new(params: SamplingParams) -> Result<Self, InferenceError> {
        if !params.temperature.is_finite() || params.temperature < 0.0 {
            return Err(InferenceError::InvalidSampling(format!(
                "temperature must be finite and non-negative, got {}",
                params.temperature
            )));
        }
        if params.top_k == Some(0) {
            return Err(InferenceError::InvalidSampling(
                "top_k must be at least 1 when set".to_string(),
            ));
        }
        if let Some(top_p) = params.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                return Err(InferenceError::InvalidSampling(format!(
                    "top_p must be in (0, 1], got {top_p}"
                )));
            }
        }
        let rng = SplitMix64::new(params.seed);
        Ok(Self { params, rng })
    }

    /// The validated parameters this sampler was built with.
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Sample one token id from next-token logits.
    ///
    /// Logits must be non-empty and finite. Greedy mode breaks ties toward the
    /// lowest token id. Sampling is deterministic for a given seed and call
    /// sequence; equal scores are ordered by token id before top-k/top-p so
    /// the candidate set is stable across platforms.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, InferenceError> {
        if logits.is_empty() {
            return Err(InferenceError::InvalidSampling(
                "cannot sample from empty logits".to_string(),
            ));
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(InferenceError::InvalidSampling(
                "logits must be finite".to_string(),
            ));
        }

        if self.params.temperature == 0.0 {
            let mut best = 0usize;
            for (index, &value) in logits.iter().enumerate().skip(1) {
                if value > logits[best] {
                    best = index;
                }
            }
            return Ok(best as u32);
        }

        let mut candidates: Vec<usize> = (0..logits.len()).collect();
        candidates.sort_by(|&left, &right| {
            logits[right]
                .partial_cmp(&logits[left])
                .unwrap_or(Ordering::Equal)
                .then(left.cmp(&right))
        });
        if let Some(top_k) = self.params.top_k {
            candidates.truncate(top_k.min(candidates.len()));
        }

        let max = candidates
            .iter()
            .map(|&index| logits[index])
            .fold(f32::NEG_INFINITY, f32::max);
        let temperature = self.params.temperature;
        let mut weights: Vec<f32> = candidates
            .iter()
            .map(|&index| ((logits[index] - max) / temperature).exp())
            .collect();
        let total: f32 = weights.iter().sum();

        if let Some(top_p) = self.params.top_p {
            let mut cumulative = 0.0f32;
            let mut keep = weights.len();
            for (position, weight) in weights.iter().enumerate() {
                cumulative += weight / total;
                if cumulative >= top_p {
                    keep = position + 1;
                    break;
                }
            }
            weights.truncate(keep);
        }

        let retained: f32 = weights.iter().sum();
        let mut draw = self.rng.next_f32() * retained;
        for (position, weight) in weights.iter().enumerate() {
            if draw < *weight {
                return Ok(candidates[position] as u32);
            }
            draw -= *weight;
        }
        // Floating-point rounding can leave `draw` a hair above the last
        // weight; the last retained candidate is the deterministic fallback.
        candidates
            .last()
            .map(|&index| index as u32)
            .ok_or_else(|| InferenceError::InvalidSampling("no sampling candidates".to_string()))
    }
}

/// Generation controls for one `generate_tokens` call.
#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Maximum number of new tokens to emit (must be at least 1).
    pub max_new_tokens: usize,
    /// Token ids that end generation without being emitted.
    pub stop_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    /// Optional shared cancellation flag checked between steps.
    pub cancel: Option<CancelFlag>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1,
            stop_tokens: Vec::new(),
            sampling: SamplingParams::default(),
            cancel: None,
        }
    }
}

/// Why token generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A sampled token was in `stop_tokens`; it was not emitted.
    Stop,
    /// `max_new_tokens` tokens were emitted.
    MaxNew,
    /// The prompt plus generated tokens reached the model context length.
    ContextLength,
    /// The cancel flag was set or the token callback returned `false`.
    Cancelled,
}

/// Result of a completed or cancelled generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOutput {
    /// Generated tokens in emission order (excluding a stop token).
    pub tokens: Vec<u32>,
    pub finish_reason: FinishReason,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// Minimal forward contract consumed by [`InferenceEngine`].
///
/// `forward_token` must append `token_id` to the model's KV cache and return
/// the logits for the next position. `reset_cache` must clear all cached
/// positions; `InferenceEngine::generate_tokens` calls it before every
/// request. A real `forward.rs`/`model.rs` implementation can implement this
/// trait without changing the orchestration code.
pub trait TokenForwardModel {
    /// Vocabulary size; every prompt/local token id must be below it, and
    /// `forward_token` returns this many logits.
    fn vocab_size(&self) -> usize;
    /// Maximum number of positions (prompt + generated) the cache accepts.
    fn context_length(&self) -> usize;
    /// Drop all cached K/V positions.
    fn reset_cache(&mut self);
    /// Append one token to the cache and return next-token logits.
    fn forward_token(&mut self, token_id: u32) -> Result<Vec<f32>, InferenceError>;

    /// Append all prompt tokens and return the final token's logits.
    ///
    /// The default implementation calls [`Self::forward_token`] for every
    /// token (the sequential reference path). Models with a batched prefill
    /// may override this while keeping identical output and cache state.
    fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>, InferenceError> {
        let mut logits = Vec::new();
        for &token_id in prompt_ids {
            logits = self.forward_token(token_id)?;
        }
        Ok(logits)
    }
}

/// Orchestrates prefill + incremental decode over a [`TokenForwardModel`].
#[derive(Debug, Clone)]
pub struct InferenceEngine<M = ToyTransformer> {
    model: M,
}

impl<M: TokenForwardModel> InferenceEngine<M> {
    /// Wrap a token forward model.
    pub fn new(model: M) -> Self {
        Self { model }
    }

    /// Borrow the wrapped model (cache state included).
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Mutably borrow the wrapped model.
    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// Run prefill for `prompt_ids` and generate up to `params.max_new_tokens`
    /// tokens, calling `on_token` for each emitted token.
    ///
    /// `on_token` returns `true` to continue and `false` to cancel; a `false`
    /// result keeps the token just delivered in [`GenerateOutput::tokens`] and
    /// finishes with [`FinishReason::Cancelled`]. The model's KV cache is
    /// reset before prefill, so repeated calls do not share context. The cache
    /// retains the prompt plus all but a not-yet-forwarded final token (for
    /// example on `MaxNew`/stop/cancel the last emitted token may not have
    /// been appended yet).
    ///
    /// Validation order: empty prompt, `max_new_tokens == 0`, token ids,
    /// prompt length, then sampling parameters. No model state is reset until
    /// validation succeeds.
    pub fn generate_tokens<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        mut on_token: F,
    ) -> Result<GenerateOutput, InferenceError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(InferenceError::EmptyPrompt);
        }
        if params.max_new_tokens == 0 {
            return Err(InferenceError::InvalidMaxNewTokens);
        }
        let vocab_size = self.model.vocab_size();
        for &token_id in prompt_ids {
            if token_id as usize >= vocab_size {
                return Err(InferenceError::InvalidTokenId {
                    token_id,
                    vocab_size,
                });
            }
        }
        let context_length = self.model.context_length();
        if prompt_ids.len() > context_length {
            return Err(InferenceError::PromptTooLong {
                prompt_tokens: prompt_ids.len(),
                context_length,
            });
        }
        // Validate the sampler before touching the model cache.
        let mut sampler = Sampler::new(params.sampling.clone())?;
        if params
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.is_cancelled())
        {
            self.model.reset_cache();
            return Ok(GenerateOutput {
                tokens: Vec::new(),
                finish_reason: FinishReason::Cancelled,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: 0,
            });
        }

        self.model.reset_cache();
        let mut logits = self.model.prefill_tokens(prompt_ids)?;
        if logits.len() != vocab_size {
            return Err(InferenceError::InvalidConfig(format!(
                "forward returned {} logits for a vocabulary of {vocab_size}",
                logits.len()
            )));
        }

        let mut tokens = Vec::new();
        let finish_reason = loop {
            if params
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.is_cancelled())
            {
                break FinishReason::Cancelled;
            }
            if tokens.len() >= params.max_new_tokens {
                break FinishReason::MaxNew;
            }
            if prompt_ids.len().saturating_add(tokens.len()) >= context_length {
                break FinishReason::ContextLength;
            }

            let token_id = sampler.sample(&logits)?;
            if params.stop_tokens.contains(&token_id) {
                break FinishReason::Stop;
            }
            tokens.push(token_id);
            let keep_going = on_token(token_id);
            if !keep_going
                || params
                    .cancel
                    .as_ref()
                    .is_some_and(|flag| flag.is_cancelled())
            {
                break FinishReason::Cancelled;
            }
            if tokens.len() >= params.max_new_tokens {
                break FinishReason::MaxNew;
            }
            if prompt_ids.len().saturating_add(tokens.len()) >= context_length {
                break FinishReason::ContextLength;
            }
            // Feed the emitted token back so the next sample sees one more
            // cached position; the KV cache avoids recomputing the prefix.
            logits = self.model.forward_token(token_id)?;
            if logits.len() != vocab_size {
                return Err(InferenceError::InvalidConfig(format!(
                    "forward returned {} logits for a vocabulary of {vocab_size}",
                    logits.len()
                )));
            }
        };

        Ok(GenerateOutput {
            generated_tokens: tokens.len(),
            tokens,
            finish_reason,
            prompt_tokens: prompt_ids.len(),
        })
    }
}

/// Configuration of the toy transformer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToyTransformerConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub rms_norm_eps: f32,
}

impl ToyTransformerConfig {
    fn validate(&self) -> Result<(), InferenceError> {
        if self.vocab_size == 0 {
            return Err(InferenceError::InvalidConfig(
                "vocab_size must be positive".to_string(),
            ));
        }
        if self.context_length == 0 {
            return Err(InferenceError::InvalidConfig(
                "context_length must be positive".to_string(),
            ));
        }
        if self.d_model == 0 {
            return Err(InferenceError::InvalidConfig(
                "d_model must be positive".to_string(),
            ));
        }
        if self.n_layers == 0 {
            return Err(InferenceError::InvalidConfig(
                "n_layers must be positive".to_string(),
            ));
        }
        if self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return Err(InferenceError::InvalidConfig(format!(
                "n_heads ({}) must divide d_model ({})",
                self.n_heads, self.d_model
            )));
        }
        if self.ffn_dim == 0 {
            return Err(InferenceError::InvalidConfig(
                "ffn_dim must be positive".to_string(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferenceError::InvalidConfig(
                "rms_norm_eps must be finite and positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// Weights of one toy transformer block. All matrices are F32 `Tensor`s whose
/// shapes are validated by [`ToyTransformer::new`].
#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    /// RMSNorm scale for the attention input, length `d_model`.
    pub attn_norm: Vec<f32>,
    /// Query projection `[d_model, d_model]`.
    pub wq: Tensor,
    /// Key projection `[d_model, d_model]`.
    pub wk: Tensor,
    /// Value projection `[d_model, d_model]`.
    pub wv: Tensor,
    /// Output projection `[d_model, d_model]`.
    pub wo: Tensor,
    /// RMSNorm scale for the feed-forward input, length `d_model`.
    pub ffn_norm: Vec<f32>,
    /// Up projection `[ffn_dim, d_model]` followed by ReLU.
    pub w_gate: Tensor,
    /// Down projection `[d_model, ffn_dim]`.
    pub w_down: Tensor,
}

/// Complete toy transformer weights.
#[derive(Debug, Clone)]
pub struct TransformerWeights {
    /// Token embedding table `[vocab_size, d_model]` (F32).
    pub token_embedding: Tensor,
    /// One entry per transformer layer; length must equal `n_layers`.
    pub layers: Vec<TransformerLayerWeights>,
    /// Final RMSNorm scale, length `d_model`.
    pub final_norm: Vec<f32>,
    /// LM head `[vocab_size, d_model]` (F32).
    pub lm_head: Tensor,
}

#[derive(Debug, Clone, Default)]
struct KvCache {
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
    len: usize,
}

impl KvCache {
    fn new(layers: usize) -> Self {
        Self {
            keys: vec![Vec::new(); layers],
            values: vec![Vec::new(); layers],
            len: 0,
        }
    }

    fn clear(&mut self) {
        for layer in &mut self.keys {
            layer.clear();
        }
        for layer in &mut self.values {
            layer.clear();
        }
        self.len = 0;
    }
}

/// A tiny single-sequence CPU transformer with a real per-layer KV cache.
///
/// Forward semantics (all deterministic f32 scalar accumulation in ascending
/// order): token embedding lookup, then for each layer RMSNorm -> Q/K/V
/// projections -> causal multi-head self-attention over the cached K/V ->
/// output projection + residual -> RMSNorm -> ReLU feed-forward -> residual.
/// Final RMSNorm and the LM head produce `[vocab_size]` logits. The transformer
/// has no biases, dropout or RoPE.
#[derive(Debug, Clone)]
pub struct ToyTransformer {
    config: ToyTransformerConfig,
    token_embedding: Vec<f32>,
    layers: Vec<TransformerLayerWeights>,
    final_norm: Vec<f32>,
    lm_head: Tensor,
    cache: KvCache,
}

impl ToyTransformer {
    /// Validate the configuration and weight shapes, extract the embedding
    /// table and create an empty KV cache.
    pub fn new(
        config: ToyTransformerConfig,
        weights: TransformerWeights,
    ) -> Result<Self, InferenceError> {
        config.validate()?;
        if weights.layers.len() != config.n_layers {
            return Err(InferenceError::InvalidConfig(format!(
                "n_layers is {} but {} layer weight sets were supplied",
                config.n_layers,
                weights.layers.len()
            )));
        }
        require_f32_shape(
            &weights.token_embedding,
            &[config.vocab_size, config.d_model],
            "token_embedding",
        )?;
        require_f32_shape(
            &weights.lm_head,
            &[config.vocab_size, config.d_model],
            "lm_head",
        )?;
        if weights.final_norm.len() != config.d_model {
            return Err(InferenceError::InvalidConfig(format!(
                "final_norm has {} values, expected d_model={}",
                weights.final_norm.len(),
                config.d_model
            )));
        }
        require_finite("final_norm", &weights.final_norm)?;
        for (index, layer) in weights.layers.iter().enumerate() {
            if layer.attn_norm.len() != config.d_model {
                return Err(InferenceError::InvalidConfig(format!(
                    "layer {index} attn_norm has {} values, expected d_model={}",
                    layer.attn_norm.len(),
                    config.d_model
                )));
            }
            require_finite(&format!("layer {index} attn_norm"), &layer.attn_norm)?;
            if layer.ffn_norm.len() != config.d_model {
                return Err(InferenceError::InvalidConfig(format!(
                    "layer {index} ffn_norm has {} values, expected d_model={}",
                    layer.ffn_norm.len(),
                    config.d_model
                )));
            }
            require_finite(&format!("layer {index} ffn_norm"), &layer.ffn_norm)?;
            require_f32_shape(
                &layer.wq,
                &[config.d_model, config.d_model],
                &format!("layer {index} wq"),
            )?;
            require_f32_shape(
                &layer.wk,
                &[config.d_model, config.d_model],
                &format!("layer {index} wk"),
            )?;
            require_f32_shape(
                &layer.wv,
                &[config.d_model, config.d_model],
                &format!("layer {index} wv"),
            )?;
            require_f32_shape(
                &layer.wo,
                &[config.d_model, config.d_model],
                &format!("layer {index} wo"),
            )?;
            require_f32_shape(
                &layer.w_gate,
                &[config.ffn_dim, config.d_model],
                &format!("layer {index} w_gate"),
            )?;
            require_f32_shape(
                &layer.w_down,
                &[config.d_model, config.ffn_dim],
                &format!("layer {index} w_down"),
            )?;
        }

        let token_embedding = weights.token_embedding.dequantize_to_f32()?.into_vec();
        let cache = KvCache::new(config.n_layers);
        Ok(Self {
            config,
            token_embedding,
            layers: weights.layers,
            final_norm: weights.final_norm,
            lm_head: weights.lm_head,
            cache,
        })
    }

    /// The validated model configuration.
    pub fn config(&self) -> &ToyTransformerConfig {
        &self.config
    }

    /// Number of positions currently held in the KV cache.
    pub fn cache_len(&self) -> usize {
        self.cache.len
    }

    /// Clear the KV cache; the next token starts at position zero.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Number of cached positions per layer (each should equal `cache_len`).
    pub fn cache_layer_lengths(&self) -> Vec<usize> {
        self.cache.keys.iter().map(Vec::len).collect()
    }

    fn forward_impl(&mut self, token_id: u32) -> Result<Vec<f32>, InferenceError> {
        let vocab_size = self.config.vocab_size;
        if token_id as usize >= vocab_size {
            return Err(InferenceError::InvalidTokenId {
                token_id,
                vocab_size,
            });
        }
        let position = self.cache.len;
        if position >= self.config.context_length {
            return Err(InferenceError::ContextFull {
                position,
                context_length: self.config.context_length,
            });
        }

        let d_model = self.config.d_model;
        let n_heads = self.config.n_heads;
        let head_dim = d_model / n_heads;
        let eps = self.config.rms_norm_eps;
        let mut x = self.token_embedding
            [token_id as usize * d_model..(token_id as usize + 1) * d_model]
            .to_vec();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&x, &layer.attn_norm, eps);
            let query = matvec(&layer.wq, &normed)?.into_vec();
            let key = matvec(&layer.wk, &normed)?.into_vec();
            let value = matvec(&layer.wv, &normed)?.into_vec();
            let layer_keys = &mut self.cache.keys[layer_index];
            let layer_values = &mut self.cache.values[layer_index];
            layer_keys.push(key.clone());
            layer_values.push(value.clone());
            let attention = attention_forward(&query, layer_keys, layer_values, n_heads, head_dim);
            let projected = matvec(&layer.wo, &attention)?.into_vec();
            for (slot, value) in x.iter_mut().zip(projected) {
                *slot += value;
            }

            let normed = rms_norm(&x, &layer.ffn_norm, eps);
            let gate = matvec(&layer.w_gate, &normed)?.into_vec();
            let gate: Vec<f32> = gate
                .into_iter()
                .map(|value| if value > 0.0 { value } else { 0.0 })
                .collect();
            let down = matvec(&layer.w_down, &gate)?.into_vec();
            for (slot, value) in x.iter_mut().zip(down) {
                *slot += value;
            }
        }

        let normed = rms_norm(&x, &self.final_norm, eps);
        let logits = matvec(&self.lm_head, &normed)?.into_vec();
        self.cache.len = position + 1;
        Ok(logits)
    }
}

impl TokenForwardModel for ToyTransformer {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn context_length(&self) -> usize {
        self.config.context_length
    }

    fn reset_cache(&mut self) {
        self.clear_cache();
    }

    fn forward_token(&mut self, token_id: u32) -> Result<Vec<f32>, InferenceError> {
        match self.forward_impl(token_id) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                // A failed forward may have appended only some layers'
                // K/V vectors; drop the partial state so the next call is safe.
                self.clear_cache();
                Err(error)
            }
        }
    }
}

fn require_f32_shape(tensor: &Tensor, shape: &[usize], name: &str) -> Result<(), InferenceError> {
    if tensor.dtype() != DType::F32 {
        return Err(InferenceError::InvalidConfig(format!(
            "{name} must be F32, got {:?}",
            tensor.dtype()
        )));
    }
    if tensor.shape() != shape {
        return Err(InferenceError::InvalidConfig(format!(
            "{name} has shape {:?}, expected {shape:?}",
            tensor.shape()
        )));
    }
    Ok(())
}

fn require_finite(name: &str, values: &[f32]) -> Result<(), InferenceError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InferenceError::InvalidConfig(format!(
            "{name} contains a non-finite value"
        )));
    }
    Ok(())
}

fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_square = input.iter().map(|&value| value * value).sum::<f32>() / input.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(&value, &weight)| value * scale * weight)
        .collect()
}

fn attention_forward(
    query: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let d_model = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; d_model];
    for head in 0..n_heads {
        let start = head * head_dim;
        let end = start + head_dim;
        let mut scores = Vec::with_capacity(keys.len());
        for key in keys {
            let mut dot = 0.0f32;
            for (&q, &k) in query[start..end].iter().zip(&key[start..end]) {
                dot += q * k;
            }
            scores.push(dot * scale);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
        let total: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= total;
        }
        for (weight, value) in weights.iter().zip(values) {
            for (slot, &value) in output[start..end].iter_mut().zip(&value[start..end]) {
                *slot += *weight * value;
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(rows: usize, cols: usize, values: Vec<f32>) -> Tensor {
        Tensor::from_f32([rows, cols], values).expect("tensor shape")
    }

    fn zeros(rows: usize, cols: usize) -> Tensor {
        Tensor::zeros_f32([rows, cols]).expect("zero tensor")
    }

    fn ones(len: usize) -> Vec<f32> {
        vec![1.0; len]
    }

    fn config(context_length: usize) -> ToyTransformerConfig {
        ToyTransformerConfig {
            vocab_size: 6,
            context_length,
            d_model: 6,
            n_layers: 1,
            n_heads: 2,
            ffn_dim: 6,
            rms_norm_eps: 1e-5,
        }
    }

    /// Identity token embedding and LM head with zero transformer matrices.
    /// After RMSNorm the logits peak at the current token id, so greedy
    /// decoding repeats the last token deterministically.
    fn identity_weights(config: ToyTransformerConfig) -> TransformerWeights {
        let d = config.d_model;
        let identity: Vec<f32> = (0..d * d)
            .map(|index| if index / d == index % d { 1.0 } else { 0.0 })
            .collect();
        let layer = TransformerLayerWeights {
            attn_norm: ones(d),
            wq: zeros(d, d),
            wk: zeros(d, d),
            wv: zeros(d, d),
            wo: zeros(d, d),
            ffn_norm: ones(d),
            w_gate: zeros(config.ffn_dim, d),
            w_down: zeros(d, config.ffn_dim),
        };
        TransformerWeights {
            token_embedding: tensor(d, d, identity.clone()),
            layers: vec![layer; config.n_layers],
            final_norm: ones(d),
            lm_head: tensor(d, d, identity),
        }
    }

    fn identity_model(context_length: usize) -> ToyTransformer {
        let config = config(context_length);
        ToyTransformer::new(config, identity_weights(config)).expect("valid toy model")
    }

    fn next_random(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6
    }

    fn random_matrix(rows: usize, cols: usize, state: &mut u64) -> Tensor {
        let values = (0..rows * cols)
            .map(|_| next_random(state))
            .collect::<Vec<_>>();
        tensor(rows, cols, values)
    }

    fn deterministic_weights(config: ToyTransformerConfig) -> TransformerWeights {
        let d = config.d_model;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let layer = TransformerLayerWeights {
            attn_norm: ones(d),
            wq: random_matrix(d, d, &mut state),
            wk: random_matrix(d, d, &mut state),
            wv: random_matrix(d, d, &mut state),
            wo: random_matrix(d, d, &mut state),
            ffn_norm: ones(d),
            w_gate: random_matrix(config.ffn_dim, d, &mut state),
            w_down: random_matrix(d, config.ffn_dim, &mut state),
        };
        TransformerWeights {
            token_embedding: random_matrix(config.vocab_size, d, &mut state),
            layers: vec![layer],
            final_norm: ones(d),
            lm_head: random_matrix(config.vocab_size, d, &mut state),
        }
    }

    #[test]
    fn greedy_generation_emits_incrementally_and_uses_the_kv_cache() {
        let mut engine = InferenceEngine::new(identity_model(8));
        let params = GenerateParams {
            max_new_tokens: 3,
            ..GenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_tokens(&[2], &params, |token| {
                emitted.push(token);
                true
            })
            .expect("generation succeeds");

        assert_eq!(output.tokens, vec![2, 2, 2]);
        assert_eq!(emitted, output.tokens);
        assert_eq!(output.prompt_tokens, 1);
        assert_eq!(output.generated_tokens, 3);
        assert_eq!(output.finish_reason, FinishReason::MaxNew);
        // Prefill (1) plus the two tokens fed back for the next logits; the
        // final emitted token did not need another forward pass.
        assert_eq!(engine.model().cache_len(), 3);
        assert_eq!(engine.model().cache_layer_lengths(), vec![3]);
    }

    #[test]
    fn stop_token_is_not_emitted_and_ends_generation() {
        let mut engine = InferenceEngine::new(identity_model(8));
        let params = GenerateParams {
            max_new_tokens: 5,
            stop_tokens: vec![2],
            ..GenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_tokens(&[2], &params, |token| {
                emitted.push(token);
                true
            })
            .expect("generation succeeds");
        assert!(output.tokens.is_empty());
        assert!(emitted.is_empty());
        assert_eq!(output.finish_reason, FinishReason::Stop);
        assert_eq!(output.generated_tokens, 0);
        // Prefill happened, but the stop token was never fed back.
        assert_eq!(engine.model().cache_len(), 1);
    }

    #[test]
    fn context_length_terminates_generation_before_exceeding_the_cache() {
        let mut engine = InferenceEngine::new(identity_model(3));
        let params = GenerateParams {
            max_new_tokens: 5,
            ..GenerateParams::default()
        };
        let output = engine
            .generate_tokens(&[0, 1], &params, |_| true)
            .expect("generation succeeds");
        assert_eq!(output.tokens, vec![1]);
        assert_eq!(output.finish_reason, FinishReason::ContextLength);
        assert_eq!(engine.model().cache_len(), 2);

        let full_prompt = engine
            .generate_tokens(&[0, 1, 2], &params, |_| true)
            .expect("full prompt is valid");
        assert!(full_prompt.tokens.is_empty());
        assert_eq!(full_prompt.finish_reason, FinishReason::ContextLength);
    }

    #[test]
    fn cancellation_flag_and_callback_false_stop_generation() {
        let mut engine = InferenceEngine::new(identity_model(8));
        let params = GenerateParams {
            max_new_tokens: 5,
            ..GenerateParams::default()
        };
        let output = engine
            .generate_tokens(&[3], &params, |_| false)
            .expect("callback cancel is a normal outcome");
        assert_eq!(output.tokens, vec![3]);
        assert_eq!(output.finish_reason, FinishReason::Cancelled);

        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let params = GenerateParams {
            max_new_tokens: 5,
            cancel: Some(cancelled),
            ..GenerateParams::default()
        };
        let mut emitted = Vec::new();
        let output = engine
            .generate_tokens(&[3], &params, |token| {
                emitted.push(token);
                true
            })
            .expect("pre-cancelled generation succeeds");
        assert!(output.tokens.is_empty());
        assert!(emitted.is_empty());
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
        // A pre-cancelled request skips prefill and leaves an empty cache.
        assert_eq!(engine.model().cache_len(), 0);

        let flag = CancelFlag::new();
        let callback_flag = flag.clone();
        let params = GenerateParams {
            max_new_tokens: 5,
            cancel: Some(flag),
            ..GenerateParams::default()
        };
        let output = engine
            .generate_tokens(&[3], &params, |_| {
                callback_flag.cancel();
                true
            })
            .expect("flag cancel is a normal outcome");
        assert_eq!(output.tokens, vec![3]);
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
    }

    #[test]
    fn sampler_is_deterministic_and_honors_greedy_top_k_and_top_p() {
        let logits = [0.0f32, 3.0, 2.0, -1.0];
        let mut greedy = Sampler::new(SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        })
        .expect("valid greedy params");
        assert_eq!(greedy.sample(&logits).expect("greedy sample"), 1);

        let params = SamplingParams {
            temperature: 0.7,
            top_k: Some(2),
            top_p: None,
            seed: 42,
        };
        let mut first = Sampler::new(params.clone()).expect("valid sampling params");
        let mut second = Sampler::new(params).expect("same sampling params");
        let run_first: Vec<u32> = (0..32)
            .map(|_| first.sample(&logits).expect("sample"))
            .collect();
        let run_second: Vec<u32> = (0..32)
            .map(|_| second.sample(&logits).expect("sample"))
            .collect();
        assert_eq!(run_first, run_second);
        assert!(run_first.iter().all(|&token| token == 1 || token == 2));

        let mut nucleus = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: None,
            top_p: Some(0.5),
            seed: 7,
        })
        .expect("valid nucleus params");
        for _ in 0..32 {
            assert_eq!(
                nucleus.sample(&[0.0, 10.0, 9.0]).expect("nucleus sample"),
                1
            );
        }

        assert!(matches!(
            Sampler::new(SamplingParams {
                temperature: -1.0,
                ..SamplingParams::default()
            }),
            Err(InferenceError::InvalidSampling(_))
        ));
        assert!(matches!(
            Sampler::new(SamplingParams {
                top_p: Some(0.0),
                ..SamplingParams::default()
            }),
            Err(InferenceError::InvalidSampling(_))
        ));
        assert!(matches!(
            greedy.sample(&[0.0, f32::NAN]),
            Err(InferenceError::InvalidSampling(_))
        ));
    }

    #[test]
    fn toy_transformer_logits_are_deterministic_with_kv_cache() {
        let config = config(8);
        let weights = deterministic_weights(config);
        let mut first = ToyTransformer::new(config, weights.clone()).expect("valid weights");
        let mut second = ToyTransformer::new(config, weights).expect("same weights");

        let mut logits_first = Vec::new();
        let mut logits_second = Vec::new();
        for token in [1u32, 2, 3] {
            logits_first = first.forward_token(token).expect("forward");
            logits_second = second.forward_token(token).expect("forward");
            assert_eq!(logits_first.len(), config.vocab_size);
            assert!(logits_first.iter().all(|value| value.is_finite()));
        }
        assert_eq!(logits_first, logits_second);
        assert_eq!(first.cache_len(), 3);
        assert_eq!(first.cache_layer_lengths(), vec![3]);

        first.clear_cache();
        assert_eq!(first.cache_len(), 0);
        let mut replayed = Vec::new();
        for token in [1u32, 2, 3] {
            replayed = first.forward_token(token).expect("forward");
        }
        assert_eq!(replayed, logits_first);
        assert_eq!(first.cache_len(), 3);
    }

    #[test]
    fn invalid_configuration_prompt_and_forward_errors_are_typed() {
        let config = config(8);
        let mut weights = identity_weights(config);
        weights.layers.clear();
        assert!(matches!(
            ToyTransformer::new(config, weights),
            Err(InferenceError::InvalidConfig(_))
        ));

        let mut weights = identity_weights(config);
        weights.token_embedding = zeros(5, config.d_model);
        assert!(matches!(
            ToyTransformer::new(config, weights),
            Err(InferenceError::InvalidConfig(_))
        ));

        let mut engine = InferenceEngine::new(identity_model(8));
        let params = GenerateParams::default();
        assert!(matches!(
            engine.generate_tokens(&[], &params, |_| true),
            Err(InferenceError::EmptyPrompt)
        ));
        assert!(matches!(
            engine.generate_tokens(&[6], &params, |_| true),
            Err(InferenceError::InvalidTokenId {
                token_id: 6,
                vocab_size: 6
            })
        ));
        let zero_tokens = GenerateParams {
            max_new_tokens: 0,
            ..GenerateParams::default()
        };
        assert!(matches!(
            engine.generate_tokens(&[1], &zero_tokens, |_| true),
            Err(InferenceError::InvalidMaxNewTokens)
        ));
        assert!(matches!(
            engine.generate_tokens(&[1, 2, 3, 4, 5, 0, 1, 2, 3], &params, |_| true),
            Err(InferenceError::PromptTooLong { .. })
        ));

        let mut model = identity_model(8);
        for _ in 0..8 {
            model.forward_token(1).expect("within context");
        }
        assert!(matches!(
            model.forward_token(1),
            Err(InferenceError::ContextFull { .. })
        ));
        // The failed forward resets the cache, so a fresh call starts clean.
        assert_eq!(model.cache_len(), 0);
        model.forward_token(1).expect("cache was reset");
    }
}
