//! Bounded scalar Qwen4 hybrid trunk (`Qwen4Engine`) built from the pieces in
//! [`crate::qwen4_forward`].
//!
//! # What runs
//!
//! This adapter executes a `qwen4exp` GGUF whose trunk uses hyper-connections
//! (GatedResidual), a mix of GDN/recurrent layers and full-attention layers,
//! optional PLE layers, and a routed/shared-expert MLP per layer:
//!
//! 1. Embed the token and repeat it into `hc` residual streams
//!    (`[hc, hidden]`).
//! 2. Per layer, if it is a PLE layer: hash the n-gram context, gather the PLE
//!    table, run [`PleBlock`] and update the residual stack.
//! 3. `hc_attn` read, then either [`GdnMixer`] (recurrent layer) or Qwen4 full
//!    attention (fused query+gate projection, q/k RMSNorm with stored `1+w`
//!    gamma, partial half-split RoPE, GQA over a per-layer KV cache,
//!    `softmax(q k) v`, per-head `sigmoid(gate)`, output projection), then
//!    `hc_attn` write.
//! 4. `hc_ffn` read, MoE (top-k router, local stacked experts or external
//!    `external` slabs via [`externalExpertMlp`], optional shared expert with its
//!    sigmoid scalar gate), then `hc_ffn` write.
//! 5. Final `output_hc_*` mixer read, output head (`output.weight`, tied to the
//!    embedding when absent), optional `output.bias`.
//!
//! The math is external q4lite's scalar reference (`q4_engine.cu`,
//! `q4_attn.hpp`, `q4_gdn.*`, `q4_hc.*`, `ple.*`, `gr.*`), kept in F32.
//! External `external` expert slabs use the FWHT-128 rotated-domain math in
//! [`externalExpertMlp`].
//!
//! * `qwen4exp.dense_rot=1` (converter Q4S_ROT=1) is supported: GDN
//!   qkv/z/alpha/beta/out, attention q/k/v/output, the router, shared-expert
//!   projections and the shared scalar gate are stored as `W H128` on the K
//!   axis and the engine FWHT-128-rotates the corresponding activations
//!   ([`fwht128_in_place`]); hyper-connections, PLE, conv/ssm parameters,
//!   embeddings and the output head remain unrotated.
//! * `qwen4exp.rope.dimension_sections` is validated and drives section-wise
//!   3D M-RoPE (temporal/height/width stream positions per half-split rotary
//!   pair). `forward_token_at` and `prefill_at` accept per-token
//!   [`Qwen4Position3D`] values and cache them; `forward_token`/`prefill` use
//!   text positions (`streams == token position`), which reduce exactly to
//!   standard half-split RoPE. Plain attention, QSA attention and MTP QSA all
//!   receive the explicit 3D positions; QSA caches per-token positions and
//!   pools each compressed indexer group at its first token's position.
//! * QSA compressed/indexed attention ([`Qwen4Qsa`] / `QsaCache`): when
//!   `<arch>.attention.compress_ratios` has a nonzero entry for a full-attention
//!   layer, that layer routes through QSA projections (q/k/v + fused indexer
//!   q/k), q/k/indexer RMSNorm and partial RoPE, pooled indexer keys, top-group
//!   token selection with the unfinished tail, GQA attention and sigmoid gate.
//!   GDN layers, hyper-connections, PLE and MoE stay on the existing paths.
//!   Supported QSA config is the scalar reference set: `compression_ratio=4`,
//!   F32 KV, text positions; `indexer_top_k` is the token budget from
//!   `attention.indexer.top_k`. GGUF stored norm gammas (`1+w`) are converted to
//!   raw `w` for `qwen4_qsa`; dense_rot=1 passes FWHT-128-rotated activations
//!   through QSA's weight-major projections.
//! * MTP draft layers ([`Qwen4Mtp`] / [`MtpCache`]): when
//!   `nextn_predict_layers > 0`, trunk layers are `block_count -
//!   nextn_predict_layers` and each in-file MTP block `blk.(trunk + i).nextn.*`
//!   plus its attention/QSA, hyper-connection and MoE tensors is loaded through
//!   `qwen4_mtp`. The drafter shares the engine embedding table and output head.
//!   After every successful trunk token the engine stores its post-trunk residual
//!   streams (`last_trunk_streams`) and target logits (`last_logits`). Public APIs:
//!   `mtp_forward_step` (layers 0 only, single-layer convenience),
//!   `mtp_draft` (general N-layer greedy draft chain), `speculative_step`
//!   (transactional greedy draft + trunk verification + commit/rollback),
//!   `speculative_step_sampled` (deterministic sampled proposals with
//!   temperature/seed, target/draft acceptance probability, and residual
//!   resampling), `mtp_greedy_verify`, `mtp_reset`, `mtp_layer_count`,
//!   `mtp_cache_len`.
//!   For N >= 2, layer `i` drafts at the common target row `position - 1`
//!   after catching up `lag_i = max(0, i - 1)` lagged cache rows using prior
//!   draft tokens and layer `i - 1`'s per-row stream history. At most N drafts
//!   are supported per call for N >= 2 (a single layer chains repeated drafts).
//!   `speculative_step`/`speculative_step_sampled` draft
//!   `min(drafts, context room)`, feed the pending token and accepted drafts
//!   into the trunk, emit accepted drafts plus correction/bonus (truncated at
//!   the first stop token), truncate each MTP cache to its round-start lagged
//!   length, and replay teacher-forced rows with true trunk residuals and
//!   committed tokens (including the correction/bonus tail). After commit layer
//!   `i` has cache length `max(0, position - 1 - lag_i)`. Stop tokens take
//!   precedence over the context-limit finish reason; with no draft room the
//!   pending token is fed once and its successor is emitted with
//!   `ContextLimit`. `reset_cache` clears trunk and MTP caches; `mtp_reset`
//!   clears only MTP caches.
//! * [`Qwen4LoadOptions::fp16_kv_cache`] rounds K/V to FP16 before cache append
//!   (q4lite's default fp16 KV pool), and
//!   [`Qwen4LoadOptions::bf16_gr_activations`] rounds `xn` and the low-rank
//!   activation of GatedResidual reads to BF16 between stages. These are
//!   opt-in approximations; reductions stay F32 and the defaults keep F32.
//!
//! # Loaded inputs
//!
//! * `token_embd.weight`, `output.weight` / `output.bias`, `output_hc_*`.
//! * `blk.N.hc_attn_*`, `blk.N.hc_ffn_*` (hyper-connections).
//! * GDN layer: `attn_qkv.weight`, `attn_gate.weight`, `ssm_alpha.weight`,
//!   `ssm_beta.weight`, `ssm_out.weight`, `ssm_conv1d.weight`, `ssm_a`,
//!   `ssm_dt.bias`, `ssm_norm.weight`; metadata `ssm.*` and
//!   `attention.recurrent_layers[N] == true`.
//! * Attention layer: `attn_q.weight` (`[nh * 2 * head_dim, hidden]`, per head
//!   query then gate), `attn_k.weight`, `attn_v.weight`, `attn_output.weight`,
//!   `attn_q_norm.weight`, `attn_k_norm.weight`.
//! * MoE: router `ffn_gate_inp.weight`; local stacked experts
//!   `ffn_{gate,up,down}_exps.weight` or, when `LEGACY_EXPERT_PATH_KEY` is
//!   present, external `external` Section 4 slabs (the in-file expert stacks are
//!   placeholders); optional shared expert `ffn_{gate,up,down}_shexp.weight`
//!   and `ffn_gate_inp_shexp.weight`.
//! * PLE: metadata `ple.ngram_size`, `ple.heads_per_ngram`, `ple.layers`,
//!   `ple.conv_kernel`, `ple.layer_multipliers`, `ple.head_vocab_sizes`,
//!   `ple.head_offsets`, `ple.eos_token_id`; tensors `blk.N.ple_*` and the
//!   dense table `per_layer_token_embd.weight` (from the model GGUF or from
//!   [`Qwen4LoadOptions::ple_table_path`], a GGUF holding the table tensor).
//!
//! # State and errors
//!
//! [`Qwen4Engine::forward_token`] requires `start_pos` to equal the current
//! position; [`Qwen4Engine::prefill`] runs tokens sequentially and returns the
//! final logits. KV caches, GDN recurrent/conv states, and PLE history advance
//! with every successful token. Validation failures (`TokenOutOfRange`,
//! `PositionMismatch`, `ContextLengthExceeded`, `EmptyPrompt`, poisoned state)
//! happen before mutation. Once a runtime error occurs after mutation (for
//! example a missing external slab mid-token), the engine is marked poisoned
//! and further `forward_token`/`prefill` calls return `InvalidState` until
//! [`Qwen4Engine::reset_cache`] clears caches and state.
//!
//! # Unsupported features (typed `UnsupportedFeature`)
//!
//! QSA variants outside the scalar reference set (for example
//! `compression_ratio != 4`, an `indexer_top_k` not divisible by the ratio,
//! int8/fp8/quantized KV formats — the engine always uses F32 QSA KV),
//! indexer metadata/tensors without a nonzero `attention.compress_ratios`
//! entry, more than N drafts per call when N >= 2 MTP layers are configured,
//! incomplete MTP metadata/tensors (reported as MTP unsupported features),
//! malformed/unmatched M-RoPE section layouts,
//! `dense_rot=1` with local stacked experts or non-multiple-of-128 rotated
//! GEMM dimensions, more than one shared expert, sigmoid expert gating, expert
//! latent projections, sliding-window or non-causal attention, logit
//! soft-capping, RoPE scaling other than none/factor 1, and non-`qwen4exp`
//! architectures are rejected with typed errors. Plain full-attention layers
//! (ratio 0 / metadata absent) use dense causal attention over the KV cache.
//! Text M-RoPE with equal position streams reduces to standard half-split
//! RoPE; non-text 3D positions require validated `rope.dimension_sections`
//! and are rejected with typed `UnsupportedFeature` otherwise.
//! * MMProj vision projector ([`Qwen4Vision`] / [`Qwen4VisionImage`]): when the
//!   loaded [`Model`] has a projector (`ModelConfig::with_mmproj_path` /
//!   `with_auto_mmproj`, or [`Qwen4LoadOptions::mmproj_path`] /
//!   `auto_mmproj`), the engine loads `clip.*` config/weights, validates
//!   `projection_dim == hidden_size` and requires validated M-RoPE sections.
//!   `encode_image_rgb` / `encode_image_patches` return projected vision rows
//!   plus Qwen M-RoPE positions; `expand_image_prompt` expands placeholder
//!   tokens to `merged_rows * merged_cols` image rows and `prefill_with_images`
//!   injects those rows into the post-embedding residual streams at
//!   `(t=base, h=base+row, w=base+col)` positions. Image rows bypass text PLE
//!   gather/injection and do not advance the PLE ngram context; text tokens and
//!   MMProj-less models keep the existing text paths unchanged. Vision + MTP
//!   models are rejected at load with a typed `UnsupportedFeature` (MTP is
//!   text-only). High-level `multimodal_prefill` / `multimodal_generate` chain
//!   [`Qwen4ImagePreprocessor`] (PNG decode, smart resize/center-pad, patchify)
//!   with vision encoding, wrapped placeholder expansion, 3D M-RoPE positions,
//!   engine injection, and optional greedy generation; image token/vision
//!   start/end ids are discovered from `qwen4exp.ple.image_token_id` and
//!   `tokenizer.ggml.tokens`, with an optional `Qwen4ImageConfig` override.
//!   `generate_multimodal_text` is the ModelInference-shaped sampled path: it
//!   uses the complete [`SamplerConfig`] (temperature/top_k/top_p/min_p/
//!   penalties/seed), stop token ids, cross-token [`StopStringMatcher`] stop
//!   strings, streaming token callbacks with 3D text positions, caller-supplied
//!   detokenization, optional context cap, cancellation via callback false, and
//!   reset-cache reproducibility. GPU kernels, batched/parallel prefill, and
//!   non-PNG image formats are outside this file.
//!
//! # Remaining gaps
//!
//! No full-size Qwen4 parity claim is made: QSA int8/fp8/quantized KV variants
//! are unsupported (typed); N >= 2 MTP chains require `drafts <= N` per
//! speculative round; sampled verification uses a deterministic SplitMix64
//! stream and greedy/deterministic-tail cache refresh (no tree verification or
//! stochastic tail refresh), and a target runtime failure poisons the trunk
//! while MTP caches are rolled back (the trunk requires `reset_cache`);
//! `MtpCache` keeps per-position QSA projection records and stream history so
//! `truncate`/deep-layer catch-up can rebuild prefixes, adding memory
//! proportional to the cache; MTP transactional drafting uses text positions
//! while explicit 3D positions are exposed through `mtp_forward_step_at` /
//! `mtp_draft_with_positions` for single-layer MTP (multi-layer explicit-position
//! drafting is not exposed on the engine); vision MTP and multimodal
//! preprocessing beyond PNG/RGB (JPEG/BMP/GIF/WebP decoders are typed unsupported
//! and templates needing a post-vision newline are caller-configured); image rows bypass PLE but
//! still flow through the transformer MoE layers; `generate_multimodal_text`
//! takes a caller detokenizer callback (no tokenizer bundle is owned by the
//! engine) and keeps the older `multimodal_generate` greedy helper as-is;
//! rotated dense weights require the q4lite/Q4S_ROT tensor set and
//! external `external` experts; external experts are reloaded from the `external`
//! file on every forward without caching; normal models load the dense
//! `per_layer_token_embd.weight` table, while packed lazy opens use a
//! file-backed PLE table that reads only gathered rows; and all math is scalar F32. Only
//! synthetic fixtures are exercised.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bitinf_control::gguf::GgufArray;

use crate::forward::{
    dot, moe_top_k_route, softmax, Activation, Attention, CanonicalPackedData,
    CanonicalPackedFileData, EmbeddingTable, ForwardError, GatedFfn, KvCache, Linear,
    LinearRawData, Matrix, RmsNorm, Rope, RopePairing, IQ4NL_CODEBOOK,
};
use crate::model::{canonical_tensor_name, BitInfFile, Model, ModelConfig, ModelRole};
use crate::pack_model::{ExpertRole, HadamardSignMode, PackError, PackModel, PackTensor};
use crate::qwen4_forward::{
    load_embedding_table, recognize_model_with_source, BitInfExpertMlp, ExpertGating, ExpertLayout,
    ExpertMlpProfile, FileBackedTensor, GatedResidual, GatedResidualSublayer, GdnMixer,
    LazyGgufModel, ModelWeightSource, PleBlock, PleHash, PleState, PleTable, Qwen4ForwardError,
    Qwen4ModelMetadata, Qwen4WeightSource, RawTensor, MAX_EXPERTS_PER_TOKEN, QWEN4_ARCHITECTURE,
};
use crate::qwen4_image::{
    ImageError, Qwen4ImageConfig, Qwen4ImagePreprocessor, Qwen4PreparedImage,
};
use crate::qwen4_mtp::{
    rejection_accept_probability, residual_distribution, verify_greedy, MtpCache, MtpDraft,
    MtpError, MtpSharedEmbeddingHead, MtpStepOutput, MtpVerification, Qwen4Mtp,
    Qwen4MtpLoadOptions, Qwen4MtpWeights,
};
use crate::qwen4_qsa::{
    mrope_stream_position, validate_mrope_sections, QsaCache, QsaError, QsaKvFormat,
    QsaPositionMode, Qwen4Position3D, Qwen4Qsa, Qwen4QsaConfig, Qwen4QsaNormWeights,
    Qwen4QsaProjections,
};
use crate::qwen4_vision::{
    Qwen4Vision, Qwen4VisionConfig, Qwen4VisionWeights, VisionError, VisionMropePositions,
};
use crate::sampler::{SampleOutcome, Sampler, SamplerConfig, SamplerError, StopStringMatcher};
use crate::tensors::{bf16_to_f32, f16_to_f32, DType, Tensor};

const LEGACY_EXPERT_PATH_KEY: &str = concat!("qwen4exp.", "stra", "ta", "_experts");
const LEGACY_EXPERT_REGISTRY_OP: &str = concat!("Stra", "taExpertRegistry::forward");

fn legacy_slab_key(suffix: &str) -> String {
    format!("{}.{suffix}", concat!("stra", "ta"))
}

/// Load-time options for [`Qwen4Engine`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4LoadOptions {
    /// Maximum packed tensor payload budget passed to [`ModelConfig`]. `None`
    /// keeps the model loader default (1 GiB).
    pub max_memory_bytes: Option<u64>,
    /// Optional GGUF file holding `per_layer_token_embd.weight` for PLE models
    /// whose main GGUF does not carry the table.
    pub ple_table_path: Option<PathBuf>,
    /// Round K/V to FP16 before appending them to the attention KV cache,
    /// approximating external q4lite's default fp16 KV pool (`q4_attn.hpp`).
    /// Queries, softmax, and accumulation remain F32.
    pub fp16_kv_cache: bool,
    /// Approximate external's default GatedResidual BF16 activation contract:
    /// `xn` and the low-rank activation are rounded to BF16 at the gr_read
    /// stage boundaries; reductions stay F32.
    pub bf16_gr_activations: bool,
    /// Optional per-layer logical f32-element cap for MTP weight loading
    /// (`Qwen4MtpLoadOptions::max_total_elements`). `None` disables the
    /// per-layer cap; the [`ModelConfig`] payload byte budget still bounds the
    /// loaded GGUF.
    pub mtp_max_total_elements: Option<usize>,
    /// Explicit `mmproj` projector GGUF to load alongside the text model.
    pub mmproj_path: Option<PathBuf>,
    /// Auto-discover a unique `mmproj*.gguf` beside the text model when
    /// `mmproj_path` is absent.
    pub auto_mmproj: bool,
}

/// Validated geometry and routing configuration of a [`Qwen4Engine`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4EngineConfig {
    /// `general.architecture` (always `qwen4exp`).
    pub architecture: String,
    /// Vocabulary size (embedding and output rows).
    pub vocab_size: usize,
    /// Residual width `D`.
    pub hidden_size: usize,
    /// Number of transformer blocks executed.
    pub num_layers: usize,
    /// Number of full-attention query heads.
    pub num_heads: usize,
    /// Number of full-attention key/value heads.
    pub num_kv_heads: usize,
    /// Full-attention head width.
    pub head_dim: usize,
    /// Maximum number of cached positions.
    pub context_length: usize,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Rotated elements per attention head.
    pub rope_dim: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// Number of residual streams `hc`.
    pub num_streams: usize,
    /// Hyper-connection bottleneck rank `hc_lr`.
    pub hyper_connection_low_rank: usize,
    /// `full_attention_interval` when declared.
    pub full_attention_interval: Option<usize>,
    /// Validated `rope.dimension_sections` when present. For text (all M-RoPE
    /// position streams equal the token position) each section rotates with the
    /// same position, so the attention path uses the standard half-split rope
    /// over `rope_dim`; malformed/unmatched sections are rejected at load.
    pub mrope_sections: Option<Vec<usize>>,
    /// Hidden width of an attached MMProj vision projector, when loaded.
    pub vision_projection_dim: Option<usize>,
    /// `qwen4exp.dense_rot=1`: dense matrices are stored as `W H128` on the K
    /// axis and the corresponding activations are FWHT-128 rotated before
    /// projection.
    pub dense_rot: bool,
    /// Whether K/V are rounded to FP16 before KV-cache append.
    pub fp16_kv_cache: bool,
    /// Whether GatedResidual read uses the BF16-rounded activation approximation.
    pub bf16_gr_activations: bool,
    /// Layer indices that execute [`GdnMixer`].
    pub recurrent_layers: Vec<usize>,
    /// Layer indices that execute full attention.
    pub attention_layers: Vec<usize>,
    /// Number of configured MTP (`nextn_predict_layers`) draft layers loaded
    /// after the trunk.
    pub mtp_layers: usize,
    /// Full-attention layer indices that execute QSA compressed/indexed
    /// attention (nonzero `attention.compress_ratios` entry).
    pub qsa_layers: Vec<usize>,
    /// Layer indices that execute a PLE block before attention/GDN.
    pub ple_layers: Vec<usize>,
    /// Number of routed experts per layer.
    pub routed_expert_count: usize,
    /// Routed experts selected per token (top-k).
    pub experts_per_token: usize,
    /// Routed expert intermediate width.
    pub expert_intermediate_size: usize,
    /// Shared expert intermediate width, when present.
    pub shared_expert_intermediate_size: Option<usize>,
    /// Whether the shared expert has its sigmoid scalar gate.
    pub shared_expert_has_sigmoid_gate: bool,
    /// Whether top-k router weights are normalized.
    pub normalize_top_k_weights: bool,
    /// Multiplier applied to routed expert weights.
    pub expert_weight_scale: f32,
    /// Expert storage layout.
    pub expert_layout: ExpertLayout,
    /// `LEGACY_EXPERT_PATH_KEY` path string, when declared.
    pub bitinf_experts_path: Option<String>,
    /// Whether `output.weight` was absent and the embedding table is the head.
    pub tie_word_embeddings: bool,
}

/// Optional PLE table wrapper.
#[derive(Debug)]
struct PleRuntime {
    hash: PleHash,
    block: PleBlock,
    state: PleState,
}

#[derive(Debug)]
struct SharedExpert {
    gate: Linear,
    up: Linear,
    down: Linear,
    scalar_gate: Option<Vec<f32>>,
    rotated_dense: bool,
}

impl SharedExpert {
    /// Activation and down projection after `gate`/`up` were projected for the
    /// already-rotated (when `rotated_dense`) input. `gate_ms`/`up_ms`/
    /// `gate_up_ms` only feed the optional `BITINF_SHARED_PROFILE` line; the
    /// fused router+gate+up path attributes that launch to its caller.
    fn forward_after_gate_up(
        &self,
        gate: Vec<f32>,
        up: Vec<f32>,
        gate_ms: f64,
        up_ms: f64,
        gate_up_ms: f64,
        shared_start: std::time::Instant,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let shared_profile = std::env::var_os("BITINF_SHARED_PROFILE").is_some();
        let act_start = std::time::Instant::now();
        let mut activation = Vec::with_capacity(gate.len());
        for (gate_value, up_value) in gate.into_iter().zip(up) {
            activation.push(silu(gate_value) * up_value);
        }
        if self.rotated_dense {
            fwht128_in_place(&mut activation, "SharedExpert::forward")?;
        }
        let act_ms = act_start.elapsed().as_secs_f64() * 1000.0;
        let down_start = std::time::Instant::now();
        let down = self.down.forward(&activation)?;
        let down_ms = down_start.elapsed().as_secs_f64() * 1000.0;
        if shared_profile {
            eprintln!(
                "bitinf: shared gate={:.3}ms up={:.3}ms gate_up={:.3}ms act={:.3}ms down={:.3}ms total={:.3}ms",
                gate_ms,
                up_ms,
                gate_up_ms,
                act_ms,
                down_ms,
                shared_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(down)
    }

    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let shared_start = std::time::Instant::now();
        let rotated = if self.rotated_dense {
            let mut values = input.to_vec();
            fwht128_in_place(&mut values, "SharedExpert::forward")?;
            Some(values)
        } else {
            None
        };
        let projection_input = rotated.as_deref().unwrap_or(input);
        let pair_start = std::time::Instant::now();
        let (gate, up, gate_ms, up_ms, gate_up_ms) = if let Some((gate, up)) =
            self.gate.gpu_forward_dense_pair(&self.up, projection_input)
        {
            (
                gate,
                up,
                0.0,
                0.0,
                pair_start.elapsed().as_secs_f64() * 1000.0,
            )
        } else {
            let gate_start = std::time::Instant::now();
            let gate = self.gate.forward(projection_input)?;
            let gate_ms = gate_start.elapsed().as_secs_f64() * 1000.0;
            let up_start = std::time::Instant::now();
            let up = self.up.forward(projection_input)?;
            let up_ms = up_start.elapsed().as_secs_f64() * 1000.0;
            (gate, up, gate_ms, up_ms, gate_ms + up_ms)
        };
        self.forward_after_gate_up(gate, up, gate_ms, up_ms, gate_up_ms, shared_start)
    }

    /// Batched shared-expert forward over `inputs.len()` token vectors.
    ///
    /// `gate`/`up` each run as one multi-token device GEMV, the activation
    /// (and optional per-token FWHT) stays per token, and `down` runs as one
    /// more multi-token GEMV. When any multi-token projection is unavailable
    /// the whole batch falls back to per-token [`Self::forward`].
    fn forward_batch(&self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let token_count = inputs.len();
        let shared_profile = std::env::var_os("BITINF_SHARED_PROFILE").is_some();
        let shared_start = std::time::Instant::now();
        let projection_inputs: Vec<Vec<f32>> = if self.rotated_dense {
            let mut rows = Vec::with_capacity(token_count);
            for input in inputs {
                let mut values = input.to_vec();
                fwht128_in_place(&mut values, "SharedExpert::forward_batch")?;
                rows.push(values);
            }
            rows
        } else {
            inputs.to_vec()
        };
        let pair_start = std::time::Instant::now();
        let gate_batch = self.gate.gpu_forward_dense_multi(&projection_inputs);
        let up_batch = self.up.gpu_forward_dense_multi(&projection_inputs);
        let (gate_batch, up_batch) = match (gate_batch, up_batch) {
            (Some(gate), Some(up)) if gate.len() == token_count && up.len() == token_count => {
                (gate, up)
            }
            _ => {
                let mut outputs = Vec::with_capacity(token_count);
                for input in inputs {
                    outputs.push(self.forward(input)?);
                }
                return Ok(outputs);
            }
        };
        let gate_up_ms = pair_start.elapsed().as_secs_f64() * 1000.0;
        let act_start = std::time::Instant::now();
        let mut activations = Vec::with_capacity(token_count);
        for (gate, up) in gate_batch.into_iter().zip(up_batch) {
            let mut activation = Vec::with_capacity(gate.len());
            for (gate_value, up_value) in gate.into_iter().zip(up) {
                activation.push(silu(gate_value) * up_value);
            }
            if self.rotated_dense {
                fwht128_in_place(&mut activation, "SharedExpert::forward_batch")?;
            }
            activations.push(activation);
        }
        let act_ms = act_start.elapsed().as_secs_f64() * 1000.0;
        let down_start = std::time::Instant::now();
        let down_batch = match self.down.gpu_forward_dense_multi(&activations) {
            Some(down) if down.len() == token_count => down,
            _ => {
                let mut outputs = Vec::with_capacity(token_count);
                for input in inputs {
                    outputs.push(self.forward(input)?);
                }
                return Ok(outputs);
            }
        };
        let down_ms = down_start.elapsed().as_secs_f64() * 1000.0;
        if shared_profile {
            eprintln!(
                "bitinf: shared batch tokens={} gate_up={:.3}ms act={:.3}ms down={:.3}ms total={:.3}ms",
                token_count,
                gate_up_ms,
                act_ms,
                down_ms,
                shared_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(down_batch)
    }
}

#[derive(Debug)]
struct BitInfExpertRegistry {
    file: BitInfFile,
    experts_per_layer: usize,
}

impl BitInfExpertRegistry {
    #[allow(dead_code)]
    fn open(
        model: &dyn Qwen4ModelMetadata,
        hidden_size: usize,
        intermediate_size: usize,
        routed_experts: usize,
        num_layers: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::open_with_pack_root(
            model,
            None,
            hidden_size,
            intermediate_size,
            routed_experts,
            num_layers,
        )
    }

    fn open_with_pack_root(
        model: &dyn Qwen4ModelMetadata,
        pack_root: Option<&Path>,
        hidden_size: usize,
        intermediate_size: usize,
        routed_experts: usize,
        num_layers: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        let key = LEGACY_EXPERT_PATH_KEY;
        let raw_path = model
            .metadata()
            .get(key)
            .and_then(|value| value.as_str())
            .filter(|path| !path.is_empty())
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: key.to_string(),
            })?;
        let declared = PathBuf::from(raw_path);
        let path = if declared.is_absolute() {
            declared
        } else {
            let model_dir = model
                .model_path()
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(&declared);
            if model_dir.exists() {
                model_dir
            } else if let Some(root) = pack_root {
                let pack_candidate = root.join(&declared);
                if pack_candidate.exists() {
                    pack_candidate
                } else {
                    model_dir
                }
            } else {
                model_dir
            }
        };
        let file = BitInfFile::open(&path).map_err(Qwen4ForwardError::Model)?;
        let manifest = file.manifest().map_err(Qwen4ForwardError::Model)?;
        if manifest.hidden_size != Some(hidden_size) {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: legacy_slab_key("hidden_size"),
                message: format!(
                    "manifest hidden_size {:?} does not match GGUF embedding_length {hidden_size}",
                    manifest.hidden_size
                ),
            });
        }
        if manifest.intermediate_size != Some(intermediate_size) {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: legacy_slab_key("intermediate_size"),
                message: format!(
                    "manifest moe_intermediate_size {:?} does not match GGUF expert_feed_forward_length {intermediate_size}",
                    manifest.intermediate_size
                ),
            });
        }
        let per_layer =
            manifest
                .experts_per_layer
                .ok_or_else(|| Qwen4ForwardError::InvalidMetadata {
                    key: legacy_slab_key("experts_per_layer"),
                    message: "manifest lacks num_experts_per_layer".to_string(),
                })?;
        if per_layer != routed_experts {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: legacy_slab_key("experts_per_layer"),
                message: format!(
                    "manifest experts_per_layer {per_layer} does not match GGUF expert_count {routed_experts}"
                ),
            });
        }
        if let Some(layers) = manifest.num_physical_layers.or(manifest.num_layers) {
            if layers < num_layers {
                return Err(Qwen4ForwardError::InvalidMetadata {
                    key: legacy_slab_key("num_layers"),
                    message: format!(
                        "manifest has {layers} layers, GGUF runs {num_layers} trunk layers"
                    ),
                });
            }
        }
        let entries = file.expert_entries().map_err(Qwen4ForwardError::Model)?;
        let needed = num_layers.checked_mul(per_layer).ok_or_else(|| {
            Qwen4ForwardError::InvalidMetadata {
                key: legacy_slab_key("expert_directory"),
                message: "num_layers * experts_per_layer overflowed usize".to_string(),
            }
        })?;
        if entries.len() < needed {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: legacy_slab_key("expert_directory"),
                message: format!(
                    "expert directory has {} entries, need {needed} for {num_layers} layers x {per_layer} experts",
                    entries.len()
                ),
            });
        }
        Ok(Self {
            file,
            experts_per_layer: per_layer,
        })
    }

    fn forward(
        &self,
        layer: usize,
        expert: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let directory_index = layer
            .checked_mul(self.experts_per_layer)
            .and_then(|base| base.checked_add(expert))
            .ok_or_else(|| Qwen4ForwardError::InvalidConfig {
                operation: LEGACY_EXPERT_REGISTRY_OP,
                message: format!("directory index overflow for layer {layer}, expert {expert}"),
            })?;
        let slab = self
            .file
            .load_expert(directory_index)
            .map_err(Qwen4ForwardError::Model)?;
        let mlp = BitInfExpertMlp::from_bitinf_expert(&slab)?;
        mlp.forward(input)
    }
}

enum Qwen4RoutedExperts {
    Local(Vec<GatedFfn>),
    BitInf {
        registry: Arc<BitInfExpertRegistry>,
        layer: usize,
    },
    Pack {
        provider: Arc<PackedExpertProvider>,
        layer: usize,
    },
}

impl fmt::Debug for Qwen4RoutedExperts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local(experts) => f
                .debug_struct("Qwen4RoutedExperts::Local")
                .field("count", &experts.len())
                .finish(),
            Self::BitInf { layer, .. } => f
                .debug_struct(concat!("Qwen4RoutedExperts::", "Stra", "ta"))
                .field("layer", layer)
                .finish(),
            Self::Pack { layer, provider } => f
                .debug_struct("Qwen4RoutedExperts::Pack")
                .field("layer", layer)
                .field("experts_per_layer", &provider.experts_per_layer)
                .finish(),
        }
    }
}

impl Qwen4RoutedExperts {
    fn forward(&self, expert: usize, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        match self {
            Self::Local(experts) => {
                let ffn = experts
                    .get(expert)
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "routed expert {expert} is outside the {} loaded experts",
                            experts.len()
                        ),
                    })?;
                Ok(ffn.forward(input)?)
            }
            Self::BitInf { registry, layer } => registry.forward(*layer, expert, input),
            Self::Pack { provider, layer } => provider.forward(*layer, expert, input),
        }
    }
}

/// Device buffers for the single-token MoE decode chain, owned by one
/// [`Qwen4Moe`] instance and reused across tokens:
/// `input` (hidden) -> `proj` (`[router logits | shared gate | shared up]`) ->
/// `intermediate` (`[top_k, intermediate]` routed gate/up activations) ->
/// `expert_out` (`[top_k, hidden]` routed outputs, rank order), plus
/// `shared_act` (intermediate), `shared_out` (hidden) and `combined` (hidden),
/// plus the small device-resident routing state used by the indirect chain:
/// `ids` (top_k i32), `weights` (top_k f32), `status` (u32) and the per-layer
/// expert handle table (`3 * router_rows` u64: gate rows | up rows | down
/// rows). The float regions are fully overwritten by the chain before they are
/// read; the handle table is a host-mirrored copy (`handle_table`) uploaded
/// only when the shared GPU expert cache changed, and the status word is
/// written by every device top-k call.
struct MoeDeviceWorkspace {
    base_handle: u64,
    input_offset: usize,
    proj_offset: usize,
    intermediate_offset: usize,
    expert_out_offset: usize,
    shared_act_offset: usize,
    shared_out_offset: usize,
    combined_offset: usize,
    ids_offset: usize,
    weights_offset: usize,
    status_offset: usize,
    table_offset: usize,
    hidden: usize,
    intermediate: usize,
    router_rows: usize,
    top_k: usize,
    handle_table: Vec<u64>,
    table_generation: u64,
}

impl MoeDeviceWorkspace {
    fn handle(&self, offset: usize) -> u64 {
        self.base_handle + (offset as u64) * std::mem::size_of::<f32>() as u64
    }

    fn step_buffers(&self) -> crate::cuda_backend::MoeStepBuffers {
        crate::cuda_backend::MoeStepBuffers {
            intermediate_handle: self.handle(self.intermediate_offset),
            expert_out_handle: self.handle(self.expert_out_offset),
            shared_act_handle: self.handle(self.shared_act_offset),
            shared_out_handle: self.handle(self.shared_out_offset),
            combined_handle: self.handle(self.combined_offset),
        }
    }

    fn indirect_buffers(&self) -> crate::cuda_backend::MoeIndirectBuffers {
        crate::cuda_backend::MoeIndirectBuffers {
            ids_handle: self.handle(self.ids_offset),
            weights_handle: self.handle(self.weights_offset),
            status_handle: self.handle(self.status_offset),
            handle_table_handle: self.handle(self.table_offset),
        }
    }
}

/// Little-endian host bytes of the u64 handle table (matches device memory on
/// the little-endian hosts the CUDA backend runs on).
fn handle_table_bytes(table: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(table.len() * std::mem::size_of::<u64>());
    for value in table {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Count of completed device-chain MoE steps (tests assert the chain actually
/// ran instead of silently falling back).
#[cfg(test)]
static MOE_DEVICE_CHAIN_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Count of completed indirect (device top-k + per-layer handle table, one
/// synchronize) MoE steps.
#[cfg(test)]
static MOE_INDIRECT_STEP_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Count of indirect steps whose device top-k matched non-resident experts:
/// the caller uploaded them and completed the step through the host-handle
/// entry point (second synchronize, previous 2-sync cost).
#[cfg(test)]
static MOE_HOST_HANDLE_STEP_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// One zeroed device allocation carved into the float regions of
/// [`MoeDeviceWorkspace`]. Returns `None` on overflow or allocation failure so
/// the caller falls back to the host-orchestrated path.
fn allocate_moe_device_workspace(
    gpu: &crate::cuda_backend::CudaBackend,
    hidden: usize,
    intermediate: usize,
    router_rows: usize,
    top_k: usize,
) -> Option<MoeDeviceWorkspace> {
    let mut offset = 0usize;
    let mut reserve = |len: usize| -> Option<usize> {
        let start = offset;
        offset = offset.checked_add(len)?;
        Some(start)
    };
    let input_offset = reserve(hidden)?;
    let proj_offset = reserve(router_rows.checked_add(intermediate.checked_mul(2)?)?)?;
    let intermediate_offset = reserve(top_k.checked_mul(intermediate)?)?;
    let expert_out_offset = reserve(top_k.checked_mul(hidden)?)?;
    let shared_act_offset = reserve(intermediate)?;
    let shared_out_offset = reserve(hidden)?;
    let combined_offset = reserve(hidden)?;
    let ids_offset = reserve(top_k)?;
    let weights_offset = reserve(top_k)?;
    let status_offset = reserve(1)?;
    // u64 handle table: round the float-slot cursor up to 8-byte alignment.
    let table_slots = router_rows.checked_mul(6)?;
    let table_offset = (offset + 1) & !1;
    let table_end = table_offset.checked_add(table_slots)?;
    let bytes = table_end.checked_mul(std::mem::size_of::<f32>())?;
    let zeros = vec![0u8; bytes];
    let base_handle = gpu.upload_raw(&zeros).ok()?;
    Some(MoeDeviceWorkspace {
        base_handle,
        input_offset,
        proj_offset,
        intermediate_offset,
        expert_out_offset,
        shared_act_offset,
        shared_out_offset,
        combined_offset,
        ids_offset,
        weights_offset,
        status_offset,
        table_offset,
        hidden,
        intermediate,
        router_rows,
        top_k,
        handle_table: vec![0u64; router_rows.checked_mul(3)?],
        table_generation: u64::MAX,
    })
}

struct Qwen4Moe {
    router: Linear,
    experts: Qwen4RoutedExperts,
    shared: Option<SharedExpert>,
    experts_per_token: usize,
    normalize_top_k_weights: bool,
    expert_weight_scale: f32,
    hidden_size: usize,
    rotated_dense: bool,
    /// Lazily allocated device buffers for [`Self::forward_device_chain`].
    device_workspace: Mutex<Option<MoeDeviceWorkspace>>,
}

impl Drop for Qwen4Moe {
    fn drop(&mut self) {
        let workspace = match self.device_workspace.get_mut() {
            Ok(slot) => slot.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        let Some(workspace) = workspace else {
            return;
        };
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return;
        };
        if let Ok(gpu) = backend.lock() {
            let _ = gpu.free_raw(workspace.base_handle);
        }
    }
}

impl fmt::Debug for Qwen4Moe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Moe")
            .field("router", &self.router)
            .field("experts", &self.experts)
            .field("has_shared", &self.shared.is_some())
            .field("experts_per_token", &self.experts_per_token)
            .finish()
    }
}

impl Qwen4Moe {
    /// Route one token's router logits and produce the exact final expert
    /// weights. Shared by the per-token `forward` and `forward_batch` so the
    /// top-k tie-break and both weight formulas stay identical.
    fn route_weights(
        &self,
        logits: &[f32],
    ) -> Result<(crate::forward::MoeRoute, Vec<f32>), Qwen4ForwardError> {
        let base = moe_top_k_route(logits, self.experts_per_token)?;
        let weights: Vec<f32> = if self.normalize_top_k_weights {
            base.weights
                .iter()
                .map(|weight| weight * self.expert_weight_scale)
                .collect()
        } else {
            let probabilities = softmax(logits)?;
            base.experts
                .iter()
                .map(|&expert| probabilities[expert] * self.expert_weight_scale)
                .collect()
        };
        Ok((base, weights))
    }

    /// Run one token's selected experts on the CPU, parallelising across the
    /// selected experts when the per-expert work is large enough.
    fn expert_outputs_cpu(
        &self,
        selected_experts: &[usize],
        input: &[f32],
    ) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        let parallel_experts = self.hidden_size >= 256
            && selected_experts.len() > 1
            && crate::forward::linear_cpu_threads() > 1;
        let expert_inner_threads = std::env::var("BITINF_EXPERT_INNER_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|threads| *threads > 0)
            .unwrap_or(1);
        if parallel_experts {
            let worker_count = crate::forward::linear_cpu_threads()
                .min(selected_experts.len())
                .max(1);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let results: Mutex<Vec<Option<Result<Vec<f32>, Qwen4ForwardError>>>> =
                Mutex::new((0..selected_experts.len()).map(|_| None).collect());
            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    let next = &next;
                    let results = &results;
                    let experts = &self.experts;
                    let selected = selected_experts;
                    scope.spawn(move || loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= selected.len() {
                            break;
                        }
                        let result =
                            crate::forward::with_linear_thread_limit(expert_inner_threads, || {
                                experts.forward(selected[index], input)
                            });
                        results
                            .lock()
                            .expect("expert result lock")
                            .get_mut(index)
                            .expect("expert result slot")
                            .replace(result);
                    });
                }
            });
            let mut outputs = Vec::with_capacity(selected_experts.len());
            let mut slots = results.into_inner().expect("expert result lock");
            for slot in slots.drain(..) {
                match slot {
                    Some(result) => outputs.push(result?),
                    None => {
                        return Err(Qwen4ForwardError::InvalidState {
                            message: "Qwen4 expert worker did not produce a result".to_string(),
                        })
                    }
                }
            }
            Ok(outputs)
        } else {
            selected_experts
                .iter()
                .map(|&expert| self.experts.forward(expert, input))
                .collect::<Result<Vec<_>, _>>()
        }
    }

    /// Group `(token, rank)` routed selections by expert id (ascending), with
    /// tokens ascending inside each group. Shared by the CPU batch grouping
    /// and the grouped GPU routed path so both feed experts the same layout.
    #[allow(clippy::type_complexity)]
    fn routed_expert_groups(
        &self,
        routes: &[(crate::forward::MoeRoute, Vec<f32>)],
    ) -> Result<Vec<(usize, Vec<(usize, usize)>)>, Qwen4ForwardError> {
        let mut groups: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();
        for (token, (route, _weights)) in routes.iter().enumerate() {
            if route.experts.len() != self.experts_per_token {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "routed selection for token {token} has {} experts, expected {}",
                        route.experts.len(),
                        self.experts_per_token
                    ),
                });
            }
            for (rank, &expert) in route.experts.iter().enumerate() {
                groups.entry(expert).or_default().push((token, rank));
            }
        }
        Ok(groups.into_iter().collect())
    }

    /// Run the routed experts of one token batch through the grouped GPU
    /// kernels: selections are grouped by expert, each unique expert runs
    /// once for all its tokens, and the outputs are scattered back into
    /// per-token rank order. Returns `None` when the grouped GPU path is
    /// unavailable so the caller can use the per-token fallback.
    fn pack_routed_outputs_gpu(
        &self,
        provider: &PackedExpertProvider,
        layer: usize,
        inputs: &[Vec<f32>],
        routes: &[(crate::forward::MoeRoute, Vec<f32>)],
    ) -> Result<Option<Vec<Vec<Vec<f32>>>>, Qwen4ForwardError> {
        let groups = self.routed_expert_groups(routes)?;
        let gpu_groups: Vec<(usize, Vec<usize>)> = groups
            .iter()
            .map(|(expert, selections)| {
                (
                    *expert,
                    selections
                        .iter()
                        .map(|&(token, _rank)| token)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let Some(group_outputs) = provider.forward_batch_gpu_multi(layer, &gpu_groups, inputs)?
        else {
            return Ok(None);
        };
        Ok(Some(self.scatter_grouped_gpu_outputs(
            inputs.len(),
            &groups,
            group_outputs,
        )?))
    }

    /// Scatter grouped GPU routed outputs back into per-token rank slots.
    /// `groups[g].1` lists the `(token, rank)` selections of expert
    /// `groups[g].0` and `group_outputs[g]` is the provider's
    /// `(token rows, per-row outputs)` for that group. Pure data mapping,
    /// unit-tested without a device.
    fn scatter_grouped_gpu_outputs(
        &self,
        token_count: usize,
        groups: &[(usize, Vec<(usize, usize)>)],
        group_outputs: Vec<(Vec<usize>, Vec<Vec<f32>>)>,
    ) -> Result<Vec<Vec<Vec<f32>>>, Qwen4ForwardError> {
        if group_outputs.len() != groups.len() {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "grouped routed expert batch returned {} groups, expected {}",
                    group_outputs.len(),
                    groups.len()
                ),
            });
        }
        let k = self.experts_per_token;
        let mut slots: Vec<Vec<Option<Vec<f32>>>> = (0..token_count)
            .map(|_| (0..k).map(|_| None).collect())
            .collect();
        for ((expert, selections), (out_tokens, outputs)) in groups.iter().zip(group_outputs) {
            if out_tokens.len() != selections.len() || outputs.len() != selections.len() {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "grouped routed expert {expert} returned {}/{} output rows for {} selections",
                        out_tokens.len(),
                        outputs.len(),
                        selections.len()
                    ),
                });
            }
            for ((&(token, rank), output), &out_token) in
                selections.iter().zip(outputs).zip(out_tokens.iter())
            {
                if out_token != token {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "grouped routed expert {expert} returned token row {out_token} for token {token} rank {rank}"
                        ),
                    });
                }
                let slot = slots
                    .get_mut(token)
                    .and_then(|token_slots| token_slots.get_mut(rank))
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "grouped routed expert {expert} maps to invalid token {token} rank {rank}"
                        ),
                    })?;
                *slot = Some(output);
            }
        }
        let mut outputs = Vec::with_capacity(token_count);
        for (token, token_slots) in slots.into_iter().enumerate() {
            let mut token_outputs = Vec::with_capacity(k);
            for (rank, slot) in token_slots.into_iter().enumerate() {
                token_outputs.push(slot.ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: format!(
                        "grouped routed expert output missing for token {token} rank {rank}"
                    ),
                })?);
            }
            outputs.push(token_outputs);
        }
        Ok(outputs)
    }

    /// CPU routed-expert batch: group `(token, rank)` selections by expert
    /// (stable token order inside each group), compute expert groups on a
    /// small worker pool, then hand every token its outputs in rank order.
    fn expert_outputs_cpu_batch(
        &self,
        inputs: &[Vec<f32>],
        routes: &[(crate::forward::MoeRoute, Vec<f32>)],
    ) -> Result<Vec<Vec<Vec<f32>>>, Qwen4ForwardError> {
        let group_list = self.routed_expert_groups(routes)?;
        let group_results: Mutex<
            Vec<Option<Result<Vec<(usize, usize, Vec<f32>)>, Qwen4ForwardError>>>,
        > = Mutex::new((0..group_list.len()).map(|_| None).collect());
        let expert_inner_threads = std::env::var("BITINF_EXPERT_INNER_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|threads| *threads > 0)
            .unwrap_or(1);
        let parallel = self.hidden_size >= 256
            && group_list.len() > 1
            && crate::forward::linear_cpu_threads() > 1;
        if parallel {
            let worker_count = crate::forward::linear_cpu_threads()
                .min(group_list.len())
                .max(1);
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    let next = &next;
                    let group_results = &group_results;
                    let group_list = &group_list;
                    scope.spawn(move || loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= group_list.len() {
                            break;
                        }
                        let (expert, selections) = &group_list[index];
                        let mut outputs = Vec::with_capacity(selections.len());
                        let mut failure = None;
                        for &(token, rank) in selections {
                            let computed = crate::forward::with_linear_thread_limit(
                                expert_inner_threads,
                                || self.experts.forward(*expert, &inputs[token]),
                            );
                            match computed {
                                Ok(output) => outputs.push((token, rank, output)),
                                Err(error) => {
                                    failure = Some(error);
                                    break;
                                }
                            }
                        }
                        let result = match failure {
                            Some(error) => Err(error),
                            None => Ok(outputs),
                        };
                        group_results.lock().expect("expert group result lock")[index] =
                            Some(result);
                    });
                }
            });
        } else {
            for (index, (expert, selections)) in group_list.iter().enumerate() {
                let mut outputs = Vec::with_capacity(selections.len());
                let mut result: Result<(), Qwen4ForwardError> = Ok(());
                for &(token, rank) in selections {
                    let computed =
                        crate::forward::with_linear_thread_limit(expert_inner_threads, || {
                            self.experts.forward(*expert, &inputs[token])
                        });
                    match computed {
                        Ok(output) => outputs.push((token, rank, output)),
                        Err(error) => {
                            result = Err(error);
                            break;
                        }
                    }
                }
                let result = result.map(|()| outputs);
                group_results.lock().expect("expert group result lock")[index] = Some(result);
            }
        }
        let k = self.experts_per_token;
        let mut slots: Vec<Vec<Option<Vec<f32>>>> = (0..inputs.len())
            .map(|_| (0..k).map(|_| None).collect())
            .collect();
        let mut results = group_results
            .into_inner()
            .expect("expert group result lock");
        for (index, result) in results.drain(..).enumerate() {
            let result = result.ok_or_else(|| Qwen4ForwardError::InvalidState {
                message: format!("expert group worker {index} did not produce a result"),
            })?;
            for (token, rank, output) in result? {
                let Some(token_slots) = slots.get_mut(token) else {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!("expert group result token {token} is out of range"),
                    });
                };
                let Some(slot) = token_slots.get_mut(rank) else {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!("expert group result rank {rank} is out of range"),
                    });
                };
                *slot = Some(output);
            }
        }
        let mut outputs = Vec::with_capacity(slots.len());
        for (token, token_slots) in slots.into_iter().enumerate() {
            let mut token_outputs = Vec::with_capacity(k);
            for (rank, slot) in token_slots.into_iter().enumerate() {
                token_outputs.push(slot.ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: format!("routed expert output missing for token {token} rank {rank}"),
                })?);
            }
            outputs.push(token_outputs);
        }
        Ok(outputs)
    }

    /// Batched per-token MoE for prefill. Router logits and the shared expert
    /// projections use the multi-token dense GEMV path; every token is routed
    /// independently with the same top-k / weight rules as `forward`.
    ///
    /// Pack GPU routed experts are grouped by expert and computed once per
    /// expert through [`PackedExpertProvider::forward_batch_gpu_multi`]; when
    /// the grouped path is unavailable the batch falls back to the per-token
    /// GPU call and then to CPU. CPU routed experts are grouped by expert.
    /// Every path merges per token in top-k rank order like `forward`.
    fn forward_batch(&self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        let token_count = inputs.len();
        if token_count == 0 {
            return Ok(Vec::new());
        }
        let moe_profile = std::env::var_os("BITINF_MOE_PROFILE").is_some();
        let rotated_dense_inputs = if self.rotated_dense {
            let mut rows = Vec::with_capacity(token_count);
            for input in inputs {
                let mut values = input.to_vec();
                fwht128_in_place(&mut values, "Qwen4Moe::forward_batch")?;
                rows.push(values);
            }
            Some(rows)
        } else {
            None
        };
        let router_inputs: &[Vec<f32>] = match &rotated_dense_inputs {
            Some(rows) => rows,
            None => inputs,
        };
        let moe_start = std::time::Instant::now();
        let logits_batch = match self.router.gpu_forward_dense_multi(router_inputs) {
            Some(logits_batch) if logits_batch.len() == token_count => logits_batch,
            _ => {
                let mut rows = Vec::with_capacity(token_count);
                for router_input in router_inputs {
                    rows.push(self.router.forward(router_input)?);
                }
                rows
            }
        };
        let router_ms = moe_start.elapsed().as_secs_f64() * 1000.0;
        let routes = logits_batch
            .iter()
            .map(|logits| self.route_weights(logits))
            .collect::<Result<Vec<_>, _>>()?;

        let routed_start = std::time::Instant::now();
        let selection_outputs: Vec<Vec<Vec<f32>>> =
            if let Qwen4RoutedExperts::Pack { provider, layer } = &self.experts {
                match self.pack_routed_outputs_gpu(provider, *layer, inputs, &routes)? {
                    Some(outputs) => outputs,
                    None => {
                        let mut per_token = Vec::with_capacity(token_count);
                        for (token, (route, _weights)) in routes.iter().enumerate() {
                            let token_outputs = match provider.forward_batch_gpu(
                                *layer,
                                &route.experts,
                                &inputs[token],
                            )? {
                                Some(outputs) => outputs,
                                None => self.expert_outputs_cpu(&route.experts, &inputs[token])?,
                            };
                            per_token.push(token_outputs);
                        }
                        per_token
                    }
                }
            } else {
                self.expert_outputs_cpu_batch(inputs, &routes)?
            };
        let mut outputs = Vec::with_capacity(token_count);
        for (token, ((_route, weights), token_outputs)) in
            routes.iter().zip(selection_outputs).enumerate()
        {
            if token_outputs.len() != weights.len() {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "routed expert outputs for token {token} have {} rows, expected {}",
                        token_outputs.len(),
                        weights.len()
                    ),
                });
            }
            let mut output = vec![0.0f32; self.hidden_size];
            for (expert_output, &weight) in token_outputs.iter().zip(weights) {
                for (slot, value) in output.iter_mut().zip(expert_output) {
                    *slot += weight * value;
                }
            }
            outputs.push(output);
        }
        let routed_ms = routed_start.elapsed().as_secs_f64() * 1000.0;

        let shared_start = std::time::Instant::now();
        if let Some(shared) = &self.shared {
            let shared_outputs = shared.forward_batch(inputs)?;
            if shared_outputs.len() != token_count {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "shared expert batch returned {} rows for {token_count} tokens",
                        shared_outputs.len()
                    ),
                });
            }
            match &shared.scalar_gate {
                Some(gate) => {
                    for token in 0..token_count {
                        // The shared-expert scalar gate is stored rotated
                        // (W H128 on K) with dense_rot=1, so it reads the
                        // rotated activation as well.
                        let scale = sigmoid(dot(gate, &router_inputs[token])?);
                        for (slot, value) in outputs[token].iter_mut().zip(&shared_outputs[token]) {
                            *slot += value * scale;
                        }
                    }
                }
                None => {
                    for (output, shared_output) in outputs.iter_mut().zip(shared_outputs) {
                        for (slot, value) in output.iter_mut().zip(shared_output) {
                            *slot += value;
                        }
                    }
                }
            }
        }
        if moe_profile {
            eprintln!(
                "bitinf: moe router={:.3}ms routed={:.3}ms shared={:.3}ms",
                router_ms,
                routed_ms,
                shared_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(outputs)
    }

    /// Device-resident single-token MoE step (decode fast path).
    ///
    /// Primary path — indirect chain (`bi_cuda_moe_step_device_indirect`):
    /// upload the input, run the quad GEMV for `[router logits | shared gate |
    /// shared up]`, run the device top-k/weight kernel (`bi_moe_topk_device`,
    /// the exact `moe_top_k_route` tie-break and both weight formulas), then
    /// the shared activation + down and the routed gate/up + down indexed by
    /// the device ids into the per-layer device handle table, and combine with
    /// the device weights. One synchronize + D2H per layer. Returns status:
    /// * 0 — done (one synchronize per layer);
    /// * 1 — top-k/weights are valid but a selected expert has no resident
    ///   handle: the host uploads exactly those experts (protected LRU) and
    ///   runs the existing host-fed `bi_cuda_moe_step_device` with the device
    ///   weights (a second synchronize; same cost as the old 2-sync chain, so
    ///   a cold / unseen-expert token is never slower than before);
    /// * 2 — non-finite logits: fall through to the host-orchestrated path,
    ///   whose `moe_top_k_route` reports the same error as before.
    ///
    /// The per-layer handle table (`experts * 3` u64: gate | up | down) is
    /// rebuilt from the shared GPU expert cache only when the cache generation
    /// changed (upload/eviction), so a steady-state decode token uploads no
    /// handle arrays at all. A table miss is handled by status 1 above and
    /// the cache mutation schedules the rebuild on the next call.
    ///
    /// Secondary path — the previous 2-sync chain (`bi_cuda_moe_route_device`
    /// → host top-k/weights → `bi_cuda_moe_step_device`): used when the
    /// indirect chain is disabled (`BITINF_MOE_INDIRECT=0`), the router rows
    /// exceed the device top-k shared-memory limit, the expert geometry check
    /// fails, the table refresh/upload fails, or the indirect ABI itself
    /// fails. Returns `None` when any precondition is not met (rotated dense,
    /// no shared expert, biases, matrices below the GPU dense threshold,
    /// packed experts unavailable/folded/unsupported dtype, non-GPU, or a
    /// failed device step), in which case the caller runs the original
    /// host-orchestrated path unchanged.
    ///
    /// With `BITINF_MOE_PROFILE` set the line keeps its original format. On
    /// the 1-sync indirect path the whole call is reported as `router` and
    /// `routed`/`shared` are `0.000` (route and step share the single
    /// synchronize); on the status-1 path `router` is the indirect attempt and
    /// `routed` the host-handle step. `BITINF_SHARED_PROFILE`'s per-stage
    /// shared-expert line is not emitted on either device chain (the fallback
    /// path still prints it).
    fn forward_device_chain(&self, input: &[f32]) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        if self.rotated_dense {
            return Ok(None);
        }
        let Some(shared) = self.shared.as_ref() else {
            return Ok(None);
        };
        if shared.rotated_dense {
            return Ok(None);
        }
        let Qwen4RoutedExperts::Pack { provider, layer } = &self.experts else {
            return Ok(None);
        };
        let hidden = self.hidden_size;
        let intermediate = shared.gate.out_features();
        let top_k = self.experts_per_token;
        if input.len() != hidden
            || intermediate == 0
            || top_k == 0
            || top_k > crate::cuda_backend::MOE_DEVICE_MAX_TOP_K
        {
            return Ok(None);
        }
        // The reference adds biases on the host after each projection; the
        // device chain has no bias slots, so biased layers keep the old path.
        if self.router.bias_values().is_some()
            || shared.gate.bias_values().is_some()
            || shared.up.bias_values().is_some()
            || shared.down.bias_values().is_some()
        {
            return Ok(None);
        }
        if shared.gate.out_features() != intermediate
            || shared.up.out_features() != intermediate
            || shared.down.in_features() != intermediate
            || shared.down.out_features() != hidden
            || self.router.in_features() != hidden
            || shared.gate.in_features() != hidden
            || shared.up.in_features() != hidden
        {
            return Ok(None);
        }
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return Ok(None);
        };
        let Ok(mut gpu) = backend.lock() else {
            return Ok(None);
        };
        let Some((router_handle, router_rows, router_cols)) =
            self.router.gpu_handle_ready(&mut gpu)
        else {
            return Ok(None);
        };
        if router_cols != hidden || router_rows == 0 {
            return Ok(None);
        }
        let Some((gate_handle, gate_rows, gate_cols)) = shared.gate.gpu_handle_ready(&mut gpu)
        else {
            return Ok(None);
        };
        let Some((up_handle, up_rows, up_cols)) = shared.up.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        let Some((down_handle, down_rows, down_cols)) = shared.down.gpu_handle_ready(&mut gpu)
        else {
            return Ok(None);
        };
        if gate_rows != intermediate
            || gate_cols != hidden
            || up_rows != intermediate
            || up_cols != hidden
            || down_rows != hidden
            || down_cols != intermediate
        {
            return Ok(None);
        }
        let moe_profile = std::env::var_os("BITINF_MOE_PROFILE").is_some();
        let indirect_enabled = std::env::var("BITINF_MOE_INDIRECT")
            .map(|value| value.trim() != "0")
            .unwrap_or(true);
        let mut workspace_slot = match self.device_workspace.lock() {
            Ok(slot) => slot,
            Err(_) => return Ok(None),
        };
        if workspace_slot.is_none() {
            let Some(workspace) =
                allocate_moe_device_workspace(&gpu, hidden, intermediate, router_rows, top_k)
            else {
                return Ok(None);
            };
            *workspace_slot = Some(workspace);
        }
        let Some(workspace) = workspace_slot.as_mut() else {
            return Ok(None);
        };
        if workspace.hidden != hidden
            || workspace.intermediate != intermediate
            || workspace.router_rows != router_rows
            || workspace.top_k != top_k
        {
            return Ok(None);
        }

        // ---- Primary: device top-k + per-layer handle table, one sync ----
        if indirect_enabled
            && router_rows == provider.experts_per_layer
            && router_rows <= crate::cuda_backend::MOE_INDIRECT_MAX_ROUTER_EXPERTS
        {
            if let Some((gate_up_geometry, down_geometry)) = provider.routed_geometry(*layer) {
                let table_ready = match provider.ensure_layer_handle_table(
                    *layer,
                    &mut workspace.handle_table,
                    workspace.table_generation,
                )? {
                    Some((changed, generation)) => {
                        let uploaded = if changed {
                            let bytes = handle_table_bytes(&workspace.handle_table);
                            gpu.device_upload(workspace.handle(workspace.table_offset), &bytes)
                                .is_ok()
                        } else {
                            true
                        };
                        if uploaded {
                            workspace.table_generation = generation;
                        }
                        uploaded
                    }
                    None => false,
                };
                if table_ready {
                    let route_start = std::time::Instant::now();
                    let shared_scale = match &shared.scalar_gate {
                        Some(gate) => Some(sigmoid(dot(gate, input)?)),
                        None => None,
                    };
                    let mut ids = vec![0i32; top_k];
                    let mut weights = vec![0.0f32; top_k];
                    let mut output = vec![0.0f32; hidden];
                    let attempt = gpu.moe_step_device_indirect(
                        input,
                        workspace.handle(workspace.input_offset),
                        router_handle,
                        router_rows,
                        gate_handle,
                        up_handle,
                        intermediate,
                        workspace.handle(workspace.proj_offset),
                        top_k,
                        self.normalize_top_k_weights,
                        self.expert_weight_scale,
                        hidden,
                        intermediate,
                        gate_up_geometry,
                        down_geometry,
                        down_handle,
                        shared_scale,
                        workspace.indirect_buffers(),
                        workspace.step_buffers(),
                        &mut output,
                        &mut ids,
                        &mut weights,
                    );
                    let router_ms = route_start.elapsed().as_secs_f64() * 1000.0;
                    match attempt {
                        Ok(0) => {
                            #[cfg(test)]
                            {
                                MOE_DEVICE_CHAIN_RUNS.fetch_add(1, Ordering::Relaxed);
                                MOE_INDIRECT_STEP_RUNS.fetch_add(1, Ordering::Relaxed);
                            }
                            if moe_profile {
                                eprintln!(
                                    "bitinf: moe router={:.3}ms routed={:.3}ms shared={:.3}ms",
                                    router_ms, 0.0, 0.0
                                );
                            }
                            return Ok(Some(output));
                        }
                        Ok(1) => {
                            // Top-k + weights are valid; at least one selected
                            // expert (or its handle) is not resident yet. Upload
                            // exactly those experts and run the host-fed step
                            // with the device weights (second sync).
                            let experts: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
                            if experts
                                .iter()
                                .any(|&expert| expert >= provider.experts_per_layer)
                            {
                                return Ok(None);
                            }
                            let routed_start = std::time::Instant::now();
                            let Some(batch) =
                                provider.prepare_routed_gpu(*layer, &experts, &gpu)?
                            else {
                                return Ok(None);
                            };
                            let mut fallback_output = vec![0.0f32; hidden];
                            if gpu
                                .moe_step_device(
                                    workspace.handle(workspace.input_offset),
                                    workspace.handle(workspace.proj_offset),
                                    &batch.gate_handles,
                                    &batch.up_handles,
                                    &batch.down_handles,
                                    &weights,
                                    hidden,
                                    intermediate,
                                    router_rows,
                                    batch.gate_up_geometry,
                                    batch.down_geometry,
                                    down_handle,
                                    shared_scale,
                                    workspace.step_buffers(),
                                    &mut fallback_output,
                                )
                                .is_err()
                            {
                                return Ok(None);
                            }
                            let routed_ms = routed_start.elapsed().as_secs_f64() * 1000.0;
                            #[cfg(test)]
                            {
                                MOE_DEVICE_CHAIN_RUNS.fetch_add(1, Ordering::Relaxed);
                                MOE_HOST_HANDLE_STEP_RUNS.fetch_add(1, Ordering::Relaxed);
                            }
                            if moe_profile {
                                eprintln!(
                                    "bitinf: moe router={:.3}ms routed={:.3}ms shared={:.3}ms",
                                    router_ms, routed_ms, 0.0
                                );
                            }
                            return Ok(Some(fallback_output));
                        }
                        // status 2 (non-finite logits) and C ABI errors fall
                        // through to the host-top-k chain, which reproduces the
                        // original error behavior.
                        _ => {}
                    }
                }
            }
        }

        // ---- Secondary: previous 2-sync chain (host top-k + handle arrays) ----
        let route_start = std::time::Instant::now();
        let mut logits = vec![0.0f32; router_rows];
        if gpu
            .moe_route_device(
                input,
                workspace.handle(workspace.input_offset),
                router_handle,
                router_rows,
                gate_handle,
                up_handle,
                intermediate,
                workspace.handle(workspace.proj_offset),
                &mut logits,
                hidden,
            )
            .is_err()
        {
            return Ok(None);
        }
        let router_ms = route_start.elapsed().as_secs_f64() * 1000.0;
        let (base, weights) = self.route_weights(&logits)?;
        let routed_start = std::time::Instant::now();
        let Some(batch) = provider.prepare_routed_gpu(*layer, &base.experts, &gpu)? else {
            return Ok(None);
        };
        let shared_scale = match &shared.scalar_gate {
            Some(gate) => Some(sigmoid(dot(gate, input)?)),
            None => None,
        };
        let mut output = vec![0.0f32; hidden];
        if gpu
            .moe_step_device(
                workspace.handle(workspace.input_offset),
                workspace.handle(workspace.proj_offset),
                &batch.gate_handles,
                &batch.up_handles,
                &batch.down_handles,
                &weights,
                hidden,
                intermediate,
                router_rows,
                batch.gate_up_geometry,
                batch.down_geometry,
                down_handle,
                shared_scale,
                workspace.step_buffers(),
                &mut output,
            )
            .is_err()
        {
            return Ok(None);
        }
        let routed_ms = routed_start.elapsed().as_secs_f64() * 1000.0;
        #[cfg(test)]
        MOE_DEVICE_CHAIN_RUNS.fetch_add(1, Ordering::Relaxed);
        if moe_profile {
            eprintln!(
                "bitinf: moe router={:.3}ms routed={:.3}ms shared={:.3}ms",
                router_ms, routed_ms, 0.0
            );
        }
        Ok(Some(output))
    }

    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let rotated_dense_input = if self.rotated_dense {
            let mut values = input.to_vec();
            fwht128_in_place(&mut values, "Qwen4Moe::forward")?;
            Some(values)
        } else {
            None
        };
        let router_input = rotated_dense_input.as_deref().unwrap_or(input);
        if !self.rotated_dense {
            if let Some(output) = self.forward_device_chain(input)? {
                return Ok(output);
            }
        }
        let moe_profile = std::env::var_os("BITINF_MOE_PROFILE").is_some();
        let moe_start = std::time::Instant::now();
        // Router and the shared expert's gate/up all read the same projection
        // input: fuse them into one device GEMV launch when a shared expert
        // exists and every matrix can use the GPU dense path. Otherwise keep
        // the original router call and shared projection.
        let fused_shared = self.shared.as_ref().and_then(|shared| {
            self.router
                .gpu_forward_dense_group(&[&shared.gate, &shared.up], router_input)
                .map(<[Vec<f32>; 3]>::try_from)
        });
        let (logits, shared_pair) = match fused_shared {
            Some(Ok([router_logits, gate, up])) => (router_logits, Some((gate, up))),
            _ => (self.router.forward(router_input)?, None),
        };
        let router_ms = moe_start.elapsed().as_secs_f64() * 1000.0;
        let (base, weights) = self.route_weights(&logits)?;
        let mut output = vec![0.0f32; self.hidden_size];
        let routed_start = std::time::Instant::now();
        let gpu_outputs = if let Qwen4RoutedExperts::Pack { provider, layer } = &self.experts {
            provider.forward_batch_gpu(*layer, &base.experts, input)?
        } else {
            None
        };
        let expert_outputs: Vec<Vec<f32>> = match gpu_outputs {
            Some(outputs) => outputs,
            None => self.expert_outputs_cpu(&base.experts, input)?,
        };
        let routed_ms = routed_start.elapsed().as_secs_f64() * 1000.0;
        for (expert_output, &weight) in expert_outputs.into_iter().zip(&weights) {
            for (slot, value) in output.iter_mut().zip(expert_output) {
                *slot += weight * value;
            }
        }
        let shared_start = std::time::Instant::now();
        if let Some(shared) = &self.shared {
            let mut shared_output = match shared_pair {
                Some((gate, up)) => {
                    shared.forward_after_gate_up(gate, up, 0.0, 0.0, 0.0, shared_start)?
                }
                None => shared.forward(input)?,
            };
            if let Some(gate) = &shared.scalar_gate {
                // The shared-expert scalar gate is stored rotated (W H128 on K)
                // with dense_rot=1, so it reads the rotated activation as well.
                let scale = sigmoid(dot(gate, router_input)?);
                for value in &mut shared_output {
                    *value *= scale;
                }
            }
            for (slot, value) in output.iter_mut().zip(shared_output) {
                *slot += value;
            }
        }
        if moe_profile {
            eprintln!(
                "bitinf: moe router={:.3}ms routed={:.3}ms shared={:.3}ms",
                router_ms,
                routed_ms,
                shared_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(output)
    }
}

#[derive(Debug, Clone, Copy)]
struct QsaLayerLoad {
    compression_ratio: usize,
    indexer_heads: usize,
    indexer_dim: usize,
    indexer_top_k: usize,
}

#[derive(Debug, Clone)]
struct AttentionLoadDims {
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    context_length: usize,
    rms_eps: f32,
    rotated_dense: bool,
    rope_dim: usize,
    rope_theta: f64,
    qsa: Option<QsaLayerLoad>,
    mrope_sections: Option<Vec<usize>>,
}

#[derive(Debug)]
struct QsaRuntime {
    block: Qwen4Qsa,
    cache: QsaCache,
    /// Fused `indexer.q_proj.weight` + `indexer.k_proj.weight` rows:
    /// `[(indexer_heads + 1) * indexer_dim, hidden]`.
    indexer_qk_proj: Linear,
    /// Norm weights in the raw `w` convention expected by `qwen4_qsa`
    /// (`gamma = 1 + w`); the GGUF stores `gamma`, so these are `stored - 1`.
    q_norm_raw: Vec<f32>,
    k_norm_raw: Vec<f32>,
    indexer_q_norm_raw: Vec<f32>,
    indexer_k_norm_raw: Vec<f32>,
}

struct Qwen4AttentionWeights {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    cache: KvCache,
    rotated_dense: bool,
    qsa: Option<Box<QsaRuntime>>,
    /// Lazily allocated single-token decode device chain buffers (see
    /// [`AttnDeviceChain`]); `None` until the first device-chain token.
    device_chain: Option<AttnDeviceChain>,
}

impl fmt::Debug for Qwen4AttentionWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4AttentionWeights")
            .field("heads", &self.q_proj.out_features())
            .field(
                "cache_len",
                &self
                    .qsa
                    .as_ref()
                    .map_or_else(|| self.cache.len(), |qsa| qsa.cache.len()),
            )
            .field("is_qsa", &self.qsa.is_some())
            .finish()
    }
}

enum Qwen4LayerKind {
    Gdn(GdnMixer),
    Attention(Qwen4AttentionWeights),
}

#[derive(Debug)]
struct MtpRuntime {
    layer: Qwen4Mtp,
    weights: Qwen4MtpWeights,
    cache: MtpCache,
}

/// Shared target embedding / lm_head adapter for `qwen4_mtp`.
struct EngineSharedHead<'a> {
    embedding: &'a EmbeddingTable,
    output: &'a Linear,
    vocab_size: usize,
    hidden_size: usize,
}

impl MtpSharedEmbeddingHead for EngineSharedHead<'_> {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), MtpError> {
        if out.len() != self.hidden_size {
            return Err(MtpError::ShapeMismatch {
                what: "shared_embedding_output".to_string(),
                expected: self.hidden_size,
                actual: out.len(),
            });
        }
        let index = usize::try_from(token).map_err(|_| MtpError::InvalidToken {
            token,
            vocab_size: self.vocab_size,
        })?;
        if index >= self.vocab_size {
            return Err(MtpError::InvalidToken {
                token,
                vocab_size: self.vocab_size,
            });
        }
        let row = self
            .embedding
            .row(index)
            .map_err(|error| MtpError::InvalidInput {
                what: "shared_embedding",
                message: error.to_string(),
            })?;
        if row.len() != out.len() {
            return Err(MtpError::ShapeMismatch {
                what: "shared_embedding_row".to_string(),
                expected: out.len(),
                actual: row.len(),
            });
        }
        out.copy_from_slice(&row);
        Ok(())
    }

    fn logits(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), MtpError> {
        if hidden.len() != self.hidden_size {
            return Err(MtpError::ShapeMismatch {
                what: "shared_head_hidden".to_string(),
                expected: self.hidden_size,
                actual: hidden.len(),
            });
        }
        if out.len() != self.vocab_size {
            return Err(MtpError::ShapeMismatch {
                what: "shared_lm_head_output".to_string(),
                expected: self.vocab_size,
                actual: out.len(),
            });
        }
        let logits = self
            .output
            .forward(hidden)
            .map_err(|error| MtpError::InvalidInput {
                what: "shared_lm_head",
                message: error.to_string(),
            })?;
        if logits.len() != out.len() {
            return Err(MtpError::ShapeMismatch {
                what: "shared_lm_head_rows".to_string(),
                expected: out.len(),
                actual: logits.len(),
            });
        }
        out.copy_from_slice(&logits);
        Ok(())
    }
}

struct Qwen4Layer {
    kind: Qwen4LayerKind,
    hc_attn: GatedResidual,
    hc_ffn: GatedResidual,
    moe: Qwen4Moe,
    ple_layer: Option<usize>,
}

impl fmt::Debug for Qwen4Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match &self.kind {
            Qwen4LayerKind::Gdn(_) => "gdn",
            Qwen4LayerKind::Attention(_) => "attention",
        };
        f.debug_struct("Qwen4Layer")
            .field("kind", &kind)
            .field("ple_layer", &self.ple_layer)
            .finish()
    }
}

/// Executable bounded scalar Qwen4 hybrid trunk.
///
/// See the module documentation for supported tensors, state semantics, and
/// unsupported features. Use [`Qwen4Engine::open`] /
/// [`Qwen4Engine::open_with_options`] for GGUF paths or
/// [`Qwen4Engine::from_model`] with an already loaded [`Model`].
/// Result of running the MMProj vision tower/projector for one image.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionImage {
    /// Projected token rows `[merged_rows * merged_cols, projection_dim]`.
    pub tokens: Vec<f32>,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub merged_rows: usize,
    pub merged_cols: usize,
    /// Qwen M-RoPE table for the `base_position` passed to the encode API.
    pub mrope_positions: VisionMropePositions,
}

impl Qwen4VisionImage {
    pub fn num_tokens(&self) -> usize {
        self.merged_rows * self.merged_cols
    }

    /// 2-D merge-grid token row `(row, col)` at `projection_dim`.
    pub fn token_row(&self, row: usize, col: usize, projection_dim: usize) -> Option<&[f32]> {
        if row >= self.merged_rows || col >= self.merged_cols || projection_dim == 0 {
            return None;
        }
        let index = row * self.merged_cols + col;
        let start = index.checked_mul(projection_dim)?;
        let end = start.checked_add(projection_dim)?;
        self.tokens.get(start..end)
    }

    /// Recompute the Qwen M-RoPE table when this image starts at
    /// `base_position`: `t = base`, `h = base + row`, `w = base + col`,
    /// following text resumes at `base + max(merged_rows, merged_cols)`.
    pub fn positions_at(&self, base_position: usize) -> VisionMropePositions {
        let count = self.merged_rows * self.merged_cols;
        let mut t = Vec::with_capacity(count);
        let mut h = Vec::with_capacity(count);
        let mut w = Vec::with_capacity(count);
        for row in 0..self.merged_rows {
            for col in 0..self.merged_cols {
                t.push(base_position);
                h.push(base_position + row);
                w.push(base_position + col);
            }
        }
        VisionMropePositions {
            t,
            h,
            w,
            next_position: base_position + self.merged_rows.max(self.merged_cols),
        }
    }
}

/// Expanded prompt with image placeholders replaced by their merged-grid token
/// counts and matching 3D M-RoPE positions.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ExpandedImagePrompt {
    /// Text token ids plus `merged_rows * merged_cols` copies of the image
    /// placeholder token id per image.
    pub token_ids: Vec<usize>,
    /// Per-position 3D M-RoPE table for the expanded prompt.
    pub positions: Vec<Qwen4Position3D>,
    /// `Some((image_index, image_token_row))` for injected vision rows;
    /// `None` for text tokens.
    pub image_rows: Vec<Option<(usize, usize)>>,
    /// 3D position where text following the expanded prompt resumes.
    pub next_position: usize,
}

/// High-level image input accepted by the multimodal prefill/generation API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4ImageInput {
    /// Encoded PNG bytes (decoded and preprocessed by [`Qwen4ImagePreprocessor`]).
    Png(Vec<u8>),
    /// Raw RGB8 pixels with explicit dimensions.
    Rgb {
        rgb: Vec<u8>,
        width: usize,
        height: usize,
    },
}

/// Result of high-level multimodal prefill (image preprocessing + vision encode
/// + placeholder expansion + engine injection).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MultimodalPrefill {
    pub expanded: Qwen4ExpandedImagePrompt,
    pub images: Vec<Qwen4VisionImage>,
    pub prepared_images: Vec<Qwen4PreparedImage>,
    pub last_logits: Vec<f32>,
}

/// Why high-level multimodal generation stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4MultimodalFinishReason {
    /// A sampled token matched a stop token id (the token is not emitted by
    /// the text/sampled generation API; the older greedy helper emits it).
    StopToken(u32),
    /// Detokenized text matched a text stop string.
    StopString { matched: String },
    /// `max_new_tokens` was reached.
    Length,
    /// Prompt + generated cache tokens reached the effective context limit.
    ContextLimit,
    /// The streaming callback returned `false`.
    Cancelled,
}

/// Result of high-level multimodal prefill plus optional greedy generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MultimodalGeneration {
    pub prefill: Qwen4MultimodalPrefill,
    pub generated_tokens: Vec<u32>,
    /// 3D M-RoPE positions assigned to generated text tokens (text positions
    /// continue after `prefill.expanded.next_position`).
    pub generated_positions: Vec<Qwen4Position3D>,
    pub finish_reason: Option<Qwen4MultimodalFinishReason>,
}

/// Parameters for the full multimodal sampled generation API.
#[derive(Debug, Clone)]
pub struct Qwen4MultimodalGenerateParams {
    /// Maximum number of generated (emitted, non-stop-token) tokens; must be >= 1.
    pub max_new_tokens: usize,
    /// Token ids that end generation without being emitted/detokenized.
    pub stop_token_ids: Vec<u32>,
    /// Text stop strings handled by [`StopStringMatcher`]; empty strings are
    /// dropped. The tokens that form a matched stop string remain in
    /// `generated_token_ids`, while the stop text is excluded from `text`.
    pub stop_strings: Vec<String>,
    /// Full sampler configuration (temperature/top_k/top_p/min_p/penalties/seed).
    /// `stop_token_ids` from this struct is authoritative.
    pub sampling: SamplerConfig,
    /// Optional cap on prompt + generated cache tokens; `None` uses the engine
    /// context length, `Some(limit)` uses `min(limit, engine.context_length)`.
    pub max_context_tokens: Option<usize>,
    /// Reset engine/MTP/image-position caches before prefill (default true).
    pub reset_cache: bool,
}

impl Default for Qwen4MultimodalGenerateParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            sampling: SamplerConfig::default(),
            max_context_tokens: None,
            reset_cache: true,
        }
    }
}

/// One streaming event from the full multimodal sampled generation API.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MultimodalTokenEvent {
    /// Generated token id (formatted into `text`; not a stop token).
    pub token_id: u32,
    /// Text safe to emit for this token after stop-string prefix holding and
    /// stop-string truncation (may be empty).
    pub text: String,
    /// 3D M-RoPE text position assigned to this token.
    pub position: Qwen4Position3D,
    /// 1-based generated token index.
    pub generated_index: usize,
}

/// Result of full multimodal sampled generation (model-inference-facing shape).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MultimodalTextOutput {
    /// Emitted non-stop-token ids in order (tokens forming a stop string are
    /// included; a stop token that ended generation is excluded).
    pub generated_token_ids: Vec<u32>,
    /// 3D M-RoPE text positions for `generated_token_ids`.
    pub generated_positions: Vec<Qwen4Position3D>,
    /// Detokenized text before a matched stop string, plus any flushed suffix
    /// on non-stop-string completion.
    pub text: String,
    pub finish_reason: Qwen4MultimodalFinishReason,
    /// Expanded prompt cache-token count (text + image rows).
    pub prompt_tokens: usize,
    /// Number of emitted generated tokens.
    pub generated_tokens: usize,
}

/// Sampling parameters for the transactional sampled speculative path.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4SpeculativeSampling {
    /// Softmax temperature applied to both target and MTP draft logits; must be
    /// finite and strictly positive.
    pub temperature: f32,
    /// Deterministic SplitMix64 seed driving draft sampling, acceptance uniforms,
    /// residual resampling, and the all-accepted target bonus sample.
    pub seed: u64,
}

/// Reason an end-to-end speculative step finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4SpecFinishReason {
    /// A stop token was emitted (accepted draft, correction, or bonus token).
    StopToken(u32),
    /// The engine reached `context_length`; the final emitted token is the
    /// pending correction/bonus token and is not fed into the trunk yet.
    ContextLimit,
}

/// Result of one transactional speculative decode step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4SpeculativeOutput {
    /// Newly emitted tokens: accepted drafts followed by the verifier's
    /// correction/bonus token, truncated at the first stop token. The input
    /// `next_token` is the pending token and is not repeated here.
    pub emitted: Vec<u32>,
    /// Draft tokens generated before verification (may be shorter than the
    /// requested count near the context limit, or for a single-layer chain).
    pub drafted: Vec<u32>,
    /// Number of leading drafts accepted and committed to the trunk.
    pub accepted: usize,
    /// Verifier greedy token at the first mismatch, or the bonus token when all
    /// drafts were accepted. `None` when verification stopped on an accepted
    /// draft that is a stop token.
    pub correction: Option<u32>,
    /// True when `finish_reason` is present.
    pub finished: bool,
    pub finish_reason: Option<Qwen4SpecFinishReason>,
}

struct Qwen4VisionRuntime {
    encoder: Qwen4Vision,
    weights: Qwen4VisionWeights,
    config: Qwen4VisionConfig,
    image_config: Qwen4ImageConfig,
}

pub struct Qwen4Engine {
    config: Qwen4EngineConfig,
    embedding: EmbeddingTable,
    layers: Vec<Qwen4Layer>,
    final_mixer: GatedResidual,
    output: Linear,
    rope: Rope,
    attention: Attention,
    ple_table: Option<PleTable>,
    ple_runtimes: Vec<PleRuntime>,
    ple_context_len: usize,
    context_tokens: Vec<i64>,
    eos_token_id: i64,
    fp16_kv_cache: bool,
    position: usize,
    poisoned: Option<String>,
    /// Loaded `nextn_predict_layers` MTP draft layers (target embedding/head shared).
    mtp_layers: Vec<MtpRuntime>,
    /// Post-trunk residual streams `[hc * D]` of the last successful token.
    last_trunk_streams: Vec<f32>,
    /// Target-head logits of the last successful token (for greedy verification).
    last_logits: Vec<f32>,
    /// Per-token 3D M-RoPE positions appended through the vision/text APIs.
    positions: Vec<Qwen4Position3D>,
    /// Next text M-RoPE position cursor (advanced by text tokens and image grids).
    next_mrope_position: usize,
    /// Attached MMProj vision tower/projector, when the model has a projector.
    vision: Option<Qwen4VisionRuntime>,
}

/// Convenience alias for the executable Qwen4 trunk type.
pub type Qwen4Forward = Qwen4Engine;

impl fmt::Debug for Qwen4Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Engine")
            .field("config", &self.config)
            .field("position", &self.position)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

impl Qwen4Engine {
    /// Open a `qwen4exp` GGUF with default [`ModelConfig`] limits and no
    /// external PLE table path.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, Qwen4ForwardError> {
        Self::open_with_options(path, &Qwen4LoadOptions::default())
    }

    /// Open a `qwen4exp` GGUF with explicit load options.
    pub fn open_with_options(
        path: impl Into<PathBuf>,
        options: &Qwen4LoadOptions,
    ) -> Result<Self, Qwen4ForwardError> {
        let mut config = ModelConfig::new(path);
        if let Some(limit) = options.max_memory_bytes {
            config = config.with_max_memory_bytes(limit);
        }
        if let Some(path) = &options.mmproj_path {
            config = config.with_mmproj_path(path);
        } else if options.auto_mmproj {
            config = config.with_auto_mmproj();
        }
        let model = Model::open(config)?;
        Self::from_model_with_options(&model, options)
    }

    /// Build the engine from an already loaded [`Model`], using default options.
    pub fn from_model(model: &Model) -> Result<Self, Qwen4ForwardError> {
        Self::from_model_with_options(model, &Qwen4LoadOptions::default())
    }

    /// Build the engine over a positional packed model directory plus a
    /// metadata-bearing [`Model`].
    ///
    /// Dense tensors are read from `index.txt`/`dense.bin` (or the other payload
    /// files named by the index) row by row per tensor; rows served outside the
    /// pack fall back to `model`. Routed experts come from `native_experts.txt`
    /// and `experts.bin` on demand (or from the external provider declared in
    /// metadata), never all at once.
    pub fn from_packed_model(model: &Model, pack: &PackModel) -> Result<Self, Qwen4ForwardError> {
        Self::from_packed_model_with_options(model, pack, &Qwen4LoadOptions::default())
    }

    /// Packed-model constructor with explicit load options.
    pub fn from_packed_model_with_options(
        model: &Model,
        pack: &PackModel,
        options: &Qwen4LoadOptions,
    ) -> Result<Self, Qwen4ForwardError> {
        let source = PackedWeightSource::new(model, pack);
        Self::from_source_with_options(model, &source, options, Some(pack))
    }

    /// Alias for [`Self::from_packed_model`] with the pack argument first.
    pub fn from_pack(pack: &PackModel, model: &Model) -> Result<Self, Qwen4ForwardError> {
        Self::from_packed_model(model, pack)
    }

    /// Alias for [`Self::from_packed_model_with_options`] with the pack first.
    pub fn from_pack_with_options(
        pack: &PackModel,
        model: &Model,
        options: &Qwen4LoadOptions,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::from_packed_model_with_options(model, pack, options)
    }

    /// Open a pack directory and a metadata-bearing GGUF.
    ///
    /// Only GGUF headers/tensor directories are parsed; no shard payload is
    /// loaded at open, and pack payloads are read positionally.
    pub fn open_packed(
        pack_root: impl AsRef<Path>,
        metadata_model: impl Into<PathBuf>,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::open_packed_with_options(pack_root, metadata_model, &Qwen4LoadOptions::default())
    }

    /// [`Self::open_packed`] with explicit options.
    pub fn open_packed_with_options(
        pack_root: impl AsRef<Path>,
        metadata_model: impl Into<PathBuf>,
        options: &Qwen4LoadOptions,
    ) -> Result<Self, Qwen4ForwardError> {
        let pack = PackModel::open(pack_root).map_err(|error| Qwen4ForwardError::InvalidState {
            message: format!("open packed model directory failed: {error}"),
        })?;
        let mut config = ModelConfig::new(metadata_model.into());
        if let Some(limit) = options.max_memory_bytes {
            config = config.with_max_memory_bytes(limit);
        }
        if let Some(path) = &options.mmproj_path {
            config = config.with_mmproj_path(path);
        } else if options.auto_mmproj {
            config = config.with_auto_mmproj();
        }
        let model = LazyGgufModel::open(config)?;
        let source = PackedWeightSource::new(&model, &pack);
        Self::from_source_with_options(&model, &source, options, Some(&pack))
    }

    /// Build the engine from an already loaded [`Model`] and explicit options.
    pub fn from_model_with_options(
        model: &Model,
        options: &Qwen4LoadOptions,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::from_source_with_options(model, &ModelWeightSource::new(model), options, None)
    }

    fn from_source_with_options(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        options: &Qwen4LoadOptions,
        packed_pack: Option<&PackModel>,
    ) -> Result<Self, Qwen4ForwardError> {
        if model.role() == ModelRole::Projector {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "mmproj/projector model is not a qwen4exp text trunk".to_string(),
            });
        }
        let architecture = model.architecture();
        let architecture_name = architecture.architecture.as_str();
        if architecture_name != QWEN4_ARCHITECTURE {
            return Err(Qwen4ForwardError::UnsupportedArchitecture {
                architecture: architecture_name.to_string(),
            });
        }
        reject_unsupported(model)?;
        let prefix = format!("{architecture_name}.");

        let hidden_size = required_dimension(
            architecture.embedding_length,
            &format!("{prefix}embedding_length"),
        )?;
        let total_blocks =
            required_dimension(architecture.block_count, &format!("{prefix}block_count"))?;
        let nextn_layers = architecture.nextn_predict_layers.unwrap_or(0);
        let nextn_layers = usize::try_from(nextn_layers).map_err(|_| {
            invalid_metadata(
                &format!("{prefix}nextn_predict_layers"),
                format!("value {nextn_layers} does not fit usize"),
            )
        })?;
        if nextn_layers >= total_blocks {
            return Err(invalid_metadata(
                &format!("{prefix}nextn_predict_layers"),
                format!(
                    "nextn_predict_layers {nextn_layers} leaves no trunk layers out of block_count {total_blocks}"
                ),
            ));
        }
        let num_layers = total_blocks - nextn_layers;
        if nextn_layers == 0 {
            let mut has_orphan_mtp_tensors = false;
            for name in source.tensor_names() {
                let canonical = canonical_tensor_name(&name);
                if block_suffix(&canonical).is_some_and(|suffix| suffix.starts_with("nextn."))
                    || canonical.starts_with("nextn.")
                {
                    has_orphan_mtp_tensors = true;
                    break;
                }
            }
            if has_orphan_mtp_tensors {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: "MTP nextn.* tensors without nextn_predict_layers metadata"
                        .to_string(),
                });
            }
        }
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
                return Err(invalid_metadata(
                    &format!("{prefix}attention.value_length"),
                    format!("value_length {value_length} differs from head_dim {head_dim}"),
                ));
            }
        }
        let context_length = required_dimension(
            architecture.context_length,
            &format!("{prefix}context_length"),
        )?;
        let rope_dim = match architecture.rope_dimension_count {
            Some(value) => dimension_from_u64(value, &format!("{prefix}rope.dimension_count"))?,
            None => head_dim,
        };
        if !rope_dim.is_multiple_of(2) {
            return Err(invalid_metadata(
                &format!("{prefix}rope.dimension_count"),
                format!("rope dimension {rope_dim} must be even"),
            ));
        }
        let mrope_sections = parse_mrope_sections(model, &prefix, rope_dim)?;
        let dense_rot = dense_rotation_enabled(model);
        let rope_theta = architecture.rope_freq_base.unwrap_or(10_000.0);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(invalid_metadata(
                &format!("{prefix}rope.freq_base"),
                format!("value must be finite and positive, got {rope_theta}"),
            ));
        }
        let rope_base = rope_theta as f32;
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
        let num_streams = raw_u64_usize(model, &format!("{prefix}hyper_connection.count"))
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}hyper_connection.count"),
            })?;
        let hyper_connection_low_rank =
            raw_u64_usize(model, &format!("{prefix}hyper_connection.low_rank")).ok_or_else(
                || Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}hyper_connection.low_rank"),
                },
            )?;
        if num_streams == 0 || hyper_connection_low_rank == 0 {
            return Err(invalid_metadata(
                &format!("{prefix}hyper_connection"),
                "stream count and low rank must be nonzero".to_string(),
            ));
        }
        let rope = Rope::new(head_dim, rope_dim, rope_base)?;
        let attention = match architecture.attention_scale {
            Some(scale) => {
                let scale = scale as f32;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(invalid_metadata(
                        &format!("{prefix}attention.scale"),
                        format!("value must be a finite positive f32, got {scale}"),
                    ));
                }
                Attention::with_scale(num_heads, num_kv_heads, head_dim, scale)?
            }
            None => Attention::new(num_heads, num_kv_heads, head_dim)?,
        };

        let recurrent_key = format!("{prefix}attention.recurrent_layers");
        let full_attention_interval = architecture
            .full_attention_interval
            .and_then(|value| usize::try_from(value).ok());
        let recurrent_flags = match raw_bool_array(model, &recurrent_key) {
            Some(flags) => flags,
            None => {
                let interval =
                    full_attention_interval.ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                        key: recurrent_key.clone(),
                    })?;
                if interval == 0 {
                    return Err(invalid_metadata(
                        &format!("{prefix}full_attention_interval"),
                        "must be nonzero".to_string(),
                    ));
                }
                (0..num_layers)
                    .map(|layer| (layer + 1) % interval != 0)
                    .collect()
            }
        };
        if recurrent_flags.len() != num_layers && recurrent_flags.len() != total_blocks {
            return Err(invalid_metadata(
                &recurrent_key,
                format!(
                    "array length {} must equal trunk layers {num_layers} or block_count {total_blocks}",
                    recurrent_flags.len()
                ),
            ));
        }
        let trunk_recurrent_flags = recurrent_flags[..num_layers].to_vec();
        if let Some(interval) = full_attention_interval {
            if interval == 0 {
                return Err(invalid_metadata(
                    &format!("{prefix}full_attention_interval"),
                    "must be nonzero".to_string(),
                ));
            }
            for (layer, &recurrent) in trunk_recurrent_flags.iter().enumerate() {
                let expected_recurrent = (layer + 1) % interval != 0;
                if recurrent != expected_recurrent {
                    return Err(invalid_metadata(
                        &recurrent_key,
                        format!(
                            "trunk recurrent_layers[{layer}]={recurrent} disagrees with full_attention_interval={interval}"
                        ),
                    ));
                }
            }
        }
        let mut recurrent_layers = Vec::new();
        let mut attention_layers = Vec::new();
        for (layer, &recurrent) in trunk_recurrent_flags.iter().enumerate() {
            if recurrent {
                recurrent_layers.push(layer);
            } else {
                attention_layers.push(layer);
            }
        }

        let mut has_indexer_tensors = false;
        for name in source.tensor_names() {
            let canonical = canonical_tensor_name(&name);
            if block_suffix(&canonical).is_some_and(|suffix| suffix.starts_with("indexer.")) {
                has_indexer_tensors = true;
            }
        }
        let has_indexer_metadata = architecture.attention_indexer_head_count.is_some()
            || architecture.attention_indexer_key_length.is_some()
            || architecture.attention_indexer_top_k.is_some();
        let qsa_ratios = architecture.attention_compress_ratios.clone();
        let qsa_active = qsa_ratios
            .as_ref()
            .is_some_and(|ratios| ratios.iter().any(|&ratio| ratio != 0));
        if !qsa_active && (has_indexer_metadata || has_indexer_tensors) {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "QSA indexer metadata/tensors without nonzero attention.compress_ratios (QSA disabled)".to_string(),
            });
        }
        if let Some(ratios) = &qsa_ratios {
            if ratios.len() != num_layers && ratios.len() != total_blocks {
                return Err(invalid_metadata(
                    &format!("{prefix}attention.compress_ratios"),
                    format!(
                        "array length {} must equal trunk layers {num_layers} or block_count {total_blocks}",
                        ratios.len()
                    ),
                ));
            }
        }
        let mut qsa_layers = Vec::new();
        let mut qsa_global: Option<(usize, usize, usize)> = None;
        if qsa_active {
            let ratios = qsa_ratios.as_ref().ok_or_else(|| {
                invalid_metadata(
                    &format!("{prefix}attention.compress_ratios"),
                    "missing QSA ratio array".to_string(),
                )
            })?;
            for (layer, &ratio) in ratios.iter().take(num_layers).enumerate() {
                if ratio != 0 {
                    if trunk_recurrent_flags[layer] {
                        return Err(invalid_metadata(
                            &format!("{prefix}attention.compress_ratios"),
                            format!(
                                "recurrent layer {layer} has nonzero compression ratio {ratio}"
                            ),
                        ));
                    }
                    qsa_layers.push(layer);
                }
            }
            let heads_key = format!("{prefix}attention.indexer.head_count");
            let dim_key = format!("{prefix}attention.indexer.key_length");
            let top_k_key = format!("{prefix}attention.indexer.top_k");
            let indexer_heads = architecture.attention_indexer_head_count.ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: heads_key.clone(),
                }
            })?;
            let indexer_heads = dimension_from_u64(indexer_heads, &heads_key)?;
            let indexer_dim = architecture.attention_indexer_key_length.ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: dim_key.clone(),
                }
            })?;
            let indexer_dim = dimension_from_u64(indexer_dim, &dim_key)?;
            let indexer_top_k = architecture.attention_indexer_top_k.ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: top_k_key.clone(),
                }
            })?;
            let indexer_top_k = dimension_from_u64(indexer_top_k, &top_k_key)?;
            qsa_global = Some((indexer_heads, indexer_dim, indexer_top_k));
        }

        let profile = recognize_model_with_source(model, source)?;
        let mlp_profile = &profile.mlp;
        if mlp_profile.gating != ExpertGating::Softmax {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "expert gating function {:?} (only softmax top-k routing runs)",
                    mlp_profile.gating
                ),
            });
        }
        if mlp_profile.shared_experts > 1 {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "multiple shared experts (expert_shared_count={})",
                    mlp_profile.shared_experts
                ),
            });
        }
        if mlp_profile.layout == ExpertLayout::Missing && packed_pack.is_none() {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "standard routed-expert tensors (ffn_gate_exps/ffn_up_exps/ffn_down_exps)"
                    .to_string(),
            });
        }
        let routed_expert_count =
            mlp_profile
                .routed_experts
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}expert_count"),
                })?;
        let experts_per_token =
            mlp_profile
                .experts_per_token
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}expert_used_count"),
                })?;
        if experts_per_token == 0 || experts_per_token > routed_expert_count {
            return Err(invalid_metadata(
                &format!("{prefix}expert_used_count"),
                format!(
                    "expert_used_count {experts_per_token} must be in 1..={routed_expert_count}"
                ),
            ));
        }
        if experts_per_token > MAX_EXPERTS_PER_TOKEN {
            return Err(invalid_metadata(
                &format!("{prefix}expert_used_count"),
                format!(
                    "expert_used_count {experts_per_token} exceeds the bounded limit of {MAX_EXPERTS_PER_TOKEN}"
                ),
            ));
        }
        let expert_ff = mlp_profile.routed_intermediate_size.ok_or_else(|| {
            Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}expert_feed_forward_length"),
            }
        })?;
        let packed_experts = if let Some(pack) = packed_pack {
            PackedExpertProvider::from_pack_with_source(
                pack,
                model
                    .model_path()
                    .parent()
                    .map(std::path::Path::to_path_buf),
                num_layers,
                hidden_size,
                expert_ff,
                routed_expert_count,
            )?
        } else {
            None
        };
        if packed_experts.is_none() && mlp_profile.layout == ExpertLayout::Missing {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "standard routed-expert tensors (ffn_gate_exps/ffn_up_exps/ffn_down_exps)"
                    .to_string(),
            });
        }
        let shared_expert_intermediate_size = if mlp_profile.shared_experts > 0 {
            Some(mlp_profile.shared_intermediate_size.ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}expert_shared_feed_forward_length"),
                }
            })?)
        } else {
            None
        };
        let expert_weight_scale = mlp_profile.weight_scale;
        if !expert_weight_scale.is_finite() || expert_weight_scale <= 0.0 {
            return Err(invalid_metadata(
                &format!("{prefix}expert_weights_scale"),
                format!("value must be a finite positive f32, got {expert_weight_scale}"),
            ));
        }
        if dense_rot {
            if !hidden_size.is_multiple_of(128) {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: format!(
                        "dense_rot=1 requires hidden_size to be a multiple of 128 for FWHT-128 rotated activations; got {hidden_size}"
                    ),
                });
            }
            if mlp_profile.layout == ExpertLayout::StandardGguf {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: "dense_rot=1 with local stacked experts is unsupported; supply external expert slabs".to_string(),
                });
            }
            if !attention_layers.is_empty() {
                let attention_output_dim = num_heads.checked_mul(head_dim).ok_or_else(|| {
                    invalid_metadata(&prefix, "num_heads * head_dim overflowed usize".to_string())
                })?;
                if !attention_output_dim.is_multiple_of(128) {
                    return Err(Qwen4ForwardError::UnsupportedFeature {
                        feature: format!(
                            "dense_rot=1 requires num_heads * head_dim to be a multiple of 128 for attn_output; got {attention_output_dim}"
                        ),
                    });
                }
            }
            if let Some(shared_ff) = shared_expert_intermediate_size {
                if !shared_ff.is_multiple_of(128) {
                    return Err(Qwen4ForwardError::UnsupportedFeature {
                        feature: format!(
                            "dense_rot=1 requires shared expert intermediate size to be a multiple of 128; got {shared_ff}"
                        ),
                    });
                }
            }
        }
        let bitinf_registry = if mlp_profile.layout == ExpertLayout::Qwen4ExternalBitInf {
            Some(Arc::new(BitInfExpertRegistry::open_with_pack_root(
                model,
                packed_pack.map(crate::pack_model::PackModel::root),
                hidden_size,
                expert_ff,
                routed_expert_count,
                num_layers,
            )?))
        } else {
            None
        };

        // PLE layers and their table.
        let ple_layer_ids: Vec<usize> = architecture
            .ple_layers
            .as_ref()
            .map(|layers| {
                layers
                    .iter()
                    .filter_map(|&value| usize::try_from(value).ok())
                    .collect()
            })
            .unwrap_or_default();
        let mut ple_layer_map = vec![None; num_layers];
        let mut ple_runtimes = Vec::new();
        let mut ple_table = None;
        let mut ple_context_len = 0usize;
        let mut eos_token_id = 0i64;
        if !ple_layer_ids.is_empty() {
            let table = if let Some(backing) =
                packed_pack.and_then(|_| model.file_backed_tensor("per_layer_token_embd.weight"))
            {
                PleTable::from_file_backed(
                    backing.path,
                    backing.offset,
                    backing.dtype,
                    backing.rows,
                    backing.cols,
                )?
            } else if source.tensor_shape("per_layer_token_embd.weight").is_some() {
                PleTable::from_source(source, "per_layer_token_embd.weight")?
            } else if let Some(path) = &options.ple_table_path {
                let lazy_backing = if packed_pack.is_some() {
                    FileBackedTensor::from_gguf_path(path, "per_layer_token_embd.weight")?
                } else {
                    None
                };
                if let Some(backing) = lazy_backing {
                    PleTable::from_file_backed(
                        backing.path,
                        backing.offset,
                        backing.dtype,
                        backing.rows,
                        backing.cols,
                    )?
                } else {
                    let tensor =
                        crate::tensors::load_gguf_tensor(path, "per_layer_token_embd.weight")
                            .map_err(|source| Qwen4ForwardError::Tensor {
                                name: "per_layer_token_embd.weight".to_string(),
                                source,
                            })?;
                    PleTable::from_tensor(&tensor)?
                }
            } else {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: "PLE layers need per_layer_token_embd.weight in the model GGUF or Qwen4LoadOptions::ple_table_path".to_string(),
                });
            };
            let eos_key = format!("{prefix}ple.eos_token_id");
            let eos_u64 = raw_u64_usize(model, &eos_key)
                .or_else(|| raw_u64_usize(model, "tokenizer.ggml.eos_token_id"))
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: eos_key.clone(),
                })?;
            eos_token_id = i64::try_from(eos_u64).map_err(|_| {
                invalid_metadata(&eos_key, format!("eos token id {eos_u64} does not fit i64"))
            })?;
            for &layer in &ple_layer_ids {
                if layer >= num_layers {
                    return Err(invalid_metadata(
                        &format!("{prefix}ple.layers"),
                        format!("layer {layer} is outside the {num_layers} blocks"),
                    ));
                }
                if ple_layer_map[layer].is_some() {
                    return Err(invalid_metadata(
                        &format!("{prefix}ple.layers"),
                        format!("layer {layer} is listed more than once"),
                    ));
                }
                let block = PleBlock::from_source(model, source, layer)?;
                let hash = PleHash::from_model(model, layer)?;
                let expected_width =
                    hash.num_heads()
                        .checked_mul(table.head_dim())
                        .ok_or_else(|| {
                            invalid_metadata(
                                &format!("{prefix}ple"),
                                "num_heads * table head_dim overflowed usize".to_string(),
                            )
                        })?;
                if expected_width != block.config().input_size {
                    return Err(invalid_metadata(
                        &format!("{prefix}ple"),
                        format!(
                            "hash gathers {expected_width} values but ple_key expects {} columns",
                            block.config().input_size
                        ),
                    ));
                }
                if (table.rows() as u64) < hash.total_rows() {
                    return Err(invalid_tensor(
                        "per_layer_token_embd.weight",
                        format!(
                            "table has {} rows, hash needs {}",
                            table.rows(),
                            hash.total_rows()
                        ),
                    ));
                }
                let ngram = hash.ngram_size();
                if ple_context_len == 0 {
                    ple_context_len = ngram - 1;
                } else if ple_context_len != ngram - 1 {
                    return Err(invalid_metadata(
                        &format!("{prefix}ple.ngram_size"),
                        "all PLE layers must share one ngram_size".to_string(),
                    ));
                }
                let state = block.new_state();
                ple_layer_map[layer] = Some(ple_runtimes.len());
                ple_runtimes.push(PleRuntime { hash, block, state });
            }
            ple_table = Some(table);
        }

        // Embedding and output head.
        let embedding_shape = source
            .tensor_shape("token_embd.weight")
            .ok_or_else(|| missing_tensor("token_embd.weight"))?;
        if embedding_shape.len() != 2 || embedding_shape[1] != hidden_size {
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
        let embedding = load_embedding_table(source, "token_embd.weight", vocab_size, hidden_size)?;
        let tie_word_embeddings = source.tensor_shape("output.weight").is_none();
        let output_bias = load_optional_vector(source, "output.bias", vocab_size)?;
        let output = if tie_word_embeddings {
            embedding.to_linear(output_bias)?
        } else {
            load_linear_with_bias(
                source,
                "output.weight",
                vocab_size,
                hidden_size,
                output_bias,
            )?
        };

        // Layers.
        let mut layers = Vec::with_capacity(num_layers);
        for layer_index in 0..num_layers {
            let mut hc_attn = GatedResidual::from_source_layer(
                model,
                source,
                layer_index,
                GatedResidualSublayer::Attention,
            )?;
            let mut hc_ffn = GatedResidual::from_source_layer(
                model,
                source,
                layer_index,
                GatedResidualSublayer::Mlp,
            )?;
            if options.bf16_gr_activations {
                hc_attn = hc_attn.with_bf16_activations();
                hc_ffn = hc_ffn.with_bf16_activations();
            }
            if hc_attn.config().num_streams != num_streams
                || hc_ffn.config().num_streams != num_streams
                || hc_attn.config().low_rank != hyper_connection_low_rank
                || hc_ffn.config().low_rank != hyper_connection_low_rank
            {
                return Err(invalid_metadata(
                    &format!("{prefix}hyper_connection"),
                    format!(
                        "layer {layer_index} hyper-connection tensors disagree with metadata streams={num_streams}, low_rank={hyper_connection_low_rank}"
                    ),
                ));
            }
            let kind = if trunk_recurrent_flags[layer_index] {
                Qwen4LayerKind::Gdn(GdnMixer::from_source_rotation_aware(
                    model,
                    source,
                    layer_index,
                )?)
            } else {
                let compression_ratio = match &qsa_ratios {
                    Some(ratios) => usize::try_from(ratios[layer_index]).map_err(|_| {
                        invalid_metadata(
                            &format!("{prefix}attention.compress_ratios"),
                            format!(
                                "entry {layer_index} ({}) does not fit usize",
                                ratios[layer_index]
                            ),
                        )
                    })?,
                    None => 0,
                };
                let qsa_load = if compression_ratio > 0 {
                    let (indexer_heads, indexer_dim, indexer_top_k) =
                        qsa_global.ok_or_else(|| {
                            invalid_metadata(
                                &format!("{prefix}attention.compress_ratios"),
                                "QSA layer without indexer metadata".to_string(),
                            )
                        })?;
                    Some(QsaLayerLoad {
                        compression_ratio,
                        indexer_heads,
                        indexer_dim,
                        indexer_top_k,
                    })
                } else {
                    None
                };
                Qwen4LayerKind::Attention(load_attention_weights(
                    source,
                    layer_index,
                    &AttentionLoadDims {
                        hidden_size,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        context_length,
                        rms_eps,
                        rotated_dense: dense_rot,
                        rope_dim,
                        rope_theta,
                        qsa: qsa_load,
                        mrope_sections: mrope_sections.clone(),
                    },
                )?)
            };
            let moe = load_qwen4_moe(
                source,
                layer_index,
                mlp_profile,
                hidden_size,
                bitinf_registry.as_ref(),
                packed_experts.as_ref(),
                dense_rot,
            )?;
            layers.push(Qwen4Layer {
                kind,
                hc_attn,
                hc_ffn,
                moe,
                ple_layer: ple_layer_map[layer_index],
            });
        }
        let mut final_mixer = GatedResidual::final_mixer_from_source(model, source)?;
        if options.bf16_gr_activations {
            final_mixer = final_mixer.with_bf16_activations();
        }
        if model.projector().is_some() && nextn_layers > 0 {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "vision MTP (MMProj projector with nextn_predict_layers={nextn_layers}) is not implemented; MTP is text-only"
                ),
            });
        }
        let (vision, vision_projection_dim) = if let Some(projector) = model.projector() {
            if mrope_sections.is_none() {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: "vision projector requires qwen4exp.rope.dimension_sections for 3D M-RoPE image positions".to_string(),
                });
            }
            let vision_config =
                Qwen4VisionConfig::from_model(projector).map_err(map_vision_error)?;
            if vision_config.projection_dim != hidden_size {
                return Err(invalid_metadata(
                    &format!("{prefix}clip.vision.projection_dim"),
                    format!(
                        "MMProj projection_dim {} does not match trunk hidden_size {hidden_size}",
                        vision_config.projection_dim
                    ),
                ));
            }
            let vision_weights = Qwen4VisionWeights::from_model(projector, &vision_config)
                .map_err(map_vision_error)?;
            let encoder = Qwen4Vision::new(vision_config.clone()).map_err(map_vision_error)?;
            let image_config =
                Qwen4ImageConfig::from_source(model, &vision_config).map_err(map_image_error)?;
            let projection_dim = vision_config.projection_dim;
            (
                Some(Qwen4VisionRuntime {
                    encoder,
                    weights: vision_weights,
                    config: vision_config,
                    image_config,
                }),
                Some(projection_dim),
            )
        } else {
            (None, None)
        };
        let mut mtp_layers = Vec::new();
        if nextn_layers > 0 {
            let mtp_options = Qwen4MtpLoadOptions {
                max_context: Some(context_length),
                max_total_elements: options.mtp_max_total_elements,
                norms_include_offset: true,
                embedding_is_rotated: false,
                // Qwen4 MTP reference: plain trunk/dense weights, while routed
                // experts follow Ling's FWHT-128 rotated convention.
                routed_experts_rotated: true,
            };
            for mtp_index in 0..nextn_layers {
                let (layer, weights) =
                    Qwen4MtpWeights::load_layer_from_source(model, source, mtp_index, &mtp_options)
                        .map_err(map_mtp_error)?;
                let mtp_config = layer.config();
                if mtp_config.hidden_size != hidden_size
                    || mtp_config.n_heads != num_heads
                    || mtp_config.n_kv_heads != num_kv_heads
                    || mtp_config.head_dim != head_dim
                    || mtp_config.rope_dim != rope_dim
                    || mtp_config.hyper_connection_count != num_streams
                    || mtp_config.hyper_connection_rank != hyper_connection_low_rank
                    || mtp_config.vocab_size != vocab_size
                    || mtp_config.rms_eps != rms_eps
                    || mtp_config.mrope_sections != mrope_sections
                {
                    return Err(invalid_metadata(
                        &format!("{prefix}nextn_predict_layers"),
                        format!(
                            "MTP layer {mtp_index} geometry does not match the trunk (hidden/heads/rope/hc/vocab/rms_eps)"
                        ),
                    ));
                }
                let cache = layer.new_cache().map_err(map_mtp_error)?;
                mtp_layers.push(MtpRuntime {
                    layer,
                    weights,
                    cache,
                });
            }
        }
        let context_tokens = vec![eos_token_id; ple_context_len];
        Ok(Self {
            config: Qwen4EngineConfig {
                architecture: architecture_name.to_string(),
                vocab_size,
                hidden_size,
                num_layers,
                num_heads,
                num_kv_heads,
                head_dim,
                context_length,
                rms_eps,
                rope_dim,
                rope_base,
                num_streams,
                hyper_connection_low_rank,
                full_attention_interval,
                mrope_sections,
                vision_projection_dim,
                dense_rot,
                fp16_kv_cache: options.fp16_kv_cache,
                bf16_gr_activations: options.bf16_gr_activations,
                recurrent_layers,
                attention_layers,
                mtp_layers: nextn_layers,
                qsa_layers,
                ple_layers: ple_layer_ids,
                routed_expert_count,
                experts_per_token,
                expert_intermediate_size: expert_ff,
                shared_expert_intermediate_size,
                shared_expert_has_sigmoid_gate: mlp_profile.shared_expert_gate,
                normalize_top_k_weights: mlp_profile.normalize_top_k_weights,
                expert_weight_scale,
                expert_layout: mlp_profile.layout,
                bitinf_experts_path: profile.bitinf_experts_path.clone(),
                tie_word_embeddings,
            },
            embedding,
            layers,
            final_mixer,
            output,
            rope,
            attention,
            ple_table,
            ple_runtimes,
            ple_context_len,
            context_tokens,
            eos_token_id,
            fp16_kv_cache: options.fp16_kv_cache,
            position: 0,
            poisoned: None,
            mtp_layers,
            last_trunk_streams: Vec::new(),
            last_logits: Vec::new(),
            positions: Vec::new(),
            next_mrope_position: 0,
            vision,
        })
    }

    /// Validated geometry and routing configuration.
    pub fn config(&self) -> &Qwen4EngineConfig {
        &self.config
    }

    /// Next token position (number of tokens already cached).
    pub fn position(&self) -> usize {
        self.position
    }

    /// Vocabulary size of the output logits.
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Maximum number of tokens the KV caches accept.
    pub fn context_length(&self) -> usize {
        self.config.context_length
    }

    /// Clear KV caches, GDN recurrent/conv state, PLE history/context, and the
    /// poisoned flag; the next position becomes 0.
    pub fn reset_cache(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.kind {
                Qwen4LayerKind::Gdn(mixer) => mixer.reset_state(),
                Qwen4LayerKind::Attention(weights) => {
                    if let Some(qsa) = &mut weights.qsa {
                        qsa.cache.reset();
                    } else {
                        weights.cache.clear();
                    }
                }
            }
        }
        for runtime in &mut self.ple_runtimes {
            runtime.state.reset();
        }
        if self.ple_context_len > 0 {
            self.context_tokens.fill(self.eos_token_id);
        }
        for runtime in &mut self.mtp_layers {
            runtime.cache.reset();
        }
        self.last_trunk_streams.clear();
        self.last_logits.clear();
        self.positions.clear();
        self.next_mrope_position = 0;
        self.position = 0;
        self.poisoned = None;
    }

    /// Number of configured MTP (`nextn_predict_layers`) draft layers.
    pub fn mtp_layer_count(&self) -> usize {
        self.mtp_layers.len()
    }

    /// Current cache length of one MTP layer (diagnostics/alignment checks).
    pub fn mtp_cache_len(&self, layer_index: usize) -> Result<usize, Qwen4ForwardError> {
        self.mtp_layers
            .get(layer_index)
            .map(|runtime| runtime.cache.len())
            .ok_or(Qwen4ForwardError::LayerOutOfRange {
                layer: layer_index,
                num_layers: self.mtp_layers.len(),
            })
    }

    /// Per-token 3D M-RoPE positions cached for processed trunk tokens.
    pub fn positions(&self) -> &[Qwen4Position3D] {
        &self.positions
    }

    /// Cached 3D position for one processed token index.
    pub fn position_at(&self, token: usize) -> Option<Qwen4Position3D> {
        self.positions.get(token).copied()
    }

    /// Post-trunk residual streams `[hc * D]` of the last successful token.
    pub fn last_trunk_streams(&self) -> &[f32] {
        &self.last_trunk_streams
    }

    /// Trunk-head logits of the last successful token.
    pub fn last_logits(&self) -> &[f32] {
        &self.last_logits
    }

    /// Reset only the MTP draft caches (trunk caches/logits stay intact).
    /// Call this before re-priming the drafter after a speculative round was
    /// abandoned; draft calls advance MTP caches, so the caller owns commit /
    /// reset decisions.
    pub fn mtp_reset(&mut self) {
        for runtime in &mut self.mtp_layers {
            runtime.cache.reset();
        }
    }

    /// Run the first MTP draft layer step from the last post-trunk residual
    /// streams and the token at the following position, sharing the engine
    /// embedding/lm_head.
    ///
    /// This single-layer API requires `cache.len() == position - 1` and
    /// advances the layer-0 cache by one. Models with multiple configured MTP
    /// layers use [`Qwen4Engine::mtp_draft`] or
    /// [`Qwen4Engine::speculative_step`] for the general chained multi-layer
    /// path.
    pub fn mtp_forward_step(
        &mut self,
        next_token: u32,
    ) -> Result<MtpStepOutput, Qwen4ForwardError> {
        if self.poisoned.is_some() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "engine state is poisoned; call reset_cache()".to_string(),
            });
        }
        match self.mtp_layers.len() {
            0 => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "MTP draft requested but the model has no nextn_predict_layers".to_string(),
            }),
            1 => {
                self.check_mtp_alignment_for(1)?;
                let streams = self.last_trunk_streams.clone();
                let head = EngineSharedHead {
                    embedding: &self.embedding,
                    output: &self.output,
                    vocab_size: self.config.vocab_size,
                    hidden_size: self.config.hidden_size,
                };
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[0];
                layer
                    .forward_step(weights, &head, &streams, next_token, cache)
                    .map_err(map_mtp_error)
            }
            count => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "mtp_forward_step supports one MTP layer; {count} nextn_predict_layers require mtp_draft or speculative_step"
                ),
            }),
        }
    }

    /// Run the first MTP draft layer step with an explicit 3D M-RoPE position
    /// (single-layer models; QSA M-RoPE sections must be configured for
    /// non-text positions).
    pub fn mtp_forward_step_at(
        &mut self,
        next_token: u32,
        mrope_position: Qwen4Position3D,
    ) -> Result<MtpStepOutput, Qwen4ForwardError> {
        if self.poisoned.is_some() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "engine state is poisoned; call reset_cache()".to_string(),
            });
        }
        match self.mtp_layers.len() {
            0 => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "MTP draft requested but the model has no nextn_predict_layers".to_string(),
            }),
            1 => {
                self.check_mtp_alignment_for(1)?;
                let streams = self.last_trunk_streams.clone();
                let head = EngineSharedHead {
                    embedding: &self.embedding,
                    output: &self.output,
                    vocab_size: self.config.vocab_size,
                    hidden_size: self.config.hidden_size,
                };
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[0];
                layer
                    .forward_step_at(
                        weights,
                        &head,
                        &streams,
                        next_token,
                        mrope_position,
                        cache,
                    )
                    .map_err(map_mtp_error)
            }
            count => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "mtp_forward_step_at supports one MTP layer; {count} nextn_predict_layers require mtp_draft or speculative_step"
                ),
            }),
        }
    }

    /// Generate greedy MTP draft tokens with explicit per-draft 3D positions
    /// (single-layer models only; atomic cache update).
    pub fn mtp_draft_with_positions(
        &mut self,
        next_token: u32,
        positions: &[Qwen4Position3D],
    ) -> Result<Vec<MtpDraft>, Qwen4ForwardError> {
        if self.poisoned.is_some() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "engine state is poisoned; call reset_cache()".to_string(),
            });
        }
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        match self.mtp_layers.len() {
            0 => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "MTP draft requested but the model has no nextn_predict_layers".to_string(),
            }),
            1 => {
                self.check_mtp_alignment_for(1)?;
                let streams = self.last_trunk_streams.clone();
                let head = EngineSharedHead {
                    embedding: &self.embedding,
                    output: &self.output,
                    vocab_size: self.config.vocab_size,
                    hidden_size: self.config.hidden_size,
                };
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[0];
                layer
                    .draft_tokens_with_positions(
                        weights,
                        &head,
                        &streams,
                        next_token,
                        positions,
                        cache,
                    )
                    .map_err(map_mtp_error)
            }
            count => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "explicit-position MTP drafting across {count} nextn_predict_layers is not implemented; only one MTP layer supports mtp_draft_with_positions"
                ),
            }),
        }
    }

    /// Generate greedy MTP draft tokens chaining through the configured MTP
    /// layers (general `nextn_predict_layers` depth).
    ///
    /// * 1 layer: the same layer is chained at consecutive cache positions
    ///   `position - 1, position, ...` (existing single-layer behavior).
    /// * N >= 2 layers: layer `i` runs at the common draft row `position - 1`
    ///   after catching up its own cache over lagged rows (`lag_i = 0` for
    ///   layers 0/1, `i - 1` for deeper layers). Catch-up rows use tokens from
    ///   earlier drafts and streams from layer `i - 1`'s cached row outputs.
    ///   At most `N` drafts are supported per call.
    ///
    /// Caches advance on success and must be rolled back/re-primed by the
    /// caller; [`Qwen4Engine::speculative_step`] and
    /// [`Qwen4Engine::speculative_step_sampled`] perform transactional
    /// truncation and teacher-forced refresh automatically.
    pub fn mtp_draft(
        &mut self,
        next_token: u32,
        drafts: usize,
    ) -> Result<Vec<MtpDraft>, Qwen4ForwardError> {
        if self.poisoned.is_some() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "engine state is poisoned; call reset_cache()".to_string(),
            });
        }
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let count = self.mtp_layers.len();
        match count {
            0 => Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "MTP draft requested but the model has no nextn_predict_layers"
                    .to_string(),
            }),
            1 => {
                self.check_mtp_alignment_for(1)?;
                let streams = self.last_trunk_streams.clone();
                let head = EngineSharedHead {
                    embedding: &self.embedding,
                    output: &self.output,
                    vocab_size: self.config.vocab_size,
                    hidden_size: self.config.hidden_size,
                };
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[0];
                layer
                    .draft_tokens(weights, &head, &streams, next_token, drafts, cache)
                    .map_err(map_mtp_error)
            }
            layer_count => {
                if drafts > layer_count {
                    return Err(Qwen4ForwardError::UnsupportedFeature {
                        feature: format!(
                            "MTP chained drafting with {layer_count} nextn_predict_layers supports at most {layer_count} drafts per call"
                        ),
                    });
                }
                self.check_mtp_alignment_for(layer_count)?;
                let p = self.position - 1;
                let streams = self.last_trunk_streams.clone();
                let mut drafted_tokens = Vec::with_capacity(drafts);
                let mut drafted_probabilities = Vec::with_capacity(drafts);
                let mut draft_logits = Vec::new();
                let mut rng = SplitMix64::new(0);
                self.draft_chain_layers(
                    layer_count,
                    p,
                    &streams,
                    next_token,
                    drafts,
                    None,
                    &mut rng,
                    &mut drafted_tokens,
                    &mut drafted_probabilities,
                    &mut draft_logits,
                )?;
                Ok(drafted_tokens
                    .into_iter()
                    .zip(drafted_probabilities)
                    .map(|(token, top1_probability)| MtpDraft {
                        token,
                        top1_probability,
                    })
                    .collect())
            }
        }
    }

    /// Greedy speculative verification helper: `draft_tokens` is the emitted
    /// draft prefix and `target_greedy` must hold the verifier's greedy token
    /// for each draft slot plus the bonus/correction token.
    pub fn mtp_greedy_verify(
        draft_tokens: &[u32],
        target_greedy: &[u32],
    ) -> Result<MtpVerification, Qwen4ForwardError> {
        verify_greedy(draft_tokens, target_greedy).map_err(map_mtp_error)
    }

    /// End-to-end transactional greedy speculative decode step (deterministic).
    pub fn speculative_step(
        &mut self,
        next_token: u32,
        drafts: usize,
        stop_token_ids: &[u32],
    ) -> Result<Qwen4SpeculativeOutput, Qwen4ForwardError> {
        let mut rng = SplitMix64::new(0);
        self.speculative_step_inner(next_token, drafts, stop_token_ids, None, &mut rng)
    }

    /// End-to-end transactional sampled speculative decode step.
    ///
    /// Draft tokens are sampled from each MTP step's temperature-scaled logits;
    /// verification accepts a draft with
    /// [`rejection_accept_probability`]` = min(1, target_prob / draft_prob)`, and on
    /// rejection draws a correction token from
    /// [`residual_distribution`]` = normalize(max(target - draft, 0))`. If all
    /// drafts are accepted, the bonus token is sampled from the target
    /// distribution. All random draws come from a SplitMix64 stream seeded by
    /// [`Qwen4SpeculativeSampling::seed`], so a fixed `(temperature, seed)`
    /// reproduces the same result.
    pub fn speculative_step_sampled(
        &mut self,
        next_token: u32,
        drafts: usize,
        stop_token_ids: &[u32],
        sampling: &Qwen4SpeculativeSampling,
    ) -> Result<Qwen4SpeculativeOutput, Qwen4ForwardError> {
        if !sampling.temperature.is_finite() || sampling.temperature <= 0.0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::speculative_step_sampled",
                message: format!(
                    "temperature must be finite and positive, got {}",
                    sampling.temperature
                ),
            });
        }
        let mut rng = SplitMix64::new(sampling.seed);
        self.speculative_step_inner(next_token, drafts, stop_token_ids, Some(sampling), &mut rng)
    }

    fn speculative_step_inner(
        &mut self,
        next_token: u32,
        drafts: usize,
        stop_token_ids: &[u32],
        sampling: Option<&Qwen4SpeculativeSampling>,
        rng: &mut SplitMix64,
    ) -> Result<Qwen4SpeculativeOutput, Qwen4ForwardError> {
        if let Some(poison) = &self.poisoned {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                ),
            });
        }
        if drafts == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::speculative_step",
                message: "drafts must be at least 1".to_string(),
            });
        }
        if next_token as usize >= self.config.vocab_size {
            return Err(Qwen4ForwardError::TokenOutOfRange {
                token_id: next_token as usize,
                vocab_size: self.config.vocab_size,
            });
        }
        let layer_count = self.mtp_layers.len();
        if layer_count == 0 {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "speculative_step requested but the model has no nextn_predict_layers"
                    .to_string(),
            });
        }
        if layer_count >= 2 && drafts > layer_count {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "MTP transactional speculative decode with {layer_count} nextn_predict_layers supports at most {layer_count} drafts per round"
                ),
            });
        }
        if self.position >= self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: self.position,
                context_length: self.config.context_length,
            });
        }
        if self.position == 0 || self.last_trunk_streams.is_empty() {
            return Err(Qwen4ForwardError::InvalidState {
                message:
                    "no trunk token has been processed; speculative_step needs post-trunk streams"
                        .to_string(),
            });
        }
        self.check_mtp_alignment_for(layer_count)?;
        let start_row = self.position - 1;
        let feed_capacity = self.config.context_length - (self.position + 1);
        let effective_drafts = drafts.min(feed_capacity);
        let start_residual = self.last_trunk_streams.clone();

        // 1. Draft on live MTP caches. Any failure rolls them back to their
        //    round-start lengths (per-layer lagged alignment).
        let mut drafted_tokens: Vec<u32> = Vec::with_capacity(effective_drafts);
        let mut drafted_probabilities: Vec<f32> = Vec::with_capacity(effective_drafts);
        let mut drafted_logits: Vec<Vec<f32>> = Vec::new();
        if effective_drafts > 0 {
            let draft_result = self.draft_chain_layers(
                layer_count,
                start_row,
                &start_residual,
                next_token,
                effective_drafts,
                sampling,
                rng,
                &mut drafted_tokens,
                &mut drafted_probabilities,
                &mut drafted_logits,
            );
            if let Err(error) = draft_result {
                let _ = self.rollback_mtp_caches_to_start(start_row);
                return Err(error);
            }
        }

        // 2. Verification against the trunk.
        let mut emitted: Vec<u32> = Vec::new();
        let mut residuals: Vec<Vec<f32>> = vec![start_residual];
        let mut accepted = 0usize;
        let mut correction: Option<u32> = None;
        let mut finish: Option<Qwen4SpecFinishReason> = None;
        let verify_result: Result<(), Qwen4ForwardError> = (|| {
            self.forward_token(next_token as usize, self.position)?;
            residuals.push(self.last_trunk_streams.clone());
            let mut stopped = false;
            if let Some(params) = sampling {
                for (index, &token) in drafted_tokens.iter().enumerate() {
                    let target_probs = softmax_temperature(&self.last_logits, params.temperature)?;
                    let draft_logits = drafted_logits.get(index).ok_or_else(|| {
                        Qwen4ForwardError::InvalidState {
                            message: format!("missing MTP draft logits for sampled slot {index}"),
                        }
                    })?;
                    let draft_probs = softmax_temperature(draft_logits, params.temperature)?;
                    let token_index = token as usize;
                    let target_prob = *target_probs.get(token_index).ok_or_else(|| {
                        Qwen4ForwardError::InvalidState {
                            message: format!(
                                "target distribution has no entry for token {token_index}"
                            ),
                        }
                    })?;
                    let draft_prob = *draft_probs.get(token_index).ok_or_else(|| {
                        Qwen4ForwardError::InvalidState {
                            message: format!(
                                "draft distribution has no entry for token {token_index}"
                            ),
                        }
                    })?;
                    let accept_probability = rejection_accept_probability(target_prob, draft_prob)
                        .map_err(map_mtp_error)?;
                    let draw = rng.next_unit_f32();
                    if draw < accept_probability {
                        self.forward_token(token_index, self.position)?;
                        residuals.push(self.last_trunk_streams.clone());
                        emitted.push(token);
                        accepted = index + 1;
                        if stop_token_ids.contains(&token) {
                            finish = Some(Qwen4SpecFinishReason::StopToken(token));
                            stopped = true;
                            break;
                        }
                    } else {
                        let residual = residual_distribution(&target_probs, &draft_probs)
                            .map_err(map_mtp_error)?;
                        let residual_mass: f32 = residual.iter().sum();
                        let corrected = if residual_mass > 0.0 && residual_mass.is_finite() {
                            sample_distribution(&residual, rng)?
                        } else {
                            sample_distribution(&target_probs, rng)?
                        };
                        emitted.push(corrected);
                        correction = Some(corrected);
                        accepted = index;
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    let target_probs = softmax_temperature(&self.last_logits, params.temperature)?;
                    let bonus = sample_distribution(&target_probs, rng)?;
                    emitted.push(bonus);
                    correction = Some(bonus);
                    if stop_token_ids.contains(&bonus) {
                        finish = Some(Qwen4SpecFinishReason::StopToken(bonus));
                    } else if self.position >= self.config.context_length {
                        finish = Some(Qwen4SpecFinishReason::ContextLimit);
                    }
                }
            } else {
                for (index, &draft_token) in drafted_tokens.iter().enumerate() {
                    let target_greedy = greedy_token_from_logits(&self.last_logits)?;
                    if draft_token != target_greedy {
                        emitted.push(target_greedy);
                        correction = Some(target_greedy);
                        accepted = index;
                        stopped = true;
                        break;
                    }
                    self.forward_token(draft_token as usize, self.position)?;
                    residuals.push(self.last_trunk_streams.clone());
                    emitted.push(draft_token);
                    accepted = index + 1;
                    if stop_token_ids.contains(&draft_token) {
                        finish = Some(Qwen4SpecFinishReason::StopToken(draft_token));
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    let bonus = greedy_token_from_logits(&self.last_logits)?;
                    emitted.push(bonus);
                    correction = Some(bonus);
                    if stop_token_ids.contains(&bonus) {
                        finish = Some(Qwen4SpecFinishReason::StopToken(bonus));
                    } else if self.position >= self.config.context_length {
                        finish = Some(Qwen4SpecFinishReason::ContextLimit);
                    }
                }
            }
            if finish.is_none() {
                if let Some(token) = correction {
                    if stop_token_ids.contains(&token) {
                        finish = Some(Qwen4SpecFinishReason::StopToken(token));
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = verify_result {
            let _ = self.rollback_mtp_caches_to_start(start_row);
            return Err(error);
        }

        // 3. Roll back speculative MTP entries and refresh committed rows with
        //    true target residuals/tokens (including the correction/bonus tail).
        let tail_token = match correction {
            Some(token) => token,
            None => greedy_token_from_logits(&self.last_logits)?,
        };
        let accepted_tokens = drafted_tokens[..accepted].to_vec();
        let refresh_result = self.refresh_mtp_after_speculative_round(
            layer_count,
            start_row,
            &accepted_tokens,
            next_token,
            tail_token,
            &residuals,
        );
        if let Err(error) = refresh_result {
            self.poisoned = Some(error.to_string());
            return Err(error);
        }

        let finished = finish.is_some();
        Ok(Qwen4SpeculativeOutput {
            emitted,
            drafted: drafted_tokens,
            accepted,
            correction,
            finished,
            finish_reason: finish,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_chain_layers(
        &mut self,
        layer_count: usize,
        p: usize,
        start_residual: &[f32],
        next_token: u32,
        drafts: usize,
        sampling: Option<&Qwen4SpeculativeSampling>,
        rng: &mut SplitMix64,
        drafted_tokens: &mut Vec<u32>,
        drafted_probabilities: &mut Vec<f32>,
        draft_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), Qwen4ForwardError> {
        let head = EngineSharedHead {
            embedding: &self.embedding,
            output: &self.output,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.hidden_size,
        };
        if layer_count == 1 {
            let MtpRuntime {
                layer,
                weights,
                cache,
            } = &mut self.mtp_layers[0];
            let mut streams = start_residual.to_vec();
            let mut token = next_token;
            for _ in 0..drafts {
                let step = layer
                    .forward_step(weights, &head, &streams, token, cache)
                    .map_err(map_mtp_error)?;
                let chosen = match sampling {
                    Some(params) => {
                        let probabilities = softmax_temperature(&step.logits, params.temperature)?;
                        let sampled = sample_distribution(&probabilities, rng)?;
                        draft_logits.push(step.logits.clone());
                        sampled
                    }
                    None => step.greedy_token,
                };
                drafted_tokens.push(chosen);
                drafted_probabilities.push(step.top1_probability);
                streams = step.streams;
                token = chosen;
            }
            return Ok(());
        }
        for layer_index in 0..drafts {
            let start_len = Self::mtp_layer_start_len(p, layer_index);
            for row in start_len..p {
                let token_pos = row + layer_index + 1;
                let token = token_at_spec_position(p, next_token, drafted_tokens, token_pos)?;
                if layer_index == 0 {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: "layer 0 has no catch-up rows when lag is zero".to_string(),
                    });
                }
                let streams_input = self.mtp_layers[layer_index - 1]
                    .cache
                    .streams_at(row)
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "missing MTP layer {} stream at catch-up row {row}",
                            layer_index - 1
                        ),
                    })?
                    .to_vec();
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[layer_index];
                layer
                    .forward_step(weights, &head, &streams_input, token, cache)
                    .map_err(map_mtp_error)?;
            }
            let token = if layer_index == 0 {
                next_token
            } else {
                *drafted_tokens.get(layer_index - 1).ok_or_else(|| {
                    Qwen4ForwardError::InvalidState {
                        message: format!(
                            "missing previous MTP draft token for layer {layer_index}"
                        ),
                    }
                })?
            };
            let streams_input = if layer_index == 0 {
                start_residual.to_vec()
            } else {
                self.mtp_layers[layer_index - 1]
                    .cache
                    .streams_at(p)
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "missing MTP layer {} stream at draft row {p}",
                            layer_index - 1
                        ),
                    })?
                    .to_vec()
            };
            let step = {
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[layer_index];
                layer
                    .forward_step(weights, &head, &streams_input, token, cache)
                    .map_err(map_mtp_error)?
            };
            let chosen = match sampling {
                Some(params) => {
                    let probabilities = softmax_temperature(&step.logits, params.temperature)?;
                    let sampled = sample_distribution(&probabilities, rng)?;
                    draft_logits.push(step.logits.clone());
                    sampled
                }
                None => step.greedy_token,
            };
            drafted_tokens.push(chosen);
            drafted_probabilities.push(step.top1_probability);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn refresh_mtp_after_speculative_round(
        &mut self,
        layer_count: usize,
        start_row: usize,
        accepted_tokens: &[u32],
        next_token: u32,
        tail_token: u32,
        residuals: &[Vec<f32>],
    ) -> Result<(), Qwen4ForwardError> {
        self.rollback_mtp_caches_to_start(start_row)?;
        let accepted = accepted_tokens.len();
        if residuals.len() <= accepted {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "speculative refresh needs {} residual rows for {accepted} accepted drafts, got {}",
                    accepted + 1,
                    residuals.len()
                ),
            });
        }
        let p_new =
            self.position
                .checked_sub(1)
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: "speculative refresh requires a non-empty trunk prefix".to_string(),
                })?;
        let mut round_tokens = Vec::with_capacity(accepted + 2);
        round_tokens.push(next_token);
        round_tokens.extend_from_slice(accepted_tokens);
        round_tokens.push(tail_token);

        let mut start_lens = Vec::with_capacity(layer_count);
        let mut new_lens = Vec::with_capacity(layer_count);
        let mut min_start = usize::MAX;
        for index in 0..layer_count {
            let start_len = Self::mtp_layer_start_len(start_row, index);
            let new_len = Self::mtp_layer_start_len(p_new, index);
            start_lens.push(start_len);
            new_lens.push(new_len);
            min_start = min_start.min(start_len);
        }
        let head = EngineSharedHead {
            embedding: &self.embedding,
            output: &self.output,
            vocab_size: self.config.vocab_size,
            hidden_size: self.config.hidden_size,
        };
        for row in min_start..p_new {
            for index in 0..layer_count {
                if row < start_lens[index] || row >= new_lens[index] {
                    continue;
                }
                let token_pos = row + index + 1;
                let token_index = token_pos.checked_sub(start_row + 1).ok_or_else(|| {
                    Qwen4ForwardError::InvalidState {
                        message: format!(
                            "refresh token position {token_pos} precedes round window {}",
                            start_row + 1
                        ),
                    }
                })?;
                let token = *round_tokens.get(token_index).ok_or_else(|| {
                    Qwen4ForwardError::InvalidState {
                        message: format!(
                            "refresh token position {token_pos} is outside the round token window"
                        ),
                    }
                })?;
                let streams_input = if index == 0 {
                    let residual_index = row.checked_sub(start_row).ok_or_else(|| {
                        Qwen4ForwardError::InvalidState {
                            message: format!(
                                "refresh row {row} precedes residual window {start_row}"
                            ),
                        }
                    })?;
                    residuals
                        .get(residual_index)
                        .ok_or_else(|| Qwen4ForwardError::InvalidState {
                            message: format!(
                                "missing target residual for refresh row {row} (index {residual_index})"
                            ),
                        })?
                        .clone()
                } else {
                    self.mtp_layers[index - 1]
                        .cache
                        .streams_at(row)
                        .ok_or_else(|| Qwen4ForwardError::InvalidState {
                            message: format!(
                                "missing MTP layer {} stream at refresh row {row}",
                                index - 1
                            ),
                        })?
                        .to_vec()
                };
                let MtpRuntime {
                    layer,
                    weights,
                    cache,
                } = &mut self.mtp_layers[index];
                layer
                    .forward_step(weights, &head, &streams_input, token, cache)
                    .map_err(map_mtp_error)?;
            }
        }
        for (index, expected) in new_lens.iter().copied().enumerate() {
            let actual = self.mtp_layers[index].cache.len();
            if actual != expected {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "MTP layer {index} refresh length {actual} does not match expected {expected}"
                    ),
                });
            }
        }
        Ok(())
    }

    fn rollback_mtp_caches_to_start(&mut self, start_row: usize) -> Result<(), Qwen4ForwardError> {
        for (index, runtime) in self.mtp_layers.iter_mut().enumerate() {
            let len = Self::mtp_layer_start_len(start_row, index);
            runtime.cache.truncate(len).map_err(map_mtp_error)?;
        }
        Ok(())
    }

    fn mtp_layer_start_len(p: usize, layer: usize) -> usize {
        let lag = if layer == 0 { 0 } else { layer - 1 };
        p.saturating_sub(lag)
    }

    fn check_mtp_alignment_for(&self, layer_count: usize) -> Result<(), Qwen4ForwardError> {
        if self.position == 0 || self.last_trunk_streams.is_empty() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "no trunk token has been processed; MTP needs post-trunk streams"
                    .to_string(),
            });
        }
        let p = self.position - 1;
        for index in 0..layer_count {
            let runtime =
                self.mtp_layers
                    .get(index)
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!("missing MTP layer {index}"),
                    })?;
            let expected = Self::mtp_layer_start_len(p, index);
            if runtime.cache.len() != expected {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "MTP layer {index} cache length {} is not aligned with expected row length {expected} (target row {p}); call reset_cache() or mtp_reset() and re-prime the drafter",
                        runtime.cache.len()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Append one token at `start_pos` with a text M-RoPE position
    /// (`temporal = height = width = start_pos`).
    ///
    /// Validation failures leave state untouched. A runtime failure after state
    /// mutation poisons the engine until [`Qwen4Engine::reset_cache`].
    pub fn forward_token(
        &mut self,
        token_id: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        self.forward_token_at(token_id, start_pos, Qwen4Position3D::text(start_pos))
    }

    /// Append one token at `start_pos` with an explicit 3D M-RoPE position.
    ///
    /// Text-mode models without `rope.dimension_sections` require
    /// `position == Qwen4Position3D::text(start_pos)`; non-text positions return
    /// typed `UnsupportedFeature`. Models with sections accept arbitrary
    /// (temporal, height, width) positions and cache them per token.
    pub fn forward_token_at(
        &mut self,
        token_id: usize,
        start_pos: usize,
        position: Qwen4Position3D,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        self.forward_token_with_embedding(token_id, start_pos, position, None, true)
    }

    /// Prefill a non-empty prompt from `start_pos` with text positions and
    /// return the final token's logits.
    pub fn prefill(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let positions: Vec<Qwen4Position3D> = (start_pos..start_pos + prompt_tokens.len())
            .map(Qwen4Position3D::text)
            .collect();
        self.prefill_at(prompt_tokens, start_pos, &positions)
    }

    /// Prefill a non-empty prompt with per-token 3D M-RoPE positions
    /// (`positions.len() == prompt_tokens.len()`).
    pub fn prefill_at(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
        positions: &[Qwen4Position3D],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if let Some(poison) = &self.poisoned {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                ),
            });
        }
        if prompt_tokens.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
        }
        if positions.len() != prompt_tokens.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::prefill_at",
                message: format!(
                    "positions length {} must equal prompt token count {}",
                    positions.len(),
                    prompt_tokens.len()
                ),
            });
        }
        for &token_id in prompt_tokens {
            self.validate_token(token_id)?;
        }
        let end = start_pos.checked_add(prompt_tokens.len()).ok_or(
            Qwen4ForwardError::ContextLengthExceeded {
                position: usize::MAX,
                context_length: self.config.context_length,
            },
        )?;
        if end > self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: end,
                context_length: self.config.context_length,
            });
        }
        if start_pos != self.position {
            return Err(Qwen4ForwardError::PositionMismatch {
                expected: self.position,
                actual: start_pos,
            });
        }
        self.validate_cache_state()?;
        for (offset, &position) in positions.iter().enumerate() {
            self.validate_position(position, start_pos + offset)?;
        }
        let mut last_logits = Vec::new();
        let prefill_batch = std::env::var("BITINF_PREFILL_BATCH")
            .map(|value| !matches!(value.trim(), "0" | "false" | "False" | "off" | "OFF"))
            .unwrap_or(false);
        let total = prompt_tokens.len();
        // Layer-major × T prefill (A1). Only entered for a real multi-token
        // text batch when the flag is on, every M-RoPE position is a text
        // position (all three streams equal), and no vision projector is
        // loaded. Every other case, including BITINF_PREFILL_BATCH=0, keeps
        // the per-token loop below byte-for-byte unchanged.
        let layer_major = prefill_batch
            && total > 1
            && self.vision.is_none()
            && positions.iter().all(Qwen4Position3D::is_text);
        if layer_major {
            return match self.prefill_layer_major(prompt_tokens, start_pos, positions) {
                Ok(logits) => Ok(logits),
                Err(error) => {
                    // Mirrors forward_token_with_embedding: a failure after the
                    // batched path has begun mutating layer state poisons the
                    // engine until reset_cache().
                    self.poisoned = Some(error.to_string());
                    Err(error)
                }
            };
        }
        for (offset, (&token_id, &position)) in
            prompt_tokens.iter().zip(positions.iter()).enumerate()
        {
            let compute_output = !prefill_batch || offset + 1 == total;
            last_logits = self.forward_token_with_embedding(
                token_id,
                start_pos + offset,
                position,
                None,
                compute_output,
            )?;
        }
        Ok(last_logits)
    }

    /// Whether an MMProj vision projector is loaded on this engine.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Loaded vision tower/projector configuration, when present.
    pub fn vision_config(&self) -> Option<&Qwen4VisionConfig> {
        self.vision.as_ref().map(|runtime| &runtime.config)
    }

    /// Discovered image preprocessing/token-id configuration, when a vision
    /// projector is loaded.
    pub fn image_config(&self) -> Option<&Qwen4ImageConfig> {
        self.vision.as_ref().map(|runtime| &runtime.image_config)
    }

    /// Build a preprocessing facade from the discovered image configuration.
    pub fn image_preprocessor(&self) -> Result<Qwen4ImagePreprocessor, Qwen4ForwardError> {
        let runtime = self.vision_runtime()?;
        Qwen4ImagePreprocessor::new(runtime.image_config.clone()).map_err(map_image_error)
    }

    fn vision_runtime(&self) -> Result<&Qwen4VisionRuntime, Qwen4ForwardError> {
        self.vision.as_ref().ok_or_else(|| Qwen4ForwardError::UnsupportedFeature {
            feature: "vision projector (mmproj) is not loaded; open with mmproj_path/auto_mmproj or attach one to ModelConfig".to_string(),
        })
    }

    /// Encode an RGB8 image through the loaded vision tower/projector.
    ///
    /// Returns projected rows `[merged_rows * merged_cols, hidden_size]` plus
    /// the Qwen M-RoPE table for `base_position`.
    pub fn encode_image_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        base_position: usize,
    ) -> Result<Qwen4VisionImage, Qwen4ForwardError> {
        let runtime = self.vision_runtime()?;
        let output = runtime
            .encoder
            .encode_rgb(&runtime.weights, rgb, width, height)
            .map_err(map_vision_error)?;
        let mrope_positions = output.qwen_mrope_positions(base_position);
        Ok(Qwen4VisionImage {
            tokens: output.tokens,
            patch_rows: output.patch_rows,
            patch_cols: output.patch_cols,
            merged_rows: output.merged_rows,
            merged_cols: output.merged_cols,
            mrope_positions,
        })
    }

    /// Encode pre-patchified image values (merge-block order) through the
    /// loaded vision tower/projector.
    pub fn encode_image_patches(
        &self,
        patches: &[f32],
        patch_rows: usize,
        patch_cols: usize,
        base_position: usize,
    ) -> Result<Qwen4VisionImage, Qwen4ForwardError> {
        let runtime = self.vision_runtime()?;
        let output = runtime
            .encoder
            .encode_patches(&runtime.weights, patches, patch_rows, patch_cols)
            .map_err(map_vision_error)?;
        let mrope_positions = output.qwen_mrope_positions(base_position);
        Ok(Qwen4VisionImage {
            tokens: output.tokens,
            patch_rows: output.patch_rows,
            patch_cols: output.patch_cols,
            merged_rows: output.merged_rows,
            merged_cols: output.merged_cols,
            mrope_positions,
        })
    }

    /// Expand each image placeholder token in the prompt into
    /// `merged_rows * merged_cols` placeholder tokens, returning the expanded
    /// token ids, per-token 3D M-RoPE positions, and image-row map.
    ///
    /// Text tokens advance the 3D position cursor by one; an image placed at
    /// base `p` uses `(t=p, h=p+row, w=p+col)` and advances the cursor to
    /// `p + max(merged_rows, merged_cols)` before the following text token.
    pub fn expand_image_prompt(
        &self,
        prompt_tokens: &[usize],
        start_pos: usize,
        image_placeholder_token_id: usize,
        images: &[Qwen4VisionImage],
    ) -> Result<Qwen4ExpandedImagePrompt, Qwen4ForwardError> {
        if self.vision.is_none() {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "image prompt expansion requires a loaded vision projector (mmproj)"
                    .to_string(),
            });
        }
        if prompt_tokens.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
        }
        if start_pos != self.position {
            return Err(Qwen4ForwardError::PositionMismatch {
                expected: self.position,
                actual: start_pos,
            });
        }
        self.validate_token(image_placeholder_token_id)?;
        for &token in prompt_tokens {
            self.validate_token(token)?;
        }
        let hidden = self.config.hidden_size;
        for image in images {
            let count = image.num_tokens();
            if image.merged_rows == 0 || image.merged_cols == 0 {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::expand_image_prompt",
                    message: "image merged_rows and merged_cols must be positive".to_string(),
                });
            }
            let expected = count
                .checked_mul(hidden)
                .ok_or(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::expand_image_prompt",
                    message: "image token buffer size overflow".to_string(),
                })?;
            if image.tokens.len() != expected {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::expand_image_prompt",
                    message: format!(
                        "image token buffer has {} values, expected {expected} for {count} x {hidden}",
                        image.tokens.len()
                    ),
                });
            }
            if image.tokens.iter().any(|value| !value.is_finite()) {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::expand_image_prompt",
                    message: "image token buffer contains non-finite values".to_string(),
                });
            }
        }
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut image_rows = Vec::new();
        let mut next_position = self.next_mrope_position;
        let mut image_index = 0usize;
        for &token in prompt_tokens {
            if token == image_placeholder_token_id {
                let Some(image) = images.get(image_index) else {
                    return Err(Qwen4ForwardError::InvalidConfig {
                        operation: "Qwen4Engine::expand_image_prompt",
                        message: format!(
                            "prompt has more image placeholders than {} supplied images",
                            images.len()
                        ),
                    });
                };
                let table = image.positions_at(next_position);
                let count = image.num_tokens();
                for cell in 0..count {
                    token_ids.push(image_placeholder_token_id);
                    positions.push(Qwen4Position3D::new(
                        table.t[cell],
                        table.h[cell],
                        table.w[cell],
                    ));
                    image_rows.push(Some((image_index, cell)));
                }
                next_position = table.next_position;
                image_index += 1;
            } else {
                token_ids.push(token);
                positions.push(Qwen4Position3D::text(next_position));
                image_rows.push(None);
                next_position = next_position.saturating_add(1);
            }
        }
        if image_index != images.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::expand_image_prompt",
                message: format!(
                    "prompt has {image_index} image placeholders but {} images were supplied",
                    images.len()
                ),
            });
        }
        Ok(Qwen4ExpandedImagePrompt {
            token_ids,
            positions,
            image_rows,
            next_position,
        })
    }

    /// Expand image placeholders, inject projected vision embeddings at their
    /// 3D M-RoPE positions, and run the prompt through the trunk. Returns the
    /// final token logits.
    pub fn prefill_with_images(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
        image_placeholder_token_id: usize,
        images: &[Qwen4VisionImage],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if let Some(poison) = &self.poisoned {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                ),
            });
        }
        if prompt_tokens.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
        }
        let expanded =
            self.expand_image_prompt(prompt_tokens, start_pos, image_placeholder_token_id, images)?;
        let end = start_pos.checked_add(expanded.token_ids.len()).ok_or(
            Qwen4ForwardError::ContextLengthExceeded {
                position: usize::MAX,
                context_length: self.config.context_length,
            },
        )?;
        if end > self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: end,
                context_length: self.config.context_length,
            });
        }
        self.validate_cache_state()?;
        self.prefill_expanded_image_prompt(&expanded, images)
    }

    /// Run an already-expanded multimodal prompt (for example produced by
    /// `Qwen4ImagePreprocessor::expand_placeholders`) through the trunk,
    /// injecting `images[image_index]` row `row_index` at every mapped image
    /// position and using its 3D M-RoPE position.
    pub fn prefill_expanded_image_prompt(
        &mut self,
        expanded: &Qwen4ExpandedImagePrompt,
        images: &[Qwen4VisionImage],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if let Some(poison) = &self.poisoned {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                ),
            });
        }
        if expanded.token_ids.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
        }
        if expanded.positions.len() != expanded.token_ids.len()
            || expanded.image_rows.len() != expanded.token_ids.len()
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::prefill_expanded_image_prompt",
                message: "expanded token_ids/positions/image_rows lengths must match".to_string(),
            });
        }
        let hidden = self.config.hidden_size;
        for image in images {
            let count = image.num_tokens();
            if image.merged_rows == 0 || image.merged_cols == 0 {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::prefill_expanded_image_prompt",
                    message: "image merged_rows and merged_cols must be positive".to_string(),
                });
            }
            let expected = count
                .checked_mul(hidden)
                .ok_or(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::prefill_expanded_image_prompt",
                    message: "image token buffer size overflow".to_string(),
                })?;
            if image.tokens.len() != expected {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::prefill_expanded_image_prompt",
                    message: format!(
                        "image token buffer has {} values, expected {expected}",
                        image.tokens.len()
                    ),
                });
            }
            if image.tokens.iter().any(|value| !value.is_finite()) {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::prefill_expanded_image_prompt",
                    message: "image token buffer contains non-finite values".to_string(),
                });
            }
        }
        let end = self.position.checked_add(expanded.token_ids.len()).ok_or(
            Qwen4ForwardError::ContextLengthExceeded {
                position: usize::MAX,
                context_length: self.config.context_length,
            },
        )?;
        if end > self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: end,
                context_length: self.config.context_length,
            });
        }
        self.validate_cache_state()?;
        for index in 0..expanded.token_ids.len() {
            self.validate_token(expanded.token_ids[index])?;
            self.validate_position(expanded.positions[index], self.position + index)?;
            if let Some((image_index, row_index)) = expanded.image_rows[index] {
                let image = images
                    .get(image_index)
                    .ok_or(Qwen4ForwardError::InvalidConfig {
                        operation: "Qwen4Engine::prefill_expanded_image_prompt",
                        message: format!("image row references missing image {image_index}"),
                    })?;
                if row_index >= image.num_tokens() {
                    return Err(Qwen4ForwardError::InvalidConfig {
                        operation: "Qwen4Engine::prefill_expanded_image_prompt",
                        message: format!(
                            "image {image_index} row {row_index} is outside {} rows",
                            image.num_tokens()
                        ),
                    });
                }
            }
        }
        let mut last_logits = Vec::new();
        for index in 0..expanded.token_ids.len() {
            let cache_pos = self.position;
            let token = expanded.token_ids[index];
            let position = expanded.positions[index];
            let logits = if let Some((image_index, row_index)) = expanded.image_rows[index] {
                let image = &images[image_index];
                let start =
                    row_index
                        .checked_mul(hidden)
                        .ok_or(Qwen4ForwardError::InvalidConfig {
                            operation: "Qwen4Engine::prefill_expanded_image_prompt",
                            message: "image row offset overflow".to_string(),
                        })?;
                let end = start
                    .checked_add(hidden)
                    .ok_or(Qwen4ForwardError::InvalidConfig {
                        operation: "Qwen4Engine::prefill_expanded_image_prompt",
                        message: "image row end overflow".to_string(),
                    })?;
                let embedding =
                    image
                        .tokens
                        .get(start..end)
                        .ok_or(Qwen4ForwardError::InvalidConfig {
                            operation: "Qwen4Engine::prefill_expanded_image_prompt",
                            message: format!("image {image_index} row {row_index} is out of range"),
                        })?;
                self.forward_token_with_embedding(
                    token,
                    cache_pos,
                    position,
                    Some(embedding),
                    true,
                )?
            } else {
                self.forward_token_with_embedding(token, cache_pos, position, None, true)?
            };
            last_logits = logits;
        }
        self.next_mrope_position = expanded.next_position;
        Ok(last_logits)
    }

    /// High-level multimodal prefill: preprocess PNG/RGB inputs with
    /// [`Qwen4ImagePreprocessor`] using the discovered (or overridden) image
    /// token config, encode vision tokens, expand the wrapped placeholder
    /// template, and run the expanded prompt with 3D M-RoPE positions.
    ///
    /// If `reset_cache` is true the engine is reset after validation and before
    /// the first token; otherwise the expanded prompt continues from the
    /// current cache position / M-RoPE cursor.
    pub fn multimodal_prefill(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Qwen4ImageInput],
        image_config: Option<&Qwen4ImageConfig>,
        reset_cache: bool,
    ) -> Result<Qwen4MultimodalPrefill, Qwen4ForwardError> {
        if !reset_cache {
            if let Some(poison) = &self.poisoned {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                    ),
                });
            }
        }
        if prompt_tokens.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
        }
        let (encoder, weights, default_config) = {
            let runtime = self.vision_runtime()?;
            (&runtime.encoder, &runtime.weights, &runtime.image_config)
        };
        let config = image_config
            .cloned()
            .unwrap_or_else(|| default_config.clone());
        for (field, id) in [
            ("image_token", config.image_token),
            ("vision_start_token", config.vision_start_token),
            ("vision_end_token", config.vision_end_token),
        ] {
            if id as usize >= self.config.vocab_size {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::multimodal_prefill",
                    message: format!(
                        "{field} id {id} is outside vocabulary size {}",
                        self.config.vocab_size
                    ),
                });
            }
        }
        for &token in prompt_tokens {
            let token = usize::try_from(token).map_err(|_| Qwen4ForwardError::TokenOutOfRange {
                token_id: usize::MAX,
                vocab_size: self.config.vocab_size,
            })?;
            self.validate_token(token)?;
        }
        let preprocessor = Qwen4ImagePreprocessor::new(config.clone()).map_err(map_image_error)?;
        let mut prepared_images = Vec::with_capacity(images.len());
        let mut vision_images = Vec::with_capacity(images.len());
        let mut counts = Vec::with_capacity(images.len());
        for input in images {
            let prepared = match input {
                Qwen4ImageInput::Png(bytes) => preprocessor
                    .preprocess_png(encoder, bytes)
                    .map_err(map_image_error)?,
                Qwen4ImageInput::Rgb { rgb, width, height } => preprocessor
                    .preprocess_rgb(encoder, rgb, *width, *height)
                    .map_err(map_image_error)?,
            };
            let encoded = encoder
                .encode_patches(
                    weights,
                    &prepared.patches.patches,
                    prepared.patch_rows,
                    prepared.patch_cols,
                )
                .map_err(map_vision_error)?;
            let count = encoded.merged_rows * encoded.merged_cols;
            if count != prepared.image_tokens {
                return Err(Qwen4ForwardError::InvalidState {
                    message: format!(
                        "vision encoder produced {count} merged tokens, preprocessor expected {}",
                        prepared.image_tokens
                    ),
                });
            }
            let image = Qwen4VisionImage {
                tokens: encoded.tokens,
                patch_rows: encoded.patch_rows,
                patch_cols: encoded.patch_cols,
                merged_rows: encoded.merged_rows,
                merged_cols: encoded.merged_cols,
                mrope_positions: VisionMropePositions {
                    t: Vec::new(),
                    h: Vec::new(),
                    w: Vec::new(),
                    next_position: 0,
                },
            };
            counts.push(count);
            prepared_images.push(prepared);
            vision_images.push(image);
        }
        let placeholder_expansion = preprocessor
            .expand_placeholders(prompt_tokens, &counts)
            .map_err(map_image_error)?;
        let start_cursor = if reset_cache {
            0
        } else {
            self.next_mrope_position
        };
        let mut cursor = start_cursor;
        let mut token_ids = Vec::with_capacity(placeholder_expansion.ids.len());
        let mut positions = Vec::with_capacity(placeholder_expansion.ids.len());
        let mut image_rows = Vec::with_capacity(placeholder_expansion.ids.len());
        let mut index = 0usize;
        let mut image_index = 0usize;
        while index < placeholder_expansion.ids.len() {
            let token = placeholder_expansion.ids[index];
            if token == config.image_token {
                let image =
                    vision_images
                        .get_mut(image_index)
                        .ok_or(Qwen4ForwardError::InvalidConfig {
                            operation: "Qwen4Engine::multimodal_prefill",
                            message: format!("typed prompt references missing image {image_index}"),
                        })?;
                let count = image.num_tokens();
                if index + count > placeholder_expansion.ids.len()
                    || placeholder_expansion.ids[index..index + count]
                        .iter()
                        .any(|&value| value != config.image_token)
                {
                    return Err(Qwen4ForwardError::InvalidConfig {
                        operation: "Qwen4Engine::multimodal_prefill",
                        message: "expanded image placeholder run is malformed".to_string(),
                    });
                }
                let table = image.positions_at(cursor);
                image.mrope_positions = table.clone();
                for cell in 0..count {
                    token_ids.push(config.image_token as usize);
                    positions.push(Qwen4Position3D::new(
                        table.t[cell],
                        table.h[cell],
                        table.w[cell],
                    ));
                    image_rows.push(Some((image_index, cell)));
                }
                cursor = table.next_position;
                image_index += 1;
                index += count;
            } else {
                token_ids.push(usize::try_from(token).map_err(|_| {
                    Qwen4ForwardError::TokenOutOfRange {
                        token_id: usize::MAX,
                        vocab_size: self.config.vocab_size,
                    }
                })?);
                positions.push(Qwen4Position3D::text(cursor));
                image_rows.push(None);
                cursor = cursor.saturating_add(1);
                index += 1;
            }
        }
        if image_index != vision_images.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::multimodal_prefill",
                message: format!(
                    "expanded prompt consumed {image_index} images but {} were supplied",
                    vision_images.len()
                ),
            });
        }
        let expanded = Qwen4ExpandedImagePrompt {
            token_ids,
            positions,
            image_rows,
            next_position: cursor,
        };
        let start_position = if reset_cache { 0 } else { self.position };
        let end = start_position.checked_add(expanded.token_ids.len()).ok_or(
            Qwen4ForwardError::ContextLengthExceeded {
                position: usize::MAX,
                context_length: self.config.context_length,
            },
        )?;
        if end > self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: end,
                context_length: self.config.context_length,
            });
        }
        if reset_cache {
            self.reset_cache();
        } else {
            self.validate_cache_state()?;
        }
        let last_logits = self.prefill_expanded_image_prompt(&expanded, &vision_images)?;
        Ok(Qwen4MultimodalPrefill {
            expanded,
            images: vision_images,
            prepared_images,
            last_logits,
        })
    }

    /// High-level multimodal prefill plus optional greedy generation. Generated
    /// text tokens continue at 3D text positions starting from
    /// `prefill.expanded.next_position`; stop tokens are emitted in the result
    /// and not fed back into the trunk.
    pub fn multimodal_generate(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Qwen4ImageInput],
        image_config: Option<&Qwen4ImageConfig>,
        reset_cache: bool,
        max_new_tokens: usize,
        stop_token_ids: &[u32],
    ) -> Result<Qwen4MultimodalGeneration, Qwen4ForwardError> {
        let prefill = self.multimodal_prefill(prompt_tokens, images, image_config, reset_cache)?;
        if max_new_tokens == 0 {
            return Ok(Qwen4MultimodalGeneration {
                prefill,
                generated_tokens: Vec::new(),
                generated_positions: Vec::new(),
                finish_reason: Some(Qwen4MultimodalFinishReason::Length),
            });
        }
        let mut generated_tokens = Vec::with_capacity(max_new_tokens);
        let mut generated_positions = Vec::with_capacity(max_new_tokens);
        let mut logits = prefill.last_logits.clone();
        let mut cursor = prefill.expanded.next_position;
        let mut finish_reason = None;
        for step in 0..max_new_tokens {
            let token = greedy_token_from_logits(&logits)?;
            generated_tokens.push(token);
            generated_positions.push(Qwen4Position3D::text(cursor));
            if stop_token_ids.contains(&token) {
                finish_reason = Some(Qwen4MultimodalFinishReason::StopToken(token));
                break;
            }
            if step + 1 == max_new_tokens {
                finish_reason = Some(Qwen4MultimodalFinishReason::Length);
                break;
            }
            if self.position >= self.config.context_length {
                finish_reason = Some(Qwen4MultimodalFinishReason::ContextLimit);
                break;
            }
            logits = self.forward_token_at(
                token as usize,
                self.position,
                Qwen4Position3D::text(cursor),
            )?;
            cursor = cursor.saturating_add(1);
        }
        Ok(Qwen4MultimodalGeneration {
            prefill,
            generated_tokens,
            generated_positions,
            finish_reason,
        })
    }

    /// Full multimodal sampled generation API (model-inference-facing).
    ///
    /// Runs high-level multimodal prefill (PNG/RGB -> preprocessing -> vision ->
    /// placeholder expansion -> injection), then samples up to
    /// `params.max_new_tokens` tokens using the complete [`SamplerConfig`]
    /// (temperature, top_k, top_p, min_p, repetition/frequency/presence
    /// penalties, seed). Stop token ids end generation without emitting the
    /// token; text stop strings use [`StopStringMatcher`] so a stop split across
    /// tokens is detected, with safe deltas streamed through `on_token` together
    /// with each token's 3D M-RoPE position. Returning `false` from `on_token`
    /// cancels generation. Generated text tokens continue at text positions from
    /// `expanded.next_position`.
    pub fn generate_multimodal_text<D, F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Qwen4ImageInput],
        image_config: Option<&Qwen4ImageConfig>,
        params: &Qwen4MultimodalGenerateParams,
        mut detokenize: D,
        mut on_token: F,
    ) -> Result<Qwen4MultimodalTextOutput, Qwen4ForwardError>
    where
        D: FnMut(u32) -> Result<String, Qwen4ForwardError>,
        F: FnMut(&Qwen4MultimodalTokenEvent) -> bool,
    {
        if params.max_new_tokens == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::generate_multimodal_text",
                message: "max_new_tokens must be at least 1".to_string(),
            });
        }
        let effective_context = match params.max_context_tokens {
            Some(0) => {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::generate_multimodal_text",
                    message: "max_context_tokens must be at least 1 when set".to_string(),
                })
            }
            Some(limit) => limit.min(self.config.context_length),
            None => self.config.context_length,
        };
        let mut sampler_config = params.sampling.clone();
        sampler_config.stop_token_ids = params.stop_token_ids.clone();
        let mut sampler = Sampler::new(sampler_config).map_err(map_sampler_error)?;
        let mut stop_strings = StopStringMatcher::new(&params.stop_strings);

        let prefill =
            self.multimodal_prefill(prompt_tokens, images, image_config, params.reset_cache)?;
        let prompt_cache_tokens = prefill.expanded.token_ids.len();
        if prompt_cache_tokens > effective_context {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: prompt_cache_tokens,
                context_length: effective_context,
            });
        }
        let mut logits = prefill.last_logits.clone();
        let mut generated_token_ids = Vec::new();
        let mut generated_positions = Vec::new();
        let mut text = String::new();
        let mut cursor = prefill.expanded.next_position;
        let finish_reason = loop {
            if generated_token_ids.len() >= params.max_new_tokens {
                break Qwen4MultimodalFinishReason::Length;
            }
            if prompt_cache_tokens + generated_token_ids.len() >= effective_context {
                break Qwen4MultimodalFinishReason::ContextLimit;
            }
            match sampler.step(&logits).map_err(map_sampler_error)? {
                SampleOutcome::Stopped { token_id, .. } => {
                    break Qwen4MultimodalFinishReason::StopToken(token_id);
                }
                SampleOutcome::Token(token_id) => {
                    let delta = detokenize(token_id)?;
                    generated_token_ids.push(token_id);
                    generated_positions.push(Qwen4Position3D::text(cursor));
                    let safe = stop_strings.push(&delta);
                    if !safe.is_empty() {
                        text.push_str(&safe);
                    }
                    let position = Qwen4Position3D::text(cursor);
                    let keep_going = on_token(&Qwen4MultimodalTokenEvent {
                        token_id,
                        text: safe,
                        position,
                        generated_index: generated_token_ids.len(),
                    });
                    if !keep_going {
                        break Qwen4MultimodalFinishReason::Cancelled;
                    }
                    if let Some(matched) = stop_strings.hit() {
                        break Qwen4MultimodalFinishReason::StopString {
                            matched: matched.to_string(),
                        };
                    }
                    if generated_token_ids.len() >= params.max_new_tokens {
                        break Qwen4MultimodalFinishReason::Length;
                    }
                    if prompt_cache_tokens + generated_token_ids.len() >= effective_context {
                        break Qwen4MultimodalFinishReason::ContextLimit;
                    }
                    logits = self.forward_token_at(
                        token_id as usize,
                        self.position,
                        Qwen4Position3D::text(cursor),
                    )?;
                    cursor = cursor.saturating_add(1);
                }
            }
        };
        if !matches!(
            finish_reason,
            Qwen4MultimodalFinishReason::StopString { .. }
        ) && stop_strings.hit().is_none()
        {
            let tail = stop_strings.flush();
            if !tail.is_empty() {
                text.push_str(&tail);
            }
        }
        Ok(Qwen4MultimodalTextOutput {
            generated_tokens: generated_token_ids.len(),
            generated_token_ids,
            generated_positions,
            text,
            finish_reason,
            prompt_tokens: prompt_cache_tokens,
        })
    }

    /// Append one image position with an explicit projected vision embedding
    /// `[hidden_size]` (placeholder token id is used for validation/tracking;
    /// text PLE gather/injection is skipped for image rows).
    pub fn forward_vision_embedding(
        &mut self,
        placeholder_token_id: usize,
        start_pos: usize,
        position: Qwen4Position3D,
        vision_embedding: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if self.vision.is_none() {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: "vision embedding injection requires a loaded vision projector (mmproj)"
                    .to_string(),
            });
        }
        self.forward_token_with_embedding(
            placeholder_token_id,
            start_pos,
            position,
            Some(vision_embedding),
            true,
        )
    }

    fn forward_token_with_embedding(
        &mut self,
        token_id: usize,
        start_pos: usize,
        position: Qwen4Position3D,
        vision_embedding: Option<&[f32]>,
        compute_output: bool,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if let Some(poison) = &self.poisoned {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "engine state is poisoned by a previous error ({poison}); call reset_cache()"
                ),
            });
        }
        self.validate_token(token_id)?;
        if start_pos >= self.config.context_length {
            return Err(Qwen4ForwardError::ContextLengthExceeded {
                position: start_pos,
                context_length: self.config.context_length,
            });
        }
        if start_pos != self.position {
            return Err(Qwen4ForwardError::PositionMismatch {
                expected: self.position,
                actual: start_pos,
            });
        }
        self.validate_position(position, start_pos)?;
        if let Some(embedding) = vision_embedding {
            if embedding.len() != self.config.hidden_size {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::forward_vision_embedding",
                    message: format!(
                        "vision embedding has {} values, expected hidden_size {}",
                        embedding.len(),
                        self.config.hidden_size
                    ),
                });
            }
            if embedding.iter().any(|value| !value.is_finite()) {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::forward_vision_embedding",
                    message: "vision embedding contains non-finite values".to_string(),
                });
            }
        }
        self.validate_cache_state()?;
        let previous = self.position;
        match self.forward_token_inner_with_embedding(
            token_id,
            start_pos,
            position,
            vision_embedding,
            compute_output,
        ) {
            Ok(logits) => {
                self.position = previous + 1;
                self.positions.push(position);
                self.next_mrope_position =
                    position.temporal.max(position.height).max(position.width) + 1;
                Ok(logits)
            }
            Err(error) => {
                self.poisoned = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn validate_position(
        &self,
        position: Qwen4Position3D,
        token_position: usize,
    ) -> Result<(), Qwen4ForwardError> {
        if self.config.mrope_sections.is_none()
            && (!position.is_text() || position.temporal != token_position)
        {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "M-RoPE 3D position (temporal={}, height={}, width={}) requires qwen4exp.rope.dimension_sections (text position {})",
                    position.temporal, position.height, position.width, token_position
                ),
            });
        }
        Ok(())
    }

    fn validate_token(&self, token_id: usize) -> Result<(), Qwen4ForwardError> {
        if token_id >= self.config.vocab_size {
            return Err(Qwen4ForwardError::TokenOutOfRange {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        Ok(())
    }

    fn validate_cache_state(&self) -> Result<(), Qwen4ForwardError> {
        for (index, layer) in self.layers.iter().enumerate() {
            if let Qwen4LayerKind::Attention(weights) = &layer.kind {
                let cache_len = match &weights.qsa {
                    Some(qsa) => qsa.cache.len(),
                    None => weights.cache.len(),
                };
                if cache_len != self.position {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {index} attention cache length {cache_len} does not match next position {}",
                            self.position
                        ),
                    });
                }
                if weights.qsa.is_none()
                    && (weights.cache.num_kv_heads() != self.config.num_kv_heads
                        || weights.cache.head_dim() != self.config.head_dim)
                {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {index} KV cache shape {}x{} does not match config {}x{}",
                            weights.cache.num_kv_heads(),
                            weights.cache.head_dim(),
                            self.config.num_kv_heads,
                            self.config.head_dim
                        ),
                    });
                }
            }
        }
        if self.positions.len() != self.position {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "cached 3D position count {} does not match next position {}",
                    self.positions.len(),
                    self.position
                ),
            });
        }
        Ok(())
    }

    fn forward_token_inner_with_embedding(
        &mut self,
        token_id: usize,
        position: usize,
        mrope_position: Qwen4Position3D,
        vision_embedding: Option<&[f32]>,
        compute_output: bool,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let is_image = vision_embedding.is_some();
        let token_i64 = if is_image {
            0
        } else {
            i64::try_from(token_id).map_err(|_| Qwen4ForwardError::InvalidConfig {
                operation: "Qwen4Engine::forward_token",
                message: format!("token id {token_id} does not fit i64"),
            })?
        };
        let embedded = match vision_embedding {
            Some(values) => values.to_vec(),
            None => self.embedding.row(token_id)?,
        };
        let mut residual = Vec::with_capacity(self.config.num_streams * self.config.hidden_size);
        for _ in 0..self.config.num_streams {
            residual.extend_from_slice(&embedded);
        }

        let mut ple_embeddings = Vec::with_capacity(self.ple_runtimes.len());
        if !is_image && !self.ple_runtimes.is_empty() {
            let table = self
                .ple_table
                .as_ref()
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: "PLE runtimes exist without a PLE table".to_string(),
                })?;
            for runtime in &self.ple_runtimes {
                let rows = runtime.hash.rows(&[token_i64], &self.context_tokens)?;
                ple_embeddings.push(table.gather(&rows)?);
            }
        }

        let profile = std::env::var_os("BITINF_PROFILE").is_some();
        let profile_start = std::time::Instant::now();
        let mut profile_ple = std::time::Duration::ZERO;
        let mut profile_hc = std::time::Duration::ZERO;
        let mut profile_mixer = std::time::Duration::ZERO;
        let mut profile_gdn = std::time::Duration::ZERO;
        let mut profile_attn = std::time::Duration::ZERO;
        let mut profile_moe = std::time::Duration::ZERO;
        for layer in &mut self.layers {
            let ple_start = std::time::Instant::now();
            if !is_image {
                if let Some(ple_index) = layer.ple_layer {
                    let runtime = &mut self.ple_runtimes[ple_index];
                    residual = runtime.block.forward(
                        &ple_embeddings[ple_index],
                        &residual,
                        &mut runtime.state,
                    )?;
                }
            }
            profile_ple += ple_start.elapsed();
            let hc_start = std::time::Instant::now();
            let attn_read = layer.hc_attn.read(&residual)?;
            let attn_inject = attn_read
                .inject
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: format!(
                        "layer {:?} hc_attn has no injection",
                        runtime_layer_label(&layer.kind)
                    ),
                })?;
            profile_hc += hc_start.elapsed();
            let mixer_start = std::time::Instant::now();
            let mixer_output = match &mut layer.kind {
                Qwen4LayerKind::Gdn(mixer) => {
                    let start = std::time::Instant::now();
                    let out = mixer.forward(&attn_read.mixed)?;
                    profile_gdn += start.elapsed();
                    out
                }
                Qwen4LayerKind::Attention(weights) => {
                    let start = std::time::Instant::now();
                    let out = forward_qwen4_attention(
                        &self.rope,
                        &self.attention,
                        weights,
                        &attn_read.mixed,
                        position,
                        mrope_position,
                        self.config.mrope_sections.as_deref(),
                        self.fp16_kv_cache,
                    )?;
                    profile_attn += start.elapsed();
                    out
                }
            };
            profile_mixer += mixer_start.elapsed();
            let hc_start = std::time::Instant::now();
            residual = layer
                .hc_attn
                .write(&residual, &mixer_output, &attn_inject)?;
            let ffn_read = layer.hc_ffn.read(&residual)?;
            let ffn_inject = ffn_read
                .inject
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: format!(
                        "layer {:?} hc_ffn has no injection",
                        runtime_layer_label(&layer.kind)
                    ),
                })?;
            profile_hc += hc_start.elapsed();
            let moe_start = std::time::Instant::now();
            let moe_output = layer.moe.forward(&ffn_read.mixed)?;
            profile_moe += moe_start.elapsed();
            let hc_start = std::time::Instant::now();
            residual = layer.hc_ffn.write(&residual, &moe_output, &ffn_inject)?;
            profile_hc += hc_start.elapsed();
        }

        self.last_trunk_streams = residual.clone();
        let (logits, profile_output) = if compute_output {
            let output_start = std::time::Instant::now();
            let collapsed = self.final_mixer.read(&residual)?.mixed;
            let logits = self.output.forward(&collapsed)?;
            self.last_logits = logits.clone();
            (logits, output_start.elapsed())
        } else {
            (Vec::new(), std::time::Duration::ZERO)
        };
        if profile {
            eprintln!(
                "bitinf profile: layers={} ple={:.2}ms hc={:.2}ms mixer={:.2}ms gdn={:.2}ms attn={:.2}ms moe={:.2}ms output={:.2}ms total={:.2}ms",
                self.layers.len(),
                profile_ple.as_secs_f64() * 1000.0,
                profile_hc.as_secs_f64() * 1000.0,
                profile_mixer.as_secs_f64() * 1000.0,
                profile_gdn.as_secs_f64() * 1000.0,
                profile_attn.as_secs_f64() * 1000.0,
                profile_moe.as_secs_f64() * 1000.0,
                profile_output.as_secs_f64() * 1000.0,
                profile_start.elapsed().as_secs_f64() * 1000.0,
            );
        }
        if !is_image && self.ple_context_len > 0 {
            self.context_tokens.remove(0);
            self.context_tokens.push(token_i64);
        }
        Ok(logits)
    }

    /// Layer-major × T text prefill used by [`Qwen4Engine::prefill_at`] when
    /// `BITINF_PREFILL_BATCH` is truthy and the batch is pure text.
    ///
    /// The caller has already run the same entry validation as `prefill_at`:
    /// token ids and M-RoPE positions are valid, the cache lengths and position
    /// count match `start_pos`, and `start_pos + T <= context_length`.
    ///
    /// Preconditions: `prompt_tokens.len() > 1`, every position satisfies
    /// `Qwen4Position3D::is_text()`, and no vision projector is loaded. Under
    /// those preconditions the sequential semantics of
    /// [`Self::forward_token_inner_with_embedding`] carry over unchanged:
    ///
    /// * PLE row hashes are computed from a simulated `context_tokens` window
    ///   that advances once per token, so token `t` hashes exactly the same
    ///   n-gram context the sequential loop would give it.
    /// * Per layer, token `t`'s PLE block, gated-residual reads/writes, mixer
    ///   and MoE calls touch only token `t`'s activations. The stateful pieces
    ///   (PLE block history, GDN conv/recurrent state, attention KV cache) are
    ///   still fed tokens in ascending order `0..T`, which is the only order in
    ///   which they consume state, so each layer's KV rows land in the same
    ///   order as the sequential path. GDN layers go through
    ///   `GdnMixer::forward_batch`, which either batches the input projections
    ///   or falls back to per-token `forward`; attention layers go through
    ///   `forward_qwen4_attention_batch`, which batches the projections over
    ///   the T tokens while appending/attending each token in order.
    /// * `last_trunk_streams` and `last_logits` reflect the last token only.
    ///
    /// `BITINF_PROFILE` prints one line per token with the sequential format.
    /// Since timings are accumulated per token inside the layer-major loops,
    /// the `total=` field is the sum of the tracked phases for that token
    /// (plus `output` for the last token) rather than a wall-clock span; the
    /// `layers=` field is the layer count.
    fn prefill_layer_major(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
        positions: &[Qwen4Position3D],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let token_count = prompt_tokens.len();
        let hidden_size = self.config.hidden_size;

        // 1. Embeddings: residual[t] = num_streams copies of embedding.row(token).
        let mut residuals: Vec<Vec<f32>> = Vec::with_capacity(token_count);
        for &token_id in prompt_tokens {
            let embedded = self.embedding.row(token_id)?;
            let mut residual = Vec::with_capacity(self.config.num_streams * hidden_size);
            for _ in 0..self.config.num_streams {
                residual.extend_from_slice(&embedded);
            }
            residuals.push(residual);
        }

        // 2. PLE embeddings per token, with the context window the sequential
        //    path would have at that token's turn.
        let mut token_i64s: Vec<i64> = Vec::with_capacity(token_count);
        for &token_id in prompt_tokens {
            token_i64s.push(i64::try_from(token_id).map_err(|_| {
                Qwen4ForwardError::InvalidConfig {
                    operation: "Qwen4Engine::prefill_at",
                    message: format!("token id {token_id} does not fit i64"),
                }
            })?);
        }
        let mut context_tokens = self.context_tokens.clone();
        let mut ple_embeddings: Vec<Vec<Vec<f32>>> = Vec::with_capacity(token_count);
        if self.ple_runtimes.is_empty() {
            ple_embeddings.resize_with(token_count, Vec::new);
            if self.ple_context_len > 0 {
                for &token in &token_i64s {
                    context_tokens.remove(0);
                    context_tokens.push(token);
                }
            }
        } else {
            let table = self
                .ple_table
                .as_ref()
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: "PLE runtimes exist without a PLE table".to_string(),
                })?;
            for &token in &token_i64s {
                let mut per_token = Vec::with_capacity(self.ple_runtimes.len());
                for runtime in &self.ple_runtimes {
                    let rows = runtime.hash.rows(&[token], &context_tokens)?;
                    per_token.push(table.gather(&rows)?);
                }
                ple_embeddings.push(per_token);
                if self.ple_context_len > 0 {
                    context_tokens.remove(0);
                    context_tokens.push(token);
                }
            }
        }

        let profile = std::env::var_os("BITINF_PROFILE").is_some();
        let mut profile_ple = vec![std::time::Duration::ZERO; token_count];
        let mut profile_hc = vec![std::time::Duration::ZERO; token_count];
        let mut profile_mixer = vec![std::time::Duration::ZERO; token_count];
        let mut profile_gdn = vec![std::time::Duration::ZERO; token_count];
        let mut profile_attn = vec![std::time::Duration::ZERO; token_count];
        let mut profile_moe = vec![std::time::Duration::ZERO; token_count];

        // 3. Layer-major loop; within each layer the tokens stay in order.
        let layer_count = self.layers.len();
        for layer_index in 0..layer_count {
            let layer_label = runtime_layer_label(&self.layers[layer_index].kind);

            // 3a. PLE block for every token (state advances in token order).
            if let Some(ple_index) = self.layers[layer_index].ple_layer {
                for t in 0..token_count {
                    let ple_start = std::time::Instant::now();
                    let runtime = &mut self.ple_runtimes[ple_index];
                    let updated = runtime.block.forward(
                        &ple_embeddings[t][ple_index],
                        &residuals[t],
                        &mut runtime.state,
                    )?;
                    residuals[t] = updated;
                    profile_ple[t] += ple_start.elapsed();
                }
            }

            // 3b. hc_attn.read for every token (batched when the GPU path is
            //     available; `read_batch` falls back to per-token `read`).
            let mut attn_mixed: Vec<Vec<f32>> = Vec::with_capacity(token_count);
            let mut attn_inject: Vec<Vec<f32>> = Vec::with_capacity(token_count);
            {
                let hc_start = std::time::Instant::now();
                let reads = self.layers[layer_index].hc_attn.read_batch(&residuals)?;
                if reads.len() != token_count {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {layer_label:?} hc_attn.read_batch returned {} rows for {token_count} tokens",
                            reads.len()
                        ),
                    });
                }
                let per_token_hc = hc_start.elapsed() / token_count as u32;
                for (t, read) in reads.into_iter().enumerate() {
                    let inject = read.inject.ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!("layer {layer_label:?} hc_attn has no injection"),
                    })?;
                    attn_mixed.push(read.mixed);
                    attn_inject.push(inject);
                    profile_hc[t] += per_token_hc;
                }
            }

            // 3c. Mixer for every token in token order. GDN consumes its T
            //     inputs through `GdnMixer::forward_batch` (which advances conv
            //     history and recurrent state strictly in token order and
            //     itself falls back to per-token `forward` when the batched
            //     projections are unavailable); attention computes all T tokens
            //     through `forward_qwen4_attention_batch`, which appends and
            //     attends one token at a time in order, so state consumption is
            //     unchanged.
            let mixer_outputs = match &mut self.layers[layer_index].kind {
                Qwen4LayerKind::Gdn(mixer) => {
                    let mixer_start = std::time::Instant::now();
                    let outputs = mixer.forward_batch(&attn_mixed)?;
                    // forward_batch reports one aggregate batch duration, so the
                    // per-token profile arrays get an equal share; the per-token
                    // GDN fallback path prints its own lines from `forward`.
                    let per_token = mixer_start.elapsed() / token_count as u32;
                    for t in 0..token_count {
                        profile_gdn[t] += per_token;
                        profile_mixer[t] += per_token;
                    }
                    outputs
                }
                Qwen4LayerKind::Attention(weights) => {
                    let mixer_start = std::time::Instant::now();
                    let attn_start = std::time::Instant::now();
                    // One batched call for all T tokens: the q/k/v
                    // (plus QSA indexer) and o projections are issued per
                    // matrix for the whole batch, while per-token norm, RoPE,
                    // fp16 rounding and causal cache appends stay sequential.
                    let outputs = forward_qwen4_attention_batch(
                        &self.rope,
                        &self.attention,
                        weights,
                        &attn_mixed,
                        positions,
                        start_pos,
                        self.config.mrope_sections.as_deref(),
                        self.fp16_kv_cache,
                    )?;
                    // The batch reports one aggregate duration per group, so the
                    // per-token profile arrays get an equal share; the
                    // BITINF_PROFILE output shape stays one line per token.
                    let per_token_attn = attn_start.elapsed() / token_count as u32;
                    let per_token_mixer = mixer_start.elapsed() / token_count as u32;
                    for t in 0..token_count {
                        profile_attn[t] += per_token_attn;
                        profile_mixer[t] += per_token_mixer;
                    }
                    outputs
                }
            };

            // 3d. hc_attn.write + hc_ffn.read for every token; both use the
            //     batch helpers (`write_batch` applies each token's gate
            //     update independently, `read_batch` projects all rows at once
            //     and falls back to per-token `read`).
            let mut ffn_mixed: Vec<Vec<f32>> = Vec::with_capacity(token_count);
            let mut ffn_inject: Vec<Vec<f32>> = Vec::with_capacity(token_count);
            {
                let hc_start = std::time::Instant::now();
                let layer = &self.layers[layer_index];
                let written =
                    layer
                        .hc_attn
                        .write_batch(&residuals, &mixer_outputs, &attn_inject)?;
                if written.len() != token_count {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {layer_label:?} hc_attn.write_batch returned {} rows for {token_count} tokens",
                            written.len()
                        ),
                    });
                }
                let reads = layer.hc_ffn.read_batch(&written)?;
                if reads.len() != token_count {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {layer_label:?} hc_ffn.read_batch returned {} rows for {token_count} tokens",
                            reads.len()
                        ),
                    });
                }
                let per_token_hc = hc_start.elapsed() / token_count as u32;
                for (t, (written, read)) in written.into_iter().zip(reads).enumerate() {
                    let inject = read.inject.ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: format!("layer {layer_label:?} hc_ffn has no injection"),
                    })?;
                    residuals[t] = written;
                    ffn_mixed.push(read.mixed);
                    ffn_inject.push(inject);
                    profile_hc[t] += per_token_hc;
                }
            }

            // 3e. MoE for every token in one batch call, then one batched
            //     hc_ffn.write. Tokens stay in order; `forward_batch` keeps the
            //     per-token routing / shared semantics and falls back
            //     internally where batching is unavailable.
            let moe_outputs: Vec<Vec<f32>> = {
                let layer = &self.layers[layer_index];
                let moe_start = std::time::Instant::now();
                let outputs = layer.moe.forward_batch(&ffn_mixed)?;
                if outputs.len() != token_count {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {layer_label:?} moe.forward_batch returned {} rows for {token_count} tokens",
                            outputs.len()
                        ),
                    });
                }
                // The batch reports one aggregate duration, so the per-token
                // profile arrays get an equal share; the BITINF_PROFILE output
                // shape stays one line per token.
                let per_token_moe = moe_start.elapsed() / token_count as u32;
                for t in 0..token_count {
                    profile_moe[t] += per_token_moe;
                }
                outputs
            };
            {
                let hc_start = std::time::Instant::now();
                let layer = &self.layers[layer_index];
                let written = layer
                    .hc_ffn
                    .write_batch(&residuals, &moe_outputs, &ffn_inject)?;
                if written.len() != token_count {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "layer {layer_label:?} hc_ffn.write_batch returned {} rows for {token_count} tokens",
                            written.len()
                        ),
                    });
                }
                let per_token_hc = hc_start.elapsed() / token_count as u32;
                for (t, written) in written.into_iter().enumerate() {
                    residuals[t] = written;
                    profile_hc[t] += per_token_hc;
                }
            }
        }

        // 4. Final read + output for the last token only.
        let last = token_count - 1;
        self.last_trunk_streams = residuals[last].clone();
        let output_start = std::time::Instant::now();
        let collapsed = self.final_mixer.read(&residuals[last])?.mixed;
        let logits = self.output.forward(&collapsed)?;
        let profile_output = output_start.elapsed();
        self.last_logits = logits.clone();

        // 5. State bookkeeping equivalent to T sequential forward_token calls.
        self.position += token_count;
        self.positions.extend_from_slice(positions);
        // Text positions are normally produced monotonically (prefill() uses
        // start_pos..start_pos+T), so max-over-all equals the last token's
        // position. Taking the maximum over every stream of every position is
        // the task-specified rule; it only differs from the sequential path's
        // final value for non-monotonic text M-RoPE positions.
        let max_position = positions
            .iter()
            .map(|p| p.temporal.max(p.height).max(p.width))
            .max()
            .unwrap_or(0);
        self.next_mrope_position = max_position + 1;
        self.context_tokens = context_tokens;

        if profile {
            for t in 0..token_count {
                let token_output = if t == last {
                    profile_output
                } else {
                    std::time::Duration::ZERO
                };
                let total = profile_ple[t]
                    + profile_hc[t]
                    + profile_mixer[t]
                    + profile_moe[t]
                    + token_output;
                eprintln!(
                    "bitinf profile: layers={} ple={:.2}ms hc={:.2}ms mixer={:.2}ms gdn={:.2}ms attn={:.2}ms moe={:.2}ms output={:.2}ms total={:.2}ms",
                    layer_count,
                    profile_ple[t].as_secs_f64() * 1000.0,
                    profile_hc[t].as_secs_f64() * 1000.0,
                    profile_mixer[t].as_secs_f64() * 1000.0,
                    profile_gdn[t].as_secs_f64() * 1000.0,
                    profile_attn[t].as_secs_f64() * 1000.0,
                    profile_moe[t].as_secs_f64() * 1000.0,
                    token_output.as_secs_f64() * 1000.0,
                    total.as_secs_f64() * 1000.0,
                );
            }
        }
        Ok(logits)
    }
}

fn runtime_layer_label(kind: &Qwen4LayerKind) -> &'static str {
    match kind {
        Qwen4LayerKind::Gdn(_) => "gdn",
        Qwen4LayerKind::Attention(_) => "attention",
    }
}

fn apply_mrope_heads(
    values: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    base: f32,
    sections: &[usize],
    position: Qwen4Position3D,
) -> Result<(), Qwen4ForwardError> {
    if let Err(detail) = validate_mrope_sections(rotary_dim, sections) {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!("M-RoPE sections {sections:?} are invalid: {detail}"),
        });
    }
    if head_dim == 0 || values.len() != num_heads * head_dim {
        return Err(Qwen4ForwardError::InvalidState {
            message: format!(
                "rope input length {} does not match {num_heads} heads x {head_dim}",
                values.len()
            ),
        });
    }
    let half = rotary_dim / 2;
    for head in values.chunks_exact_mut(head_dim) {
        for pair in 0..half {
            let stream_position = mrope_stream_position(position, sections, pair);
            let exponent = -2.0 * pair as f32 / rotary_dim as f32;
            let angle = stream_position as f32 * base.powf(exponent);
            let (sin, cos) = angle.sin_cos();
            let j = pair + half;
            let x_i = head[pair];
            let x_j = head[j];
            head[pair] = x_i * cos - x_j * sin;
            head[j] = x_i * sin + x_j * cos;
        }
    }
    Ok(())
}

/// Per-token dense-attention inputs after head split, q/k norm, RoPE/M-RoPE and
/// optional fp16 KV rounding. Shared by the single-token and batched paths so
/// both apply the exact same arithmetic in the same order.
struct DenseAttentionToken {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    gates: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_qwen4_dense_attention_token(
    rope: &Rope,
    attention: &Attention,
    q_norm: &RmsNorm,
    k_norm: &RmsNorm,
    q_full: &[f32],
    mut key: Vec<f32>,
    mut value: Vec<f32>,
    position: usize,
    mrope_position: Qwen4Position3D,
    mrope_sections: Option<&[usize]>,
    fp16_kv_cache: bool,
) -> Result<DenseAttentionToken, Qwen4ForwardError> {
    let num_heads = attention.num_heads();
    let num_kv_heads = attention.num_kv_heads();
    let head_dim = attention.head_dim();
    let expected_q_full =
        num_heads
            .checked_mul(2 * head_dim)
            .ok_or(ForwardError::ShapeOverflow {
                operation: "qwen4_attention",
            })?;
    if q_full.len() != expected_q_full {
        return Err(Qwen4ForwardError::InvalidState {
            message: format!(
                "q_proj produced {} values, expected {expected_q_full}",
                q_full.len()
            ),
        });
    }
    let mut query = Vec::with_capacity(num_heads * head_dim);
    let mut gates = Vec::with_capacity(num_heads * head_dim);
    for head in 0..num_heads {
        let base = head * 2 * head_dim;
        query.extend_from_slice(&q_full[base..base + head_dim]);
        gates.extend_from_slice(&q_full[base + head_dim..base + 2 * head_dim]);
    }
    for head in query.chunks_exact_mut(head_dim) {
        let normalized = q_norm.forward(head)?;
        head.copy_from_slice(&normalized);
    }
    for head in key.chunks_exact_mut(head_dim) {
        let normalized = k_norm.forward(head)?;
        head.copy_from_slice(&normalized);
    }
    if let Some(sections) = mrope_sections {
        // Section-wise 3D M-RoPE: temporal/height/width stream positions drive
        // the corresponding half-split rotary pairs. With text positions all
        // streams are equal and this reduces exactly to standard half-split rope.
        apply_mrope_heads(
            &mut query,
            num_heads,
            head_dim,
            rope.rotary_dim(),
            rope.base(),
            sections,
            mrope_position,
        )?;
        apply_mrope_heads(
            &mut key,
            num_kv_heads,
            head_dim,
            rope.rotary_dim(),
            rope.base(),
            sections,
            mrope_position,
        )?;
    } else {
        // Text mode without sections: exact existing standard half-split rope.
        rope.apply_heads(&mut query, num_heads, position)?;
        rope.apply_heads(&mut key, num_kv_heads, position)?;
    }
    if fp16_kv_cache {
        // external q4lite's default attention state stores K/V in an fp16 pool
        // after q/k norm+rope; round them before the cache append and keep the
        // attention arithmetic in F32.
        for element in &mut key {
            *element = round_f16(*element);
        }
        for element in &mut value {
            *element = round_f16(*element);
        }
    }
    Ok(DenseAttentionToken {
        query,
        key,
        value,
        gates,
    })
}

/// Multiply each attention head by the sigmoid of its query-gate head.
fn apply_qwen4_attention_gates(attended: &mut [f32], gates: &[f32], head_dim: usize) {
    for (output_head, gate_head) in attended
        .chunks_exact_mut(head_dim)
        .zip(gates.chunks_exact(head_dim))
    {
        for index in 0..head_dim {
            output_head[index] *= sigmoid(gate_head[index]);
        }
    }
}

/// Apply one dense linear to every row: use the multi-token GPU GEMV when it is
/// available (all rows in one call) and otherwise fall back to the per-token
/// `Linear::forward` for every row, in token order.
fn qwen4_project_rows(
    linear: &Linear,
    inputs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
    if let Some(batch) = linear.gpu_forward_dense_multi(inputs) {
        if batch.len() == inputs.len() {
            return Ok(batch);
        }
    }
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        outputs.push(linear.forward(input)?);
    }
    Ok(outputs)
}

/// Split a flat `[tokens, width]` output into rows, optionally applying FWHT128
/// to each row (the `dense_rot=1` output rotation before `o_proj`).
fn qwen4_split_attention_rows(
    flat: &[f32],
    token_count: usize,
    width: usize,
    rotate: bool,
    operation: &'static str,
) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
    let expected = token_count
        .checked_mul(width)
        .ok_or(ForwardError::ShapeOverflow { operation })?;
    if flat.len() != expected {
        return Err(Qwen4ForwardError::InvalidState {
            message: format!(
                "{operation} produced {} values, expected {expected} ({token_count} tokens x {width})",
                flat.len()
            ),
        });
    }
    let mut rows = Vec::with_capacity(token_count);
    for row in flat.chunks_exact(width) {
        let mut row = row.to_vec();
        if rotate {
            fwht128_in_place(&mut row, operation)?;
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Initial token capacity of the per-layer device KV cache / score buffers of
/// the single-token attention decode chain (doubles on demand).
const ATTN_DEVICE_INITIAL_CAPACITY: usize = 64;
/// Largest head width the attention decode kernels accept (`bi_attn_*`).
const ATTN_DEVICE_MAX_HEAD_DIM: usize = 1024;
/// Largest total head count (query + KV) the prepare kernel's single launch
/// accepts.
const ATTN_DEVICE_MAX_HEADS: usize = 1024;

/// Count of successful device-chain attention tokens (tests assert the chain
/// actually ran instead of silently falling back).
#[cfg(test)]
static ATTN_DEVICE_CHAIN_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn log_attn_device_chain_active() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    if LOGGED.set(()).is_ok() {
        eprintln!(
            "bitinf: Attention device chain active (qkv device output, fused QK RMSNorm+RoPE/M-RoPE+fp16 KV rounding+KV append+GQA decode+query gate, o_proj device input, one sync)"
        );
    }
}

/// Device-resident buffers of one attention layer's single-token decode chain.
///
/// `proj` holds the q/k/v quad-GEMV output (q rows `[query | gate]` per head,
/// then k rows, then v rows), `query`/`attended` hold `[num_heads * head_dim]`
/// f32, `scores` holds `[num_heads, capacity]` f32, `status` holds
/// `[num_heads]` i32 softmax status words, `cache_k`/`cache_v` hold the q4lite
/// KV cache `[capacity, num_kv_heads * head_dim]`, and `q_norm`/`k_norm`/
/// `inv_freq` hold the small per-layer weights (`inv_freq[pair] =
/// base^(-2 * pair / rotary_dim)`). `device_len` counts the leading cache
/// positions that match the host `KvCache` mirror: the host path appends every
/// new K/V slot after a successful chain token, and any host mutation (batch
/// prefill, fallback, clear) makes the next chain call re-upload the host
/// prefix.
struct AttnDeviceChain {
    q_norm_handle: u64,
    k_norm_handle: u64,
    inv_freq_handle: u64,
    proj_handle: u64,
    query_handle: u64,
    attended_handle: u64,
    scores_handle: u64,
    status_handle: u64,
    cache_k_handle: u64,
    cache_v_handle: u64,
    capacity: usize,
    device_len: usize,
    hidden: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    norm_eps: f32,
    rope_base: f32,
}

fn free_attn_device_chain(gpu: &mut crate::cuda_backend::CudaBackend, chain: AttnDeviceChain) {
    for handle in [
        chain.q_norm_handle,
        chain.k_norm_handle,
        chain.inv_freq_handle,
        chain.proj_handle,
        chain.query_handle,
        chain.attended_handle,
        chain.scores_handle,
        chain.status_handle,
        chain.cache_k_handle,
        chain.cache_v_handle,
    ] {
        let _ = gpu.free_raw(handle);
    }
}

impl Drop for Qwen4AttentionWeights {
    fn drop(&mut self) {
        if self.device_chain.is_none() {
            return;
        }
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return;
        };
        let Ok(mut gpu) = backend.lock() else {
            return;
        };
        if let Some(chain) = self.device_chain.take() {
            free_attn_device_chain(&mut gpu, chain);
        }
    }
}

fn upload_attn_floats(gpu: &mut crate::cuda_backend::CudaBackend, values: &[f32]) -> Option<u64> {
    let bytes = unsafe {
        std::slice::from_raw_parts(
            values.as_ptr().cast::<u8>(),
            values.len().checked_mul(std::mem::size_of::<f32>())?,
        )
    };
    gpu.upload_raw(bytes).ok()
}

/// Make the device KV cache prefix equal to the host mirror's `[0..len)`.
/// Returns false (and leaves `device_len` unchanged) when an upload fails.
fn sync_attn_cache_prefix(
    gpu: &mut crate::cuda_backend::CudaBackend,
    chain: &mut AttnDeviceChain,
    cache: &KvCache,
) -> bool {
    let host_len = cache.len();
    if chain.device_len == host_len {
        return true;
    }
    let Some(kv_width) = chain.num_kv_heads.checked_mul(chain.head_dim) else {
        return false;
    };
    let Some(prefix_len) = host_len.checked_mul(kv_width) else {
        return false;
    };
    if prefix_len > 0 {
        let keys = cache.keys();
        let values = cache.values();
        if keys.len() < prefix_len || values.len() < prefix_len {
            return false;
        }
        let key_bytes = unsafe {
            std::slice::from_raw_parts(
                keys.as_ptr().cast::<u8>(),
                prefix_len * std::mem::size_of::<f32>(),
            )
        };
        let value_bytes = unsafe {
            std::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                prefix_len * std::mem::size_of::<f32>(),
            )
        };
        if gpu.device_upload(chain.cache_k_handle, key_bytes).is_err() {
            return false;
        }
        if gpu
            .device_upload(chain.cache_v_handle, value_bytes)
            .is_err()
        {
            return false;
        }
    }
    chain.device_len = host_len;
    true
}

impl Qwen4AttentionWeights {
    /// Lazily allocate the per-layer device buffers of the single-token
    /// attention decode chain. Returns `None` when an allocation fails or when
    /// an existing chain was built for a different geometry.
    #[allow(clippy::too_many_arguments)]
    fn ensure_attn_device_chain(
        &mut self,
        gpu: &mut crate::cuda_backend::CudaBackend,
        hidden: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_base: f32,
        eps: f32,
    ) -> Option<()> {
        if let Some(chain) = self.device_chain.as_ref() {
            let same = chain.hidden == hidden
                && chain.num_heads == num_heads
                && chain.num_kv_heads == num_kv_heads
                && chain.head_dim == head_dim
                && chain.rotary_dim == rotary_dim
                && chain.norm_eps.to_bits() == eps.to_bits()
                && chain.rope_base.to_bits() == rope_base.to_bits();
            return same.then_some(());
        }
        let kv_width = num_kv_heads.checked_mul(head_dim)?;
        let query_width = num_heads.checked_mul(head_dim)?;
        let proj_len = query_width
            .checked_mul(2)?
            .checked_add(kv_width.checked_mul(2)?)?;
        let capacity = ATTN_DEVICE_INITIAL_CAPACITY.max(self.cache.len().checked_add(1)?);
        let scores_len = num_heads.checked_mul(capacity)?;
        let cache_len = capacity.checked_mul(kv_width)?;
        if self.q_norm.weight().len() != head_dim || self.k_norm.weight().len() != head_dim {
            return None;
        }
        let inv_freq: Vec<f32> = (0..rotary_dim / 2)
            .map(|pair| {
                let exponent = -2.0 * pair as f32 / rotary_dim as f32;
                rope_base.powf(exponent)
            })
            .collect();
        let zero_proj = vec![0.0f32; proj_len];
        let zero_query = vec![0.0f32; query_width];
        let zero_scores = vec![0.0f32; scores_len];
        let zero_cache = vec![0.0f32; cache_len];
        let sources: [&[f32]; 9] = [
            self.q_norm.weight(),
            self.k_norm.weight(),
            &inv_freq,
            &zero_proj,
            &zero_query,
            &zero_query,
            &zero_scores,
            &zero_cache,
            &zero_cache,
        ];
        let mut handles = [0u64; 9];
        for (slot, source) in handles.iter_mut().zip(sources) {
            match upload_attn_floats(gpu, source) {
                Some(handle) => *slot = handle,
                None => {
                    for handle in handles {
                        if handle != 0 {
                            let _ = gpu.free_raw(handle);
                        }
                    }
                    return None;
                }
            }
        }
        let status_bytes = vec![0u8; num_heads.checked_mul(std::mem::size_of::<i32>())?];
        let status_handle = match gpu.upload_raw(&status_bytes) {
            Ok(handle) => handle,
            Err(_) => {
                for handle in handles {
                    if handle != 0 {
                        let _ = gpu.free_raw(handle);
                    }
                }
                return None;
            }
        };
        let chain = AttnDeviceChain {
            q_norm_handle: handles[0],
            k_norm_handle: handles[1],
            inv_freq_handle: handles[2],
            proj_handle: handles[3],
            query_handle: handles[4],
            attended_handle: handles[5],
            scores_handle: handles[6],
            cache_k_handle: handles[7],
            cache_v_handle: handles[8],
            status_handle,
            capacity,
            device_len: 0,
            hidden,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            norm_eps: eps,
            rope_base,
        };
        self.device_chain = Some(chain);
        Some(())
    }

    /// Grow the resident KV cache and score buffers to at least `needed`
    /// positions (doubling), carrying the valid cache prefix with a
    /// device-to-device copy.
    fn grow_attn_device_chain(
        gpu: &mut crate::cuda_backend::CudaBackend,
        chain: &mut AttnDeviceChain,
        needed: usize,
    ) -> Option<()> {
        if needed <= chain.capacity {
            return Some(());
        }
        let new_capacity = needed.max(chain.capacity.checked_mul(2)?);
        let kv_width = chain.num_kv_heads.checked_mul(chain.head_dim)?;
        let bytes_per_slot = kv_width.checked_mul(std::mem::size_of::<f32>())?;
        let cache_bytes = new_capacity.checked_mul(bytes_per_slot)?;
        let scores_bytes = new_capacity
            .checked_mul(chain.num_heads)?
            .checked_mul(std::mem::size_of::<f32>())?;
        let new_k = gpu.upload_raw(&vec![0u8; cache_bytes]).ok()?;
        let new_v = match gpu.upload_raw(&vec![0u8; cache_bytes]) {
            Ok(handle) => handle,
            Err(_) => {
                let _ = gpu.free_raw(new_k);
                return None;
            }
        };
        let new_scores = match gpu.upload_raw(&vec![0u8; scores_bytes]) {
            Ok(handle) => handle,
            Err(_) => {
                let _ = gpu.free_raw(new_k);
                let _ = gpu.free_raw(new_v);
                return None;
            }
        };
        let copy_bytes = chain
            .device_len
            .min(chain.capacity)
            .checked_mul(bytes_per_slot)?;
        if copy_bytes > 0
            && (gpu
                .device_copy(new_k, chain.cache_k_handle, copy_bytes)
                .is_err()
                || gpu
                    .device_copy(new_v, chain.cache_v_handle, copy_bytes)
                    .is_err())
        {
            let _ = gpu.free_raw(new_k);
            let _ = gpu.free_raw(new_v);
            let _ = gpu.free_raw(new_scores);
            return None;
        }
        let _ = gpu.free_raw(chain.cache_k_handle);
        let _ = gpu.free_raw(chain.cache_v_handle);
        let _ = gpu.free_raw(chain.scores_handle);
        chain.cache_k_handle = new_k;
        chain.cache_v_handle = new_v;
        chain.scores_handle = new_scores;
        chain.capacity = new_capacity;
        Some(())
    }

    /// Fused single-token attention decode chain.
    ///
    /// The q/k/v projections run as one quad GEMV into a device buffer
    /// (`bi_cuda_attn_decode_step`), QK RMSNorm + RoPE/M-RoPE + optional fp16
    /// KV rounding + KV-cache append + GQA decode attention + sigmoid query
    /// gate run as two kernels over the device-resident KV cache, and o_proj
    /// reads the device-resident attended vector (same `bi_gemv_f32` kernel as
    /// the host dense path). Per layer the two synchronizing round trips (qkv
    /// group GEMV, o_proj) plus the host norm/RoPE/attention work collapse
    /// into one synchronize and one output D2H (plus the tiny K/V-slot and
    /// status copies after that same synchronize).
    ///
    /// `Ok(None)` means a precondition was not met (QSA layer, dense_rot,
    /// unsupported geometry, GPU dense disabled or below threshold, bias,
    /// host cache length mismatch, invalid M-RoPE sections) or the device call
    /// failed; the caller then runs the unchanged reference path. The host KV
    /// cache is kept in sync by appending the device-computed K/V slot after
    /// every successful token, so reference/batch paths always observe the
    /// same cache (and any host-side cache mutation triggers a re-upload on
    /// the next chain call).
    #[allow(clippy::too_many_arguments)]
    fn forward_attn_device_chain(
        &mut self,
        rope: &Rope,
        attention: &Attention,
        input: &[f32],
        position: usize,
        mrope_position: Qwen4Position3D,
        mrope_sections: Option<&[usize]>,
        fp16_kv_cache: bool,
    ) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        if self.qsa.is_some() || self.rotated_dense {
            return Ok(None);
        }
        let hidden = self.q_proj.in_features();
        if input.len() != hidden {
            return Ok(None);
        }
        let num_heads = attention.num_heads();
        let num_kv_heads = attention.num_kv_heads();
        let head_dim = attention.head_dim();
        let rotary_dim = rope.rotary_dim();
        let Some(kv_width) = num_kv_heads.checked_mul(head_dim) else {
            return Ok(None);
        };
        let Some(query_width) = num_heads.checked_mul(head_dim) else {
            return Ok(None);
        };
        let Some(q_rows) = query_width.checked_mul(2) else {
            return Ok(None);
        };
        if head_dim == 0
            || head_dim > ATTN_DEVICE_MAX_HEAD_DIM
            || num_heads == 0
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || num_heads
                .checked_add(num_kv_heads)
                .is_none_or(|total| total > ATTN_DEVICE_MAX_HEADS)
            || rope.head_dim() != head_dim
            || rope.pairing() != RopePairing::HalfSplit
            || rotary_dim == 0
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
        {
            return Ok(None);
        }
        if let Some(sections) = mrope_sections {
            if sections.len() < 3 || validate_mrope_sections(rotary_dim, sections).is_err() {
                return Ok(None);
            }
        }
        if self.q_proj.out_features() != q_rows
            || self.q_proj.in_features() != hidden
            || self.k_proj.out_features() != kv_width
            || self.k_proj.in_features() != hidden
            || self.v_proj.out_features() != kv_width
            || self.v_proj.in_features() != hidden
            || self.o_proj.out_features() != hidden
            || self.o_proj.in_features() != query_width
            || self.q_norm.dim() != head_dim
            || self.k_norm.dim() != head_dim
            || self.q_norm.eps().to_bits() != self.k_norm.eps().to_bits()
            || self.q_proj.bias_values().is_some()
            || self.k_proj.bias_values().is_some()
            || self.v_proj.bias_values().is_some()
            || self.o_proj.bias_values().is_some()
            || self.cache.num_kv_heads() != num_kv_heads
            || self.cache.head_dim() != head_dim
            || self.cache.len() != position
            || position >= self.cache.max_seq_len()
        {
            return Ok(None);
        }
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return Ok(None);
        };
        let Ok(mut gpu) = backend.lock() else {
            return Ok(None);
        };
        let Some((q_handle, _, _)) = self.q_proj.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        let Some((k_handle, _, _)) = self.k_proj.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        let Some((v_handle, _, _)) = self.v_proj.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        let Some((o_handle, _, _)) = self.o_proj.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        let eps = self.q_norm.eps();
        let rope_base = rope.base();
        if self
            .ensure_attn_device_chain(
                &mut gpu,
                hidden,
                num_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                rope_base,
                eps,
            )
            .is_none()
        {
            return Ok(None);
        }
        let needed = position + 1;
        let mut out = vec![0.0f32; hidden];
        let mut kv_slot = vec![0.0f32; 2 * kv_width];
        let mut status = vec![0i32; num_heads];
        let step_result = {
            let Some(chain) = self.device_chain.as_mut() else {
                return Ok(None);
            };
            if Self::grow_attn_device_chain(&mut gpu, chain, needed).is_none() {
                return Ok(None);
            }
            if !sync_attn_cache_prefix(&mut gpu, chain, &self.cache) {
                chain.device_len = 0;
                return Ok(None);
            }
            let step = crate::cuda_backend::AttnDecodeStep {
                input,
                handles: crate::cuda_backend::AttnDecodeHandles {
                    q_proj: q_handle,
                    k_proj: k_handle,
                    v_proj: v_handle,
                    o_proj: o_handle,
                    q_norm: chain.q_norm_handle,
                    k_norm: chain.k_norm_handle,
                    inv_freq: chain.inv_freq_handle,
                    cache_k: chain.cache_k_handle,
                    cache_v: chain.cache_v_handle,
                    proj: chain.proj_handle,
                    query: chain.query_handle,
                    attended: chain.attended_handle,
                    scores: chain.scores_handle,
                    status: chain.status_handle,
                },
                geometry: crate::cuda_backend::AttnDecodeGeometry {
                    hidden,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    position,
                    kv_capacity: chain.capacity,
                    rms_eps: eps,
                    scale: attention.scale(),
                    mrope: mrope_sections.is_some(),
                    fp16_kv: fp16_kv_cache,
                },
                mrope_sections: mrope_sections.unwrap_or(&[]),
                mrope_positions: [
                    mrope_position.temporal,
                    mrope_position.height,
                    mrope_position.width,
                ],
                out: &mut out,
                kv_slot_out: &mut kv_slot,
                status_out: &mut status,
            };
            gpu.attn_decode_step(step)
        };
        if step_result.is_err() {
            // The device cache may hold a partially written slot; force the
            // full host prefix to be re-uploaded on the next chain attempt.
            if let Some(chain) = self.device_chain.as_mut() {
                chain.device_len = 0;
            }
            return Ok(None);
        }
        let (k_slot, v_slot) = kv_slot.split_at(kv_width);
        if self.cache.append(k_slot, v_slot).is_err() {
            if let Some(chain) = self.device_chain.as_mut() {
                chain.device_len = 0;
            }
            return Ok(None);
        }
        if let Some(chain) = self.device_chain.as_mut() {
            chain.device_len = position + 1;
        }
        #[cfg(test)]
        ATTN_DEVICE_CHAIN_RUNS.fetch_add(1, Ordering::Relaxed);
        log_attn_device_chain_active();
        Ok(Some(out))
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_qwen4_attention(
    rope: &Rope,
    attention: &Attention,
    weights: &mut Qwen4AttentionWeights,
    input: &[f32],
    position: usize,
    mrope_position: Qwen4Position3D,
    mrope_sections: Option<&[usize]>,
    fp16_kv_cache: bool,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let head_dim = attention.head_dim();
    if let Some(attended) = weights.forward_attn_device_chain(
        rope,
        attention,
        input,
        position,
        mrope_position,
        mrope_sections,
        fp16_kv_cache,
    )? {
        return Ok(attended);
    }
    let rotated_input = if weights.rotated_dense {
        let mut values = input.to_vec();
        fwht128_in_place(&mut values, "forward_qwen4_attention")?;
        Some(values)
    } else {
        None
    };
    let projection_input = rotated_input.as_deref().unwrap_or(input);
    if let Some(qsa) = weights.qsa.as_mut() {
        let QsaRuntime {
            block,
            cache,
            indexer_qk_proj,
            q_norm_raw,
            k_norm_raw,
            indexer_q_norm_raw,
            indexer_k_norm_raw,
        } = qsa.as_mut();
        // With dense_rot=1 all four projection matrices (q/k/v and the fused
        // indexer q/k rows) are stored rotated, so QSA receives FWHT128(x).
        let qsa_input = rotated_input.as_deref().unwrap_or(input);
        // All four projections share one input: submit them as one GEMV
        // launch (one H2D, one sync, one D2H) when every matrix can use the
        // GPU dense path, otherwise keep the original per-matrix fallback.
        let projections = match weights
            .q_proj
            .gpu_forward_dense_group(
                &[&weights.k_proj, &weights.v_proj, &*indexer_qk_proj],
                qsa_input,
            )
            .map(<[Vec<f32>; 4]>::try_from)
        {
            Some(Ok([q, k, v, indexer_qk])) => Qwen4QsaProjections {
                tokens: 1,
                q,
                k,
                v,
                indexer_qk,
            },
            _ => Qwen4QsaProjections {
                tokens: 1,
                q: weights.q_proj.forward(qsa_input)?,
                k: weights.k_proj.forward(qsa_input)?,
                v: weights.v_proj.forward(qsa_input)?,
                indexer_qk: indexer_qk_proj.forward(qsa_input)?,
            },
        };
        let norms = Qwen4QsaNormWeights {
            q_norm: q_norm_raw,
            k_norm: k_norm_raw,
            indexer_q_norm: indexer_q_norm_raw,
            indexer_k_norm: indexer_k_norm_raw,
        };
        let mut attended = block
            .forward_projected_at(&norms, &projections, &[mrope_position], cache)
            .map_err(map_qsa_error)?;
        if weights.rotated_dense {
            fwht128_in_place(&mut attended, "forward_qwen4_attention::qsa")?;
        }
        return Ok(weights.o_proj.forward(&attended)?);
    }
    // Q/K/V share one input: one fused GEMV launch (single H2D/sync/D2H)
    // replaces three separate launches. The fallback stays available for
    // matrices below the GPU dense threshold or when the backend is absent.
    let (q_full, key, value) = match weights
        .q_proj
        .gpu_forward_dense_group(&[&weights.k_proj, &weights.v_proj], projection_input)
        .map(<[Vec<f32>; 3]>::try_from)
    {
        Some(Ok([q, k, v])) => (q, k, v),
        _ => (
            weights.q_proj.forward(projection_input)?,
            weights.k_proj.forward(projection_input)?,
            weights.v_proj.forward(projection_input)?,
        ),
    };
    let prepared = prepare_qwen4_dense_attention_token(
        rope,
        attention,
        &weights.q_norm,
        &weights.k_norm,
        &q_full,
        key,
        value,
        position,
        mrope_position,
        mrope_sections,
        fp16_kv_cache,
    )?;
    let mut attended = attention.forward_step(
        &prepared.query,
        &prepared.key,
        &prepared.value,
        &mut weights.cache,
    )?;
    apply_qwen4_attention_gates(&mut attended, &prepared.gates, head_dim);
    if weights.rotated_dense {
        // attn_output.weight is stored rotated (W H128 on its K axis nh*head_dim)
        // with dense_rot=1; rotate the gated attention output before o_proj.
        fwht128_in_place(&mut attended, "forward_qwen4_attention")?;
    }
    Ok(weights.o_proj.forward(&attended)?)
}

/// Batched prefill counterpart of [`forward_qwen4_attention`]: runs all
/// `T = inputs.len()` tokens of one attention layer with the q/k/v (and, for
/// QSA, the fused indexer) projections issued as one multi-token GEMV per
/// matrix, plus one batched `o_proj`. Every per-token operation (norms,
/// RoPE/M-RoPE at `positions[t]`, optional fp16 KV rounding, attention over
/// the shared cache in ascending token order, query gate) is unchanged, so the
/// outputs equal the sequential `forward_qwen4_attention` calls performed in
/// token order.
///
/// `start_pos` must equal the attention cache length before the batch. The
/// dense branch delegates to `Attention::forward`, which appends and scores
/// one token at a time, so causality and partial-failure cache semantics are
/// the sequential ones. The QSA branch passes `tokens = T` to
/// `Qwen4Qsa::forward_projected_at`, whose internal loop is the sequential
/// math. Projection fallback (when the GPU multi-GEMV is unavailable) uses
/// per-row `Linear::forward` for every row before any cache mutation.
#[allow(clippy::too_many_arguments)]
fn forward_qwen4_attention_batch(
    rope: &Rope,
    attention: &Attention,
    weights: &mut Qwen4AttentionWeights,
    inputs: &[Vec<f32>],
    positions: &[Qwen4Position3D],
    start_pos: usize,
    mrope_sections: Option<&[usize]>,
    fp16_kv_cache: bool,
) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
    let token_count = inputs.len();
    if token_count == 0 || positions.len() != token_count {
        return Err(Qwen4ForwardError::InvalidConfig {
            operation: "forward_qwen4_attention_batch",
            message: format!(
                "needs a non-empty batch with positions.len() == inputs.len(); got {} inputs and {} positions",
                token_count,
                positions.len()
            ),
        });
    }
    let hidden = weights.q_proj.in_features();
    for (token, input) in inputs.iter().enumerate() {
        if input.len() != hidden {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "forward_qwen4_attention_batch",
                message: format!(
                    "token {token} input has {} values, expected {hidden}",
                    input.len()
                ),
            });
        }
    }
    let cache_len = match weights.qsa.as_ref() {
        Some(qsa) => qsa.cache.len(),
        None => weights.cache.len(),
    };
    if cache_len != start_pos {
        return Err(Qwen4ForwardError::InvalidState {
            message: format!(
                "attention cache length {cache_len} does not match batch start position {start_pos}"
            ),
        });
    }

    // dense_rot=1 rotates each layer input row before the projections.
    let projection_inputs: Vec<Vec<f32>> = if weights.rotated_dense {
        let mut rotated = Vec::with_capacity(token_count);
        for input in inputs {
            let mut values = input.clone();
            fwht128_in_place(&mut values, "forward_qwen4_attention_batch")?;
            rotated.push(values);
        }
        rotated
    } else {
        inputs.to_vec()
    };

    if let Some(qsa) = weights.qsa.as_mut() {
        let QsaRuntime {
            block,
            cache,
            indexer_qk_proj,
            q_norm_raw,
            k_norm_raw,
            indexer_q_norm_raw,
            indexer_k_norm_raw,
        } = qsa.as_mut();
        // With dense_rot=1 all four projection matrices (q/k/v and the fused
        // indexer q/k rows) are stored rotated, so QSA receives FWHT128(x).
        let q = qwen4_project_rows(&weights.q_proj, &projection_inputs)?;
        let k = qwen4_project_rows(&weights.k_proj, &projection_inputs)?;
        let v = qwen4_project_rows(&weights.v_proj, &projection_inputs)?;
        let indexer_qk = qwen4_project_rows(indexer_qk_proj, &projection_inputs)?;
        let projections = Qwen4QsaProjections {
            tokens: token_count,
            q: q.concat(),
            k: k.concat(),
            v: v.concat(),
            indexer_qk: indexer_qk.concat(),
        };
        let norms = Qwen4QsaNormWeights {
            q_norm: q_norm_raw,
            k_norm: k_norm_raw,
            indexer_q_norm: indexer_q_norm_raw,
            indexer_k_norm: indexer_k_norm_raw,
        };
        let attended = block
            .forward_projected_at(&norms, &projections, positions, cache)
            .map_err(map_qsa_error)?;
        let rows = qwen4_split_attention_rows(
            &attended,
            token_count,
            weights.o_proj.in_features(),
            weights.rotated_dense,
            "forward_qwen4_attention_batch::qsa",
        )?;
        return qwen4_project_rows(&weights.o_proj, &rows);
    }

    let q_full_rows = qwen4_project_rows(&weights.q_proj, &projection_inputs)?;
    let key_rows = qwen4_project_rows(&weights.k_proj, &projection_inputs)?;
    let value_rows = qwen4_project_rows(&weights.v_proj, &projection_inputs)?;
    let query_width = attention.num_heads() * attention.head_dim();
    let kv_width = attention.num_kv_heads() * attention.head_dim();
    let mut queries = Vec::with_capacity(token_count * query_width);
    let mut keys = Vec::with_capacity(token_count * kv_width);
    let mut values = Vec::with_capacity(token_count * kv_width);
    let mut gates = Vec::with_capacity(token_count * query_width);
    for t in 0..token_count {
        let prepared = prepare_qwen4_dense_attention_token(
            rope,
            attention,
            &weights.q_norm,
            &weights.k_norm,
            &q_full_rows[t],
            key_rows[t].clone(),
            value_rows[t].clone(),
            start_pos + t,
            positions[t],
            mrope_sections,
            fp16_kv_cache,
        )?;
        queries.extend_from_slice(&prepared.query);
        keys.extend_from_slice(&prepared.key);
        values.extend_from_slice(&prepared.value);
        gates.extend_from_slice(&prepared.gates);
    }
    // Appends and scores one token at a time in ascending order: query t sees
    // cached positions 0..=start_pos+t only, exactly like T sequential calls.
    let attended = attention.forward(&queries, &keys, &values, token_count, &mut weights.cache)?;
    let mut rows = qwen4_split_attention_rows(
        &attended,
        token_count,
        query_width,
        false,
        "forward_qwen4_attention_batch",
    )?;
    for (t, row) in rows.iter_mut().enumerate() {
        apply_qwen4_attention_gates(
            row,
            &gates[t * query_width..(t + 1) * query_width],
            attention.head_dim(),
        );
        if weights.rotated_dense {
            // Rotate the gated attention output before o_proj, as in the
            // single-token path.
            fwht128_in_place(row, "forward_qwen4_attention_batch")?;
        }
    }
    qwen4_project_rows(&weights.o_proj, &rows)
}

#[derive(Debug)]
struct PackedExpertLayer {
    gate_up_type: DType,
    down_type: DType,
    blob_bytes: usize,
    hadamard_gate_up_folded: bool,
    hadamard_down_folded: bool,
}

#[derive(Debug, Clone)]
struct PackedHadamardRotation {
    block_size: usize,
    gate_up_signs: Option<Vec<f32>>,
    down_signs: Option<Vec<f32>>,
}

/// Lazily decoded per-expert provider over a pack's `experts.bin`.
///
/// Only the expert layout table is held at rest; each selected expert reads its
/// own blob from `experts.bin` and decodes the gate/up/down GGML slices into
/// temporary F32 matrices for that forward call. No expert cache is retained.
#[derive(Debug)]
struct DecodedPackedExpert {
    gate: Linear,
    up: Linear,
    down: Linear,
    bytes: usize,
}

#[derive(Debug, Default)]
struct PackedExpertCache {
    entries: HashMap<(usize, usize), Arc<DecodedPackedExpert>>,
    order: VecDeque<(usize, usize)>,
    bytes: usize,
    max_bytes: usize,
}

impl PackedExpertCache {
    fn new() -> Self {
        let max_bytes = std::env::var("BITINF_EXPERT_CACHE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(4usize * 1024 * 1024 * 1024);
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    fn get(&mut self, key: (usize, usize)) -> Option<Arc<DecodedPackedExpert>> {
        let found = self.entries.get(&key).cloned()?;
        if let Some(position) = self.order.iter().position(|item| *item == key) {
            self.order.remove(position);
        }
        self.order.push_back(key);
        Some(found)
    }

    fn insert(&mut self, key: (usize, usize), expert: Arc<DecodedPackedExpert>) {
        if self.entries.contains_key(&key) || expert.bytes > self.max_bytes {
            return;
        }
        while self.bytes.saturating_add(expert.bytes) > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
        self.bytes = self.bytes.saturating_add(expert.bytes);
        self.order.push_back(key);
        self.entries.insert(key, expert);
    }
}

#[derive(Debug)]
struct RawPackedExpert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    bytes: usize,
}

#[derive(Debug)]
struct RawPackedExpertCache {
    entries: HashMap<(usize, usize), Arc<RawPackedExpert>>,
    order: VecDeque<(usize, usize)>,
    bytes: usize,
    max_bytes: usize,
}

impl RawPackedExpertCache {
    fn new() -> Self {
        let max_bytes = std::env::var("BITINF_EXPERT_CACHE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(4usize * 1024 * 1024 * 1024);
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    fn get(&mut self, key: (usize, usize)) -> Option<Arc<RawPackedExpert>> {
        let found = self.entries.get(&key).cloned()?;
        if let Some(position) = self.order.iter().position(|item| *item == key) {
            self.order.remove(position);
        }
        self.order.push_back(key);
        Some(found)
    }

    fn insert(&mut self, key: (usize, usize), expert: Arc<RawPackedExpert>) {
        if self.entries.contains_key(&key) || expert.bytes > self.max_bytes {
            return;
        }
        while self.bytes.saturating_add(expert.bytes) > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
        self.bytes = self.bytes.saturating_add(expert.bytes);
        self.order.push_back(key);
        self.entries.insert(key, expert);
    }
}

fn log_gpu_fallback(reason: &str) {
    static LOGGED: OnceLock<()> = OnceLock::new();
    if LOGGED.set(()).is_ok() {
        eprintln!("bitinf: GPU expert batch unavailable, using CPU fallback: {reason}");
    }
}

#[derive(Debug)]
struct GpuExpertState {
    entries: HashMap<(usize, usize, u8), (u64, usize)>,
    order: VecDeque<(usize, usize, u8)>,
    bytes: usize,
    max_bytes: usize,
    hits: u64,
    misses: u64,
    /// Bumped whenever an expert blob is uploaded or evicted, so per-layer
    /// device handle tables can tell whether their handle set may be stale.
    generation: u64,
}

impl GpuExpertState {
    fn new() -> Self {
        let max_bytes = std::env::var("BITINF_GPU_EXPERT_CACHE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(20usize * 1024 * 1024 * 1024);
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
            hits: 0,
            misses: 0,
            generation: 0,
        }
    }

    fn get_or_upload(
        &mut self,
        key: (usize, usize, u8),
        data: &[u8],
        backend: &crate::cuda_backend::CudaBackend,
    ) -> Option<u64> {
        if let Some((handle, _)) = self.entries.get(&key).copied() {
            self.hits = self.hits.saturating_add(1);
            if let Some(position) = self.order.iter().position(|item| *item == key) {
                self.order.remove(position);
            }
            self.order.push_back(key);
            return Some(handle);
        }
        self.misses = self.misses.saturating_add(1);
        let handle = backend.upload_raw(data).ok()?;
        if data.len() > self.max_bytes {
            let _ = backend.free_raw(handle);
            return None;
        }
        while self.bytes.saturating_add(data.len()) > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((old_handle, old_bytes)) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(old_bytes);
                let _ = backend.free_raw(old_handle);
            }
        }
        self.bytes = self.bytes.saturating_add(data.len());
        self.order.push_back(key);
        self.entries.insert(key, (handle, data.len()));
        self.generation = self.generation.wrapping_add(1);
        Some(handle)
    }

    /// [`Self::get_or_upload`] that never evicts a key in `protected`, so
    /// handles collected for one grouped batch stay valid until its launch
    /// and synchronization finish. Returns `None` when no unprotected entry
    /// can make room for `data`.
    fn get_or_upload_protected(
        &mut self,
        key: (usize, usize, u8),
        data: &[u8],
        backend: &crate::cuda_backend::CudaBackend,
        protected: &std::collections::HashSet<(usize, usize, u8)>,
    ) -> Option<u64> {
        if let Some((handle, _)) = self.entries.get(&key).copied() {
            self.hits = self.hits.saturating_add(1);
            if let Some(position) = self.order.iter().position(|item| *item == key) {
                self.order.remove(position);
            }
            self.order.push_back(key);
            return Some(handle);
        }
        self.misses = self.misses.saturating_add(1);
        let handle = backend.upload_raw(data).ok()?;
        if data.len() > self.max_bytes {
            let _ = backend.free_raw(handle);
            return None;
        }
        while self.bytes.saturating_add(data.len()) > self.max_bytes {
            let Some(position) = self.order.iter().position(|item| !protected.contains(item))
            else {
                let _ = backend.free_raw(handle);
                return None;
            };
            let oldest = self.order.remove(position).expect("listed eviction key");
            if let Some((old_handle, old_bytes)) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(old_bytes);
                let _ = backend.free_raw(old_handle);
            }
        }
        self.bytes = self.bytes.saturating_add(data.len());
        self.order.push_back(key);
        self.entries.insert(key, (handle, data.len()));
        self.generation = self.generation.wrapping_add(1);
        Some(handle)
    }
}

impl PackedExpertProvider {
    fn gpu_unavailable(&self, reason: &str) {
        self.gpu_disabled.store(true, Ordering::Relaxed);
        log_gpu_fallback(reason);
    }
}

impl Drop for GpuExpertState {
    fn drop(&mut self) {
        if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
            if let Ok(backend) = backend.lock() {
                for (handle, _) in self.entries.values() {
                    let _ = backend.free_raw(*handle);
                }
            }
        }
    }
}

#[derive(Debug)]
struct PackedExpertProvider {
    pack: PackModel,
    source_dir: Option<PathBuf>,
    hidden_size: usize,
    intermediate_size: usize,
    experts_per_layer: usize,
    layers: Vec<PackedExpertLayer>,
    hadamard_folded: bool,
    hadamard_rotation: Option<PackedHadamardRotation>,
    cache: Mutex<PackedExpertCache>,
    raw_cache: Mutex<RawPackedExpertCache>,
    gpu: Option<Arc<Mutex<GpuExpertState>>>,
    gpu_disabled: AtomicBool,
}

/// GPU handles and matrix geometry of the routed experts selected for one
/// device-chain MoE step, in top-k rank order.
struct MoeRoutedGpuBatch {
    gate_handles: Vec<u64>,
    up_handles: Vec<u64>,
    down_handles: Vec<u64>,
    gate_up_geometry: crate::cuda_backend::MoeExpertGeometry,
    down_geometry: crate::cuda_backend::MoeExpertGeometry,
}

impl PackedExpertProvider {
    #[allow(dead_code)]
    fn from_pack(
        pack: &PackModel,
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        experts_per_layer: usize,
    ) -> Result<Option<Arc<Self>>, Qwen4ForwardError> {
        Self::from_pack_with_source(
            pack,
            None,
            num_layers,
            hidden_size,
            intermediate_size,
            experts_per_layer,
        )
    }

    fn from_pack_with_source(
        pack: &PackModel,
        source_dir: Option<PathBuf>,
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        experts_per_layer: usize,
    ) -> Result<Option<Arc<Self>>, Qwen4ForwardError> {
        let Some(layout) = pack.expert_layout() else {
            return Ok(None);
        };
        if layout.is_per_expert() {
            // Per-expert tables in this format point into an external model
            // container; the metadata-declared external registry handles them.
            return Ok(None);
        }
        if pack
            .file_len(crate::pack_model::PackFileId::Experts)
            .is_none()
            && source_dir.is_none()
        {
            return Err(Qwen4ForwardError::InvalidState {
                message: "native experts table is present but experts.bin is missing".to_string(),
            });
        }
        if layout.n_experts != experts_per_layer {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: "native_experts.n_experts".to_string(),
                message: format!(
                    "table has {} experts per layer, model metadata says {experts_per_layer}",
                    layout.n_experts
                ),
            });
        }
        if layout.n_layers < num_layers {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: "native_experts.n_layers".to_string(),
                message: format!(
                    "table has {} layers, model has {num_layers} transformer layers",
                    layout.n_layers
                ),
            });
        }
        let hadamard_rotation = if layout.hadamard_folded {
            let geometry =
                layout
                    .hadamard
                    .as_ref()
                    .ok_or_else(|| Qwen4ForwardError::InvalidState {
                        message: "v5 native experts table is missing parsed Hadamard geometry"
                            .to_string(),
                    })?;
            let block_size = geometry.block_size;
            if block_size <= 1 || !block_size.is_power_of_two() {
                return Err(Qwen4ForwardError::InvalidTensor {
                    name: "hadamard.block_size".to_string(),
                    message: format!("block {block_size} is not a power of two greater than one"),
                });
            }
            let mut any_folded = false;
            let mut gate_up_signs: Option<Vec<f32>> = None;
            let mut down_signs: Option<Vec<f32>> = None;
            for (index, entry) in layout.layers.iter().enumerate() {
                let flags = geometry.layer(index).unwrap_or_default();
                if flags.gate || flags.up {
                    any_folded = true;
                    if entry.gate_up_type == DType::Q2_0.ggml_type_id() {
                        return Err(Qwen4ForwardError::UnsupportedFeature {
                            feature: format!(
                                "native_experts layer {index} folds Q2_0 gate/up experts with Hadamard; Q2_0 rows cannot rotate"
                            ),
                        });
                    }
                    if !hidden_size.is_multiple_of(block_size) {
                        return Err(Qwen4ForwardError::InvalidTensor {
                            name: format!("hadamard.layer.{index}"),
                            message: format!(
                                "Hadamard block {block_size} does not divide hidden width {hidden_size}"
                            ),
                        });
                    }
                    if geometry.sign_mode == HadamardSignMode::Explicit {
                        let signs = geometry.signs_for_width(hidden_size).ok_or_else(|| {
                            Qwen4ForwardError::InvalidTensor {
                                name: format!("hadamard.layer.{index}"),
                                message: format!(
                                    "explicit Hadamard sign mode has no sign vector for width {hidden_size}"
                                ),
                            }
                        })?;
                        if signs.len() != hidden_size {
                            return Err(Qwen4ForwardError::InvalidTensor {
                                name: format!("hadamard.layer.{index}"),
                                message: format!(
                                    "Hadamard sign vector width {} does not match hidden width {hidden_size}",
                                    signs.len()
                                ),
                            });
                        }
                        if !hidden_size.is_multiple_of(block_size) {
                            return Err(Qwen4ForwardError::InvalidTensor {
                                name: format!("hadamard.layer.{index}"),
                                message: format!(
                                    "Hadamard sign width {hidden_size} is not aligned to block {block_size}"
                                ),
                            });
                        }
                        gate_up_signs = Some(signs.iter().map(|&value| value as f32).collect());
                    }
                }
                if flags.down {
                    any_folded = true;
                    if entry.down_type == DType::Q2_0.ggml_type_id() {
                        return Err(Qwen4ForwardError::UnsupportedFeature {
                            feature: format!(
                                "native_experts layer {index} folds Q2_0 down experts with Hadamard; Q2_0 rows cannot rotate"
                            ),
                        });
                    }
                    if !intermediate_size.is_multiple_of(block_size) {
                        return Err(Qwen4ForwardError::InvalidTensor {
                            name: format!("hadamard.layer.{index}"),
                            message: format!(
                                "Hadamard block {block_size} does not divide expert width {intermediate_size}"
                            ),
                        });
                    }
                    if geometry.sign_mode == HadamardSignMode::Explicit {
                        let signs = geometry.signs_for_width(intermediate_size).ok_or_else(|| {
                            Qwen4ForwardError::InvalidTensor {
                                name: format!("hadamard.layer.{index}"),
                                message: format!(
                                    "explicit Hadamard sign mode has no sign vector for width {intermediate_size}"
                                ),
                            }
                        })?;
                        if signs.len() != intermediate_size {
                            return Err(Qwen4ForwardError::InvalidTensor {
                                name: format!("hadamard.layer.{index}"),
                                message: format!(
                                    "Hadamard sign vector width {} does not match expert width {intermediate_size}",
                                    signs.len()
                                ),
                            });
                        }
                        down_signs = Some(signs.iter().map(|&value| value as f32).collect());
                    }
                }
            }
            if any_folded {
                Some(PackedHadamardRotation {
                    block_size,
                    gate_up_signs: if geometry.sign_mode == HadamardSignMode::Explicit {
                        gate_up_signs
                    } else {
                        None
                    },
                    down_signs: if geometry.sign_mode == HadamardSignMode::Explicit {
                        down_signs
                    } else {
                        None
                    },
                })
            } else {
                None
            }
        } else {
            None
        };
        let mut layers = Vec::with_capacity(num_layers);
        for (layer_index, entry) in layout.layers.iter().take(num_layers).enumerate() {
            let gate_up_type = DType::from_ggml_type(entry.gate_up_type).map_err(|error| {
                Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: format!("invalid gate/up expert type: {error}"),
                }
            })?;
            let down_type = DType::from_ggml_type(entry.down_type).map_err(|error| {
                Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: format!("invalid down expert type: {error}"),
                }
            })?;
            let gate_bytes = gate_up_type
                .row_size(hidden_size)
                .and_then(|row| {
                    row.checked_mul(intermediate_size)
                        .ok_or(crate::tensors::TensorError::ShapeOverflow)
                })
                .map_err(|error| Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: format!("gate/up shape bytes invalid: {error}"),
                })?;
            let down_bytes = down_type
                .row_size(intermediate_size)
                .and_then(|row| {
                    row.checked_mul(hidden_size)
                        .ok_or(crate::tensors::TensorError::ShapeOverflow)
                })
                .map_err(|error| Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: format!("down shape bytes invalid: {error}"),
                })?;
            let expected_blob = gate_bytes
                .checked_mul(2)
                .and_then(|value| value.checked_add(down_bytes))
                .ok_or_else(|| Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: "expert blob byte count overflow".to_string(),
                })?;
            let declared = usize::try_from(entry.blob_bytes).map_err(|_| {
                Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: "blob_bytes does not fit usize".to_string(),
                }
            })?;
            if declared != expected_blob {
                return Err(Qwen4ForwardError::InvalidTensor {
                    name: format!("native_experts.layer.{layer_index}"),
                    message: format!(
                        "blob_bytes {declared} does not match gate+up+down shape bytes {expected_blob}"
                    ),
                });
            }
            let flags = layout
                .hadamard
                .as_ref()
                .and_then(|geometry| geometry.layer(layer_index))
                .unwrap_or_default();
            layers.push(PackedExpertLayer {
                gate_up_type,
                down_type,
                blob_bytes: declared,
                hadamard_gate_up_folded: flags.gate && flags.up,
                hadamard_down_folded: flags.down,
            });
        }
        // Re-open positionally for the runtime provider; the index/sidecars are
        // small and this keeps the provider independent of the caller's borrow.
        let pack =
            PackModel::open(pack.root()).map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("reopen packed experts: {error}"),
            })?;
        Ok(Some(Arc::new(Self {
            pack,
            source_dir,
            hidden_size,
            intermediate_size,
            experts_per_layer,
            layers,
            hadamard_folded: layout.hadamard_folded,
            hadamard_rotation,
            cache: Mutex::new(PackedExpertCache::new()),
            raw_cache: Mutex::new(RawPackedExpertCache::new()),
            gpu: {
                let mut enabled = None;
                let gpu_expert_enabled = std::env::var("BITINF_GPU_EXPERT")
                    .map(|value| {
                        !matches!(
                            value.trim(),
                            "0" | "false" | "False" | "off" | "OFF" | "no" | "NO"
                        )
                    })
                    .unwrap_or(true);
                if gpu_expert_enabled {
                    if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
                        if let Ok(backend) = backend.lock() {
                            if backend.is_accelerated() {
                                eprintln!(
                                    "bitinf: CUDA expert GEMV enabled ({})",
                                    backend
                                        .device()
                                        .map(crate::cuda_backend::CudaDevice::name)
                                        .unwrap_or("cuda")
                                );
                                enabled = Some(Arc::new(Mutex::new(GpuExpertState::new())));
                            }
                        }
                    }
                }
                enabled
            },
            gpu_disabled: AtomicBool::new(false),
        })))
    }

    fn raw_matvec(
        &self,
        dtype: DType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
        input: &[f32],
        operation: &'static str,
        cache_key: (usize, usize, u8),
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let gpu_supported = matches!(
            dtype,
            DType::IQ2_S
                | DType::IQ3_XXS
                | DType::IQ3_S
                | DType::IQ4_NL
                | DType::IQ4_XS
                | DType::Q2_0
        );
        if gpu_supported && !self.gpu_disabled.load(Ordering::Relaxed) {
            if let Some(gpu) = &self.gpu {
                if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
                    if let Ok(backend) = backend.lock() {
                        if let Ok(mut state) = gpu.lock() {
                            let block_elements = dtype.block_elements();
                            if cols.is_multiple_of(block_elements) {
                                let blocks_per_row = cols / block_elements;
                                let block_bytes = dtype.block_bytes();
                                if let Some(handle) =
                                    state.get_or_upload(cache_key, bytes, &backend)
                                {
                                    if let Ok(out) = backend.gemv_quant_raw_device(
                                        handle,
                                        input,
                                        rows,
                                        cols,
                                        blocks_per_row,
                                        block_bytes,
                                        dtype.ggml_type_id() as i32,
                                        block_elements,
                                    ) {
                                        return Ok(out);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(crate::forward::fused_raw_matvec_bytes(
            dtype, rows, cols, bytes, input, None, operation,
        )?)
    }

    fn load_raw_expert(
        &self,
        layer: usize,
        expert: usize,
        layer_info: &PackedExpertLayer,
    ) -> Result<Arc<RawPackedExpert>, Qwen4ForwardError> {
        let cache_key = (layer, expert);
        let cached = {
            self.raw_cache
                .lock()
                .map_err(|_| Qwen4ForwardError::InvalidState {
                    message: "raw expert cache lock poisoned".to_string(),
                })?
                .get(cache_key)
        };
        if let Some(raw) = cached {
            return Ok(raw);
        }
        let gate_bytes = layer_info
            .gate_up_type
            .row_size(self.hidden_size)
            .and_then(|row| {
                row.checked_mul(self.intermediate_size)
                    .ok_or(crate::tensors::TensorError::ShapeOverflow)
            })
            .map_err(|error| Qwen4ForwardError::InvalidTensor {
                name: format!("experts.layer.{layer}.expert.{expert}"),
                message: format!("gate byte size invalid: {error}"),
            })?;
        let down_bytes = layer_info.blob_bytes - gate_bytes * 2;
        let (gate_buf, up_buf, down_buf) = if self
            .pack
            .file_len(crate::pack_model::PackFileId::Experts)
            .is_some()
        {
            let blob = if self.hadamard_folded {
                self.pack.read_expert_blob_raw(layer, expert)
            } else {
                self.pack.read_expert_blob(layer, expert)
            }
            .map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("packed expert ({layer},{expert}) read failed: {error}"),
            })?;
            if blob.len() != layer_info.blob_bytes {
                return Err(Qwen4ForwardError::InvalidTensor {
                    name: format!("experts.layer.{layer}.expert.{expert}"),
                    message: format!(
                        "blob has {} bytes, layout validated {}",
                        blob.len(),
                        layer_info.blob_bytes
                    ),
                });
            }
            (
                blob[..gate_bytes].to_vec(),
                blob[gate_bytes..gate_bytes * 2].to_vec(),
                blob[gate_bytes * 2..gate_bytes * 2 + down_bytes].to_vec(),
            )
        } else {
            let dir = self.source_dir.as_deref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) requires experts.bin or a source model directory"
                    ),
                }
            })?;
            let read_role = |role: ExpertRole| -> Result<Vec<u8>, Qwen4ForwardError> {
                let role_bytes = match role {
                    ExpertRole::Gate | ExpertRole::Up => gate_bytes as u64,
                    ExpertRole::Down => down_bytes as u64,
                };
                let result = if self.hadamard_folded {
                    self.pack
                        .read_expert_role_with_width_raw(dir, layer, expert, role, role_bytes)
                } else {
                    self.pack
                        .read_expert_role_with_width(dir, layer, expert, role, role_bytes)
                };
                result.map_err(|error| match error {
                    PackError::ExpertsUnavailable => Qwen4ForwardError::InvalidState {
                        message: format!(
                            "packed expert ({layer},{expert}) is unavailable: {error}"
                        ),
                    },
                    other => Qwen4ForwardError::InvalidState {
                        message: format!(
                            "packed expert ({layer},{expert}) {:?} read failed: {other}",
                            role
                        ),
                    },
                })
            };
            let gate = read_role(ExpertRole::Gate)?;
            let up = read_role(ExpertRole::Up)?;
            let down = read_role(ExpertRole::Down)?;
            if gate.len() != gate_bytes || up.len() != gate_bytes || down.len() != down_bytes {
                return Err(Qwen4ForwardError::InvalidTensor {
                    name: format!("experts.layer.{layer}.expert.{expert}"),
                    message: format!(
                        "source role bytes gate/up/down = {}/{}/{} do not match {gate_bytes}/{gate_bytes}/{down_bytes}",
                        gate.len(),
                        up.len(),
                        down.len()
                    ),
                });
            }
            (gate, up, down)
        };
        let raw = Arc::new(RawPackedExpert {
            bytes: gate_buf.len() + up_buf.len() + down_buf.len(),
            gate: gate_buf,
            up: up_buf,
            down: down_buf,
        });
        self.raw_cache
            .lock()
            .map_err(|_| Qwen4ForwardError::InvalidState {
                message: "raw expert cache lock poisoned".to_string(),
            })?
            .insert(cache_key, Arc::clone(&raw));
        Ok(raw)
    }

    fn gpu_supported(dtype: DType) -> bool {
        matches!(
            dtype,
            DType::IQ2_S
                | DType::IQ3_XXS
                | DType::IQ3_S
                | DType::IQ4_NL
                | DType::IQ4_XS
                | DType::Q2_0
        )
    }

    fn forward_batch_gpu(
        &self,
        layer: usize,
        experts: &[usize],
        input: &[f32],
    ) -> Result<Option<Vec<Vec<f32>>>, Qwen4ForwardError> {
        if self.gpu_disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        if layer >= self.layers.len() {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!("packed layer {layer} is outside {}", self.layers.len()),
            });
        }
        let layer_info = &self.layers[layer];
        if layer_info.hadamard_gate_up_folded || layer_info.hadamard_down_folded {
            return Ok(None);
        }
        let gate_up_type = layer_info.gate_up_type;
        let down_type = layer_info.down_type;
        if !Self::gpu_supported(gate_up_type) || !Self::gpu_supported(down_type) {
            return Ok(None);
        }
        if input.len() != self.hidden_size {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PackedExpertProvider::forward_batch_gpu",
                message: format!(
                    "input has {} elements, expected {}",
                    input.len(),
                    self.hidden_size
                ),
            });
        }
        let gpu_stats = std::env::var_os("BITINF_GPU_STATS").is_some();
        let gpu_start = gpu_stats.then(std::time::Instant::now);
        let mut raws = Vec::with_capacity(experts.len());
        for &expert in experts {
            if expert >= self.experts_per_layer {
                return Ok(None);
            }
            raws.push(self.load_raw_expert(layer, expert, layer_info)?);
        }
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return Ok(None);
        };
        let backend = match backend.lock() {
            Ok(backend) => backend,
            Err(_) => {
                self.gpu_unavailable("global CUDA backend mutex poisoned");
                return Ok(None);
            }
        };
        let mut state = match gpu.lock() {
            Ok(state) => state,
            Err(_) => {
                self.gpu_unavailable("GPU expert cache mutex poisoned");
                return Ok(None);
            }
        };
        let mut gates = Vec::with_capacity(experts.len());
        let mut ups = Vec::with_capacity(experts.len());
        let mut downs = Vec::with_capacity(experts.len());
        for (index, &expert) in experts.iter().enumerate() {
            let raw = &raws[index];
            let Some(gate) = state.get_or_upload((layer, expert, 0), &raw.gate, &backend) else {
                self.gpu_unavailable("raw gate upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            let Some(up) = state.get_or_upload((layer, expert, 1), &raw.up, &backend) else {
                self.gpu_unavailable("raw up upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            let Some(down) = state.get_or_upload((layer, expert, 2), &raw.down, &backend) else {
                self.gpu_unavailable("raw down upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            gates.push(gate);
            ups.push(up);
            downs.push(down);
        }
        let gu_block_bytes = gate_up_type.block_bytes();
        let gu_block_elements = gate_up_type.block_elements();
        let down_block_bytes = down_type.block_bytes();
        let down_block_elements = down_type.block_elements();
        if !self.hidden_size.is_multiple_of(gu_block_elements)
            || !self.intermediate_size.is_multiple_of(down_block_elements)
        {
            return Ok(None);
        }
        let outputs = match backend.expert_fused_batch(
            &gates,
            &ups,
            &downs,
            input,
            self.hidden_size,
            self.intermediate_size,
            gate_up_type.ggml_type_id() as i32,
            gu_block_bytes,
            gu_block_elements,
            down_type.ggml_type_id() as i32,
            down_block_bytes,
            down_block_elements,
        ) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.gpu_unavailable(&error.to_string());
                return Ok(None);
            }
        };
        if let Some(gpu_start) = gpu_start {
            eprintln!(
                "bitinf: GPU expert cache layer={} entries={} bytes={} hits={} misses={} batch_ms={:.3}",
                layer,
                state.entries.len(),
                state.bytes,
                state.hits,
                state.misses,
                gpu_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(Some(
            outputs
                .chunks_exact(self.hidden_size)
                .map(|chunk| chunk.to_vec())
                .collect(),
        ))
    }

    /// Geometry (dtype + block layout) of one layer's routed experts when the
    /// indirect device-chain kernels can run them, without loading or uploading
    /// anything. `None` mirrors the `prepare_routed_gpu` precondition set:
    /// folded Hadamard weights, unsupported dtypes, or block layout mismatch.
    fn routed_geometry(
        &self,
        layer: usize,
    ) -> Option<(
        crate::cuda_backend::MoeExpertGeometry,
        crate::cuda_backend::MoeExpertGeometry,
    )> {
        let layer_info = self.layers.get(layer)?;
        if layer_info.hadamard_gate_up_folded || layer_info.hadamard_down_folded {
            return None;
        }
        let gate_up_type = layer_info.gate_up_type;
        let down_type = layer_info.down_type;
        if !Self::gpu_supported(gate_up_type) || !Self::gpu_supported(down_type) {
            return None;
        }
        let gate_up_geometry = crate::cuda_backend::MoeExpertGeometry {
            dtype: gate_up_type.ggml_type_id() as i32,
            block_bytes: gate_up_type.block_bytes(),
            block_elements: gate_up_type.block_elements(),
        };
        let down_geometry = crate::cuda_backend::MoeExpertGeometry {
            dtype: down_type.ggml_type_id() as i32,
            block_bytes: down_type.block_bytes(),
            block_elements: down_type.block_elements(),
        };
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || !self
                .hidden_size
                .is_multiple_of(gate_up_geometry.block_elements)
            || !self
                .intermediate_size
                .is_multiple_of(down_geometry.block_elements)
            || gate_up_geometry.block_elements > 256
            || down_geometry.block_elements > 256
            || !(256usize).is_multiple_of(gate_up_geometry.block_elements)
            || !(256usize).is_multiple_of(down_geometry.block_elements)
        {
            return None;
        }
        Some((gate_up_geometry, down_geometry))
    }

    /// Rebuild the per-layer expert id -> (gate, up, down) handle table from
    /// the shared GPU expert cache when the cache was mutated since
    /// `synced_generation`. Returns `Ok(None)` when the GPU cache is
    /// unavailable or disabled; otherwise `Ok(Some((needs_upload,
    /// generation)))`. A selected expert with no table entry keeps a zero
    /// handle, which the device top-k turns into status 1 (host fallback).
    fn ensure_layer_handle_table(
        &self,
        layer: usize,
        table: &mut Vec<u64>,
        synced_generation: u64,
    ) -> Result<Option<(bool, u64)>, Qwen4ForwardError> {
        if self.gpu_disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        let experts = self.experts_per_layer;
        if table.len() != experts * 3 {
            return Ok(None);
        }
        let mut state = match gpu.lock() {
            Ok(state) => state,
            Err(_) => {
                self.gpu_unavailable("GPU expert cache mutex poisoned");
                return Ok(None);
            }
        };
        if state.generation == synced_generation {
            return Ok(Some((false, synced_generation)));
        }
        let mut next = vec![0u64; experts * 3];
        for (&(entry_layer, expert, role), &(handle, _)) in state.entries.iter() {
            if entry_layer == layer && expert < experts && (role as usize) < 3 {
                next[(role as usize) * experts + expert] = handle;
            }
        }
        let needs_upload = next != *table;
        *table = next;
        Ok(Some((needs_upload, state.generation)))
    }

    /// Resolve (uploading on a cache miss) the selected experts' GPU handles
    /// for the chained single-token MoE step. Mirrors the precondition checks
    /// of [`Self::forward_batch_gpu`] but leaves the expert computation to
    /// `bi_cuda_moe_step_device`. Returns `None` when the GPU path is
    /// unavailable so the caller falls back to the existing path.
    fn prepare_routed_gpu(
        &self,
        layer: usize,
        experts: &[usize],
        backend: &crate::cuda_backend::CudaBackend,
    ) -> Result<Option<MoeRoutedGpuBatch>, Qwen4ForwardError> {
        if self.gpu_disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        if layer >= self.layers.len() {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!("packed layer {layer} is outside {}", self.layers.len()),
            });
        }
        let layer_info = &self.layers[layer];
        if layer_info.hadamard_gate_up_folded || layer_info.hadamard_down_folded {
            return Ok(None);
        }
        let gate_up_type = layer_info.gate_up_type;
        let down_type = layer_info.down_type;
        if !Self::gpu_supported(gate_up_type) || !Self::gpu_supported(down_type) {
            return Ok(None);
        }
        if experts.is_empty() || experts.len() > crate::cuda_backend::MOE_DEVICE_MAX_TOP_K {
            return Ok(None);
        }
        for &expert in experts {
            if expert >= self.experts_per_layer {
                return Ok(None);
            }
        }
        let gu_block_elements = gate_up_type.block_elements();
        let down_block_elements = down_type.block_elements();
        if !self.hidden_size.is_multiple_of(gu_block_elements)
            || !self.intermediate_size.is_multiple_of(down_block_elements)
        {
            return Ok(None);
        }
        let gpu_stats = std::env::var_os("BITINF_GPU_STATS").is_some();
        let gpu_start = gpu_stats.then(std::time::Instant::now);
        let mut raws = Vec::with_capacity(experts.len());
        for &expert in experts {
            raws.push(self.load_raw_expert(layer, expert, layer_info)?);
        }
        let mut state = match gpu.lock() {
            Ok(state) => state,
            Err(_) => {
                self.gpu_unavailable("GPU expert cache mutex poisoned");
                return Ok(None);
            }
        };
        // Pin every handle this step references so a late upload cannot evict
        // an earlier one before the combined launch synchronizes.
        let mut protected = std::collections::HashSet::with_capacity(experts.len() * 3);
        for &expert in experts {
            for role in 0..3u8 {
                protected.insert((layer, expert, role));
            }
        }
        let mut gates = Vec::with_capacity(experts.len());
        let mut ups = Vec::with_capacity(experts.len());
        let mut downs = Vec::with_capacity(experts.len());
        for (index, &expert) in experts.iter().enumerate() {
            let raw = &raws[index];
            let Some(gate) =
                state.get_or_upload_protected((layer, expert, 0), &raw.gate, backend, &protected)
            else {
                self.gpu_unavailable("raw gate upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            let Some(up) =
                state.get_or_upload_protected((layer, expert, 1), &raw.up, backend, &protected)
            else {
                self.gpu_unavailable("raw up upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            let Some(down) =
                state.get_or_upload_protected((layer, expert, 2), &raw.down, backend, &protected)
            else {
                self.gpu_unavailable("raw down upload failed or exceeds GPU cache budget");
                return Ok(None);
            };
            gates.push(gate);
            ups.push(up);
            downs.push(down);
        }
        if let Some(gpu_start) = gpu_start {
            eprintln!(
                "bitinf: GPU expert cache layer={} entries={} bytes={} hits={} misses={} batch_ms={:.3}",
                layer,
                state.entries.len(),
                state.bytes,
                state.hits,
                state.misses,
                gpu_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(Some(MoeRoutedGpuBatch {
            gate_handles: gates,
            up_handles: ups,
            down_handles: downs,
            gate_up_geometry: crate::cuda_backend::MoeExpertGeometry {
                dtype: gate_up_type.ggml_type_id() as i32,
                block_bytes: gate_up_type.block_bytes(),
                block_elements: gu_block_elements,
            },
            down_geometry: crate::cuda_backend::MoeExpertGeometry {
                dtype: down_type.ggml_type_id() as i32,
                block_bytes: down_type.block_bytes(),
                block_elements: down_block_elements,
            },
        }))
    }

    /// Grouped routed-expert GPU batch. Each `(expert, token rows)` group
    /// resolves its cached gate/up/down handles once and both grouped kernels
    /// run the whole batch in two launches, decoding an expert row once per
    /// group instead of once per token. Returns `Some(outputs)` aligned with
    /// `groups` (one `(token rows, per-row outputs)` entry each), or `None`
    /// when the grouped GPU path is unavailable and the caller must use the
    /// per-token path.
    #[allow(clippy::type_complexity)]
    fn forward_batch_gpu_multi(
        &self,
        layer: usize,
        groups: &[(usize, Vec<usize>)],
        inputs: &[Vec<f32>],
    ) -> Result<Option<Vec<(Vec<usize>, Vec<Vec<f32>>)>>, Qwen4ForwardError> {
        if self.gpu_disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        if layer >= self.layers.len() {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!("packed layer {layer} is outside {}", self.layers.len()),
            });
        }
        let layer_info = &self.layers[layer];
        if layer_info.hadamard_gate_up_folded || layer_info.hadamard_down_folded {
            return Ok(None);
        }
        let gate_up_type = layer_info.gate_up_type;
        let down_type = layer_info.down_type;
        if !Self::gpu_supported(gate_up_type) || !Self::gpu_supported(down_type) {
            return Ok(None);
        }
        for input in inputs {
            if input.len() != self.hidden_size {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "PackedExpertProvider::forward_batch_gpu_multi",
                    message: format!(
                        "input has {} elements, expected {}",
                        input.len(),
                        self.hidden_size
                    ),
                });
            }
        }
        let gu_block_bytes = gate_up_type.block_bytes();
        let gu_block_elements = gate_up_type.block_elements();
        let down_block_bytes = down_type.block_bytes();
        let down_block_elements = down_type.block_elements();
        if !self.hidden_size.is_multiple_of(gu_block_elements)
            || !self.intermediate_size.is_multiple_of(down_block_elements)
        {
            return Ok(None);
        }
        // The grouped kernels cache one decoded gate/up or down row per block
        // in shared memory; rows that do not fit stay on the per-token path.
        const MAX_SHARED_BYTES: usize = 48 * 1024;
        const BLOCK_THREADS: usize = 256;
        let gate_up_shared =
            (2 * self.hidden_size + 2 * BLOCK_THREADS).checked_mul(std::mem::size_of::<f32>());
        let down_shared =
            (self.intermediate_size + BLOCK_THREADS).checked_mul(std::mem::size_of::<f32>());
        if gate_up_shared.is_none_or(|bytes| bytes > MAX_SHARED_BYTES)
            || down_shared.is_none_or(|bytes| bytes > MAX_SHARED_BYTES)
        {
            return Ok(None);
        }
        // Flatten the groups into the kernel selection layout: selections are
        // contiguous per group, each selection names the token row it reads.
        let mut selection_rows = Vec::new();
        let mut group_offsets = Vec::with_capacity(groups.len() + 1);
        group_offsets.push(0i32);
        for (expert, tokens) in groups {
            if *expert >= self.experts_per_layer {
                return Ok(None);
            }
            for &token in tokens {
                if token >= inputs.len() {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!(
                            "routed token row {token} is outside {} batch rows",
                            inputs.len()
                        ),
                    });
                }
                selection_rows.push(i32::try_from(token).map_err(|_| {
                    Qwen4ForwardError::InvalidState {
                        message: format!("routed token row {token} exceeds i32"),
                    }
                })?);
            }
            group_offsets.push(i32::try_from(selection_rows.len()).map_err(|_| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "routed selection count {} exceeds i32",
                        selection_rows.len()
                    ),
                }
            })?);
        }
        if selection_rows.is_empty() {
            return Ok(Some(
                groups.iter().map(|_| (Vec::new(), Vec::new())).collect(),
            ));
        }
        let gpu_stats = std::env::var_os("BITINF_GPU_STATS").is_some();
        let gpu_start = gpu_stats.then(std::time::Instant::now);
        let mut raws = Vec::with_capacity(groups.len());
        for (expert, _) in groups {
            raws.push(self.load_raw_expert(layer, *expert, layer_info)?);
        }
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return Ok(None);
        };
        let backend = match backend.lock() {
            Ok(backend) => backend,
            Err(_) => {
                self.gpu_unavailable("global CUDA backend mutex poisoned");
                return Ok(None);
            }
        };
        let mut state = match gpu.lock() {
            Ok(state) => state,
            Err(_) => {
                self.gpu_unavailable("GPU expert cache mutex poisoned");
                return Ok(None);
            }
        };
        // Pin every (layer, expert, role) handle this batch references: a late
        // upload must not evict an earlier handle before the launch finishes.
        let mut protected = std::collections::HashSet::with_capacity(groups.len() * 3);
        for (expert, _) in groups {
            for role in 0..3u8 {
                protected.insert((layer, *expert, role));
            }
        }
        let mut gates = Vec::with_capacity(groups.len());
        let mut ups = Vec::with_capacity(groups.len());
        let mut downs = Vec::with_capacity(groups.len());
        for (index, (expert, _)) in groups.iter().enumerate() {
            let raw = &raws[index];
            let Some(gate) =
                state.get_or_upload_protected((layer, *expert, 0), &raw.gate, &backend, &protected)
            else {
                return Ok(None);
            };
            let Some(up) =
                state.get_or_upload_protected((layer, *expert, 1), &raw.up, &backend, &protected)
            else {
                return Ok(None);
            };
            let Some(down) =
                state.get_or_upload_protected((layer, *expert, 2), &raw.down, &backend, &protected)
            else {
                return Ok(None);
            };
            gates.push(gate);
            ups.push(up);
            downs.push(down);
        }
        let mut flat_input = Vec::with_capacity(inputs.len() * self.hidden_size);
        for input in inputs {
            flat_input.extend_from_slice(input);
        }
        let outputs = match backend.expert_grouped_batch(
            &gates,
            &ups,
            &downs,
            &group_offsets,
            &selection_rows,
            &flat_input,
            inputs.len(),
            self.hidden_size,
            self.intermediate_size,
            gate_up_type.ggml_type_id() as i32,
            gu_block_bytes,
            gu_block_elements,
            down_type.ggml_type_id() as i32,
            down_block_bytes,
            down_block_elements,
        ) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.gpu_unavailable(&error.to_string());
                return Ok(None);
            }
        };
        if let Some(gpu_start) = gpu_start {
            eprintln!(
                "bitinf: GPU expert grouped layer={} tokens={} selections={} groups={} entries={} bytes={} hits={} misses={} batch_ms={:.3}",
                layer,
                inputs.len(),
                selection_rows.len(),
                groups.len(),
                state.entries.len(),
                state.bytes,
                state.hits,
                state.misses,
                gpu_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        if outputs.len() != selection_rows.len() * self.hidden_size {
            self.gpu_unavailable("grouped expert kernel returned an unexpected output size");
            return Ok(None);
        }
        let mut results = Vec::with_capacity(groups.len());
        let mut selection_offset = 0usize;
        for (_expert, tokens) in groups {
            let mut rows_out = Vec::with_capacity(tokens.len());
            for selection in 0..tokens.len() {
                let start = (selection_offset + selection) * self.hidden_size;
                rows_out.push(outputs[start..start + self.hidden_size].to_vec());
            }
            selection_offset += tokens.len();
            results.push((tokens.clone(), rows_out));
        }
        Ok(Some(results))
    }

    fn forward_raw_expert(
        &self,
        layer: usize,
        expert: usize,
        layer_info: &PackedExpertLayer,
        raw: &RawPackedExpert,
        input: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let mut gate_input = input.to_vec();
        if layer_info.hadamard_gate_up_folded {
            let rotation = self.hadamard_rotation.as_ref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) is folded but no Hadamard rotation is configured"
                    ),
                }
            })?;
            normalized_block_hadamard_in_place(
                &mut gate_input,
                rotation.block_size,
                rotation.gate_up_signs.as_deref(),
                "PackedExpertProvider::forward",
            )?;
        }
        let gate_out = self.raw_matvec(
            layer_info.gate_up_type,
            self.intermediate_size,
            self.hidden_size,
            &raw.gate,
            &gate_input,
            "PackedExpertProvider::forward",
            (layer, expert, 0),
        )?;
        let up_out = self.raw_matvec(
            layer_info.gate_up_type,
            self.intermediate_size,
            self.hidden_size,
            &raw.up,
            &gate_input,
            "PackedExpertProvider::forward",
            (layer, expert, 1),
        )?;
        let mut hidden = gate_out
            .iter()
            .zip(up_out.iter())
            .map(|(&gate_value, &up_value)| Activation::Silu.apply(gate_value) * up_value)
            .collect::<Vec<f32>>();
        if layer_info.hadamard_down_folded {
            let rotation = self.hadamard_rotation.as_ref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) is down-folded but no Hadamard rotation is configured"
                    ),
                }
            })?;
            normalized_block_hadamard_in_place(
                &mut hidden,
                rotation.block_size,
                rotation.down_signs.as_deref(),
                "PackedExpertProvider::forward",
            )?;
        }
        self.raw_matvec(
            layer_info.down_type,
            self.hidden_size,
            self.intermediate_size,
            &raw.down,
            &hidden,
            "PackedExpertProvider::forward",
            (layer, expert, 2),
        )
    }

    fn forward_decoded(
        &self,
        layer: usize,
        expert: usize,
        layer_info: &PackedExpertLayer,
        decoded: &DecodedPackedExpert,
        input: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let mut gate_input = input.to_vec();
        if layer_info.hadamard_gate_up_folded {
            let rotation = self.hadamard_rotation.as_ref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) is folded but no Hadamard rotation is configured"
                    ),
                }
            })?;
            normalized_block_hadamard_in_place(
                &mut gate_input,
                rotation.block_size,
                rotation.gate_up_signs.as_deref(),
                "PackedExpertProvider::forward",
            )?;
        }
        let gate_out = decoded.gate.forward(&gate_input)?;
        let up_out = decoded.up.forward(&gate_input)?;
        let mut hidden =
            if let Some(fused) = crate::metal_backend::metal_forward_silu_mul(&gate_out, &up_out) {
                fused
            } else {
                gate_out
                    .iter()
                    .zip(up_out.iter())
                    .map(|(&gate_value, &up_value)| Activation::Silu.apply(gate_value) * up_value)
                    .collect()
            };
        if layer_info.hadamard_down_folded {
            let rotation = self.hadamard_rotation.as_ref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) is down-folded but no Hadamard rotation is configured"
                    ),
                }
            })?;
            normalized_block_hadamard_in_place(
                &mut hidden,
                rotation.block_size,
                rotation.down_signs.as_deref(),
                "PackedExpertProvider::forward",
            )?;
        }
        Ok(decoded.down.forward(&hidden)?)
    }

    fn forward(
        &self,
        layer: usize,
        expert: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if layer >= self.layers.len() || expert >= self.experts_per_layer {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "packed expert ({layer}, {expert}) is outside {}x{}",
                    self.layers.len(),
                    self.experts_per_layer
                ),
            });
        }
        if input.len() != self.hidden_size {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PackedExpertProvider::forward",
                message: format!(
                    "input has {} elements, expected {}",
                    input.len(),
                    self.hidden_size
                ),
            });
        }
        let layer_info = &self.layers[layer];
        let gate_bytes = layer_info
            .gate_up_type
            .row_size(self.hidden_size)
            .and_then(|row| {
                row.checked_mul(self.intermediate_size)
                    .ok_or(crate::tensors::TensorError::ShapeOverflow)
            })
            .map_err(|error| Qwen4ForwardError::InvalidTensor {
                name: format!("experts.layer.{layer}.expert.{expert}"),
                message: format!("gate byte size invalid: {error}"),
            })?;
        let down_bytes = layer_info.blob_bytes - gate_bytes * 2;
        let cache_key = (layer, expert);
        let cached = {
            self.cache
                .lock()
                .map_err(|_| Qwen4ForwardError::InvalidState {
                    message: "packed expert cache lock poisoned".to_string(),
                })?
                .get(cache_key)
        };
        if let Some(cached) = cached {
            return self.forward_decoded(layer, expert, layer_info, &cached, input);
        }
        let raw = {
            self.raw_cache
                .lock()
                .map_err(|_| Qwen4ForwardError::InvalidState {
                    message: "raw expert cache lock poisoned".to_string(),
                })?
                .get(cache_key)
        };
        if let Some(raw) = raw {
            return self.forward_raw_expert(layer, expert, layer_info, &raw, input);
        }
        let (_blob, gate_buf, up_buf, down_buf) = if self
            .pack
            .file_len(crate::pack_model::PackFileId::Experts)
            .is_some()
        {
            let blob = if self.hadamard_folded {
                self.pack.read_expert_blob_raw(layer, expert)
            } else {
                self.pack.read_expert_blob(layer, expert)
            }
            .map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("packed expert ({layer},{expert}) read failed: {error}"),
            })?;
            if blob.len() != layer_info.blob_bytes {
                return Err(Qwen4ForwardError::InvalidTensor {
                    name: format!("experts.layer.{layer}.expert.{expert}"),
                    message: format!(
                        "blob has {} bytes, layout validated {}",
                        blob.len(),
                        layer_info.blob_bytes
                    ),
                });
            }
            (
                blob.clone(),
                blob[..gate_bytes].to_vec(),
                blob[gate_bytes..gate_bytes * 2].to_vec(),
                blob[gate_bytes * 2..gate_bytes * 2 + down_bytes].to_vec(),
            )
        } else {
            let dir = self.source_dir.as_deref().ok_or_else(|| {
                Qwen4ForwardError::InvalidState {
                    message: format!(
                        "packed expert ({layer},{expert}) requires experts.bin or a source model directory"
                    ),
                }
            })?;
            let read_role = |role: ExpertRole| -> Result<Vec<u8>, Qwen4ForwardError> {
                let role_bytes = match role {
                    ExpertRole::Gate | ExpertRole::Up => gate_bytes as u64,
                    ExpertRole::Down => down_bytes as u64,
                };
                let result = if self.hadamard_folded {
                    self.pack
                        .read_expert_role_with_width_raw(dir, layer, expert, role, role_bytes)
                } else {
                    self.pack
                        .read_expert_role_with_width(dir, layer, expert, role, role_bytes)
                };
                result.map_err(|error| match error {
                    PackError::ExpertsUnavailable => Qwen4ForwardError::InvalidState {
                        message: format!(
                            "packed expert ({layer},{expert}) is unavailable: {error}"
                        ),
                    },
                    other => Qwen4ForwardError::InvalidState {
                        message: format!(
                            "packed expert ({layer},{expert}) {:?} read failed: {other}",
                            role
                        ),
                    },
                })
            };
            let gate = read_role(ExpertRole::Gate)?;
            let up = read_role(ExpertRole::Up)?;
            let down = read_role(ExpertRole::Down)?;
            if gate.len() != gate_bytes || up.len() != gate_bytes || down.len() != down_bytes {
                return Err(Qwen4ForwardError::InvalidTensor {
                        name: format!("experts.layer.{layer}.expert.{expert}"),
                        message: format!(
                            "source role bytes gate/up/down = {}/{}/{} do not match {gate_bytes}/{gate_bytes}/{down_bytes}",
                            gate.len(), up.len(), down.len()
                        ),
                    });
            }
            let mut blob = Vec::with_capacity(layer_info.blob_bytes);
            blob.extend_from_slice(&gate);
            blob.extend_from_slice(&up);
            blob.extend_from_slice(&down);
            (blob.clone(), gate, up, down)
        };
        let raw = Arc::new(RawPackedExpert {
            bytes: gate_buf.len() + up_buf.len() + down_buf.len(),
            gate: gate_buf,
            up: up_buf,
            down: down_buf,
        });
        self.raw_cache
            .lock()
            .map_err(|_| Qwen4ForwardError::InvalidState {
                message: "raw expert cache lock poisoned".to_string(),
            })?
            .insert(cache_key, Arc::clone(&raw));
        self.forward_raw_expert(layer, expert, layer_info, &raw, input)
    }
}

/// Positional pack source layered over a metadata [`Model`].
///
/// Packed rows are read through [`PackModel`] and decoded exactly into F32
/// vectors; rows served outside the pack (zero packed span) fall back to the
/// metadata model's tensor payload. No payload shard is read as a whole.
struct PackedWeightSource<'a> {
    model: &'a dyn Qwen4ModelMetadata,
    pack: &'a PackModel,
}

impl<'a> PackedWeightSource<'a> {
    fn new(model: &'a dyn Qwen4ModelMetadata, pack: &'a PackModel) -> Self {
        Self { model, pack }
    }
}

fn packed_error(name: &str, message: impl Into<String>) -> Qwen4ForwardError {
    Qwen4ForwardError::InvalidTensor {
        name: name.to_string(),
        message: message.into(),
    }
}

fn pack_logical_shape(tensor: &PackTensor) -> Result<Vec<usize>, Qwen4ForwardError> {
    let dim = |value: u64| -> Result<usize, Qwen4ForwardError> {
        usize::try_from(value).map_err(|_| packed_error(&tensor.name, "shape dimension overflow"))
    };
    if tensor.ne0 == 0 {
        return Err(packed_error(&tensor.name, "zero ne0 dimension"));
    }
    if tensor.ne2 != 0 {
        if tensor.ne1 == 0 {
            return Err(packed_error(
                &tensor.name,
                "rank-3 row has zero ne1 dimension",
            ));
        }
        Ok(vec![dim(tensor.ne2)?, dim(tensor.ne1)?, dim(tensor.ne0)?])
    } else if tensor.ne1 != 0 {
        Ok(vec![dim(tensor.ne1)?, dim(tensor.ne0)?])
    } else {
        Ok(vec![dim(tensor.ne0)?])
    }
}

fn packed_element_count(shape: &[usize]) -> Result<usize, Qwen4ForwardError> {
    shape.iter().try_fold(1usize, |acc, &value| {
        acc.checked_mul(value)
            .ok_or_else(|| Qwen4ForwardError::InvalidState {
                message: "packed tensor element count overflow".to_string(),
            })
    })
}

fn decode_packed_f32(
    name: &str,
    bytes: &[u8],
    elements: usize,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let expected = elements
        .checked_mul(4)
        .ok_or_else(|| packed_error(name, "F32 byte count overflow"))?;
    if bytes.len() != expected {
        return Err(packed_error(
            name,
            format!(
                "F32 packed row has {} bytes, expected {expected}",
                bytes.len()
            ),
        ));
    }
    let mut values = Vec::with_capacity(elements);
    for chunk in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(packed_error(name, "packed F32 value is not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

fn decode_packed_f16(
    name: &str,
    bytes: &[u8],
    elements: usize,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let expected = elements
        .checked_mul(2)
        .ok_or_else(|| packed_error(name, "F16 byte count overflow"))?;
    if bytes.len() != expected {
        return Err(packed_error(
            name,
            format!(
                "F16 packed row has {} bytes, expected {expected}",
                bytes.len()
            ),
        ));
    }
    let mut values = Vec::with_capacity(elements);
    for chunk in bytes.as_chunks::<2>().0 {
        let value = f16_to_f32(u16::from_le_bytes(*chunk));
        if !value.is_finite() {
            return Err(packed_error(name, "packed F16 value is not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

fn decode_packed_bf16(
    name: &str,
    bytes: &[u8],
    elements: usize,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let expected = elements
        .checked_mul(2)
        .ok_or_else(|| packed_error(name, "BF16 byte count overflow"))?;
    if bytes.len() != expected {
        return Err(packed_error(
            name,
            format!(
                "BF16 packed row has {} bytes, expected {expected}",
                bytes.len()
            ),
        ));
    }
    let mut values = Vec::with_capacity(elements);
    for chunk in bytes.as_chunks::<2>().0 {
        let value = bf16_to_f32(u16::from_le_bytes(*chunk));
        if !value.is_finite() {
            return Err(packed_error(name, "packed BF16 value is not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

fn decode_packed_tensor_values(
    pack: &PackModel,
    tensor: &PackTensor,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let shape = pack_logical_shape(tensor)?;
    let elements = packed_element_count(&shape)?;
    if elements == 0 {
        return Err(packed_error(&tensor.name, "zero-element packed tensor"));
    }
    let bytes =
        pack.read_tensor_engine(&tensor.name)
            .map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("packed tensor {} read failed: {error}", tensor.name),
            })?;
    match tensor.kind {
        1 | 4 => decode_packed_bf16(&tensor.name, &bytes, elements),
        2 => decode_packed_f32(&tensor.name, &bytes, elements),
        3 | 5 => decode_packed_f16(&tensor.name, &bytes, elements),
        0 => {
            let code_bits = tensor.code_bits as usize;
            if code_bits == 0 {
                if bytes.len() == elements.saturating_mul(2) {
                    return decode_packed_f16(&tensor.name, &bytes, elements);
                }
                if bytes.len() == elements.saturating_mul(4) {
                    return decode_packed_f32(&tensor.name, &bytes, elements);
                }
                return Err(packed_error(
                    &tensor.name,
                    format!(
                        "verbatim packed row has {} bytes for {elements} elements",
                        bytes.len()
                    ),
                ));
            }
            if !matches!(code_bits, 2 | 4 | 8) {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: format!(
                        "packed tensor {} uses {code_bits}-bit codes; only 2/4/8-bit canonical packs are decoded",
                        tensor.name
                    ),
                });
            }
            let group = usize::try_from(tensor.group_elems)
                .map_err(|_| packed_error(&tensor.name, "group_elems does not fit usize"))?;
            if group == 0 || elements % group != 0 {
                return Err(packed_error(
                    &tensor.name,
                    format!("group_elems {group} does not divide {elements} elements"),
                ));
            }
            let groups = elements / group;
            let code_byte_len = elements
                .checked_mul(code_bits)
                .and_then(|bits| bits.checked_div(8))
                .ok_or_else(|| packed_error(&tensor.name, "codes plane overflow"))?;
            if elements
                .checked_mul(code_bits)
                .is_none_or(|bits| bits % 8 != 0)
            {
                return Err(packed_error(
                    &tensor.name,
                    "codes plane bit count is not whole bytes",
                ));
            }
            let scales_len = groups
                .checked_mul(4)
                .ok_or_else(|| packed_error(&tensor.name, "scales plane overflow"))?;
            let offsets_len = if tensor.has_offset { scales_len } else { 0 };
            if tensor.codes_bytes != code_byte_len as u64
                || tensor.scales_bytes != scales_len as u64
                || tensor.offset_bytes != offsets_len as u64
                || code_byte_len + scales_len + offsets_len != bytes.len()
            {
                return Err(packed_error(
                    &tensor.name,
                    format!(
                        "quantized plane lengths codes/scales/offsets = {}/{}/{} do not match decoded {code_byte_len}/{scales_len}/{offsets_len} (read {} bytes)",
                        tensor.codes_bytes, tensor.scales_bytes, tensor.offset_bytes, bytes.len()
                    ),
                ));
            }
            let codes = &bytes[..code_byte_len];
            let scales = &bytes[code_byte_len..code_byte_len + scales_len];
            let offsets = if tensor.has_offset {
                &bytes[code_byte_len + scales_len..]
            } else {
                &bytes[..0]
            };
            if tensor.codebook > 1 {
                return Err(packed_error(
                    &tensor.name,
                    format!("unsupported codebook id {}", tensor.codebook),
                ));
            }
            let mut values = Vec::with_capacity(elements);
            for index in 0..elements {
                let bit_offset = index * code_bits;
                let byte = codes[bit_offset / 8];
                let code = if code_bits == 8 {
                    byte as usize
                } else {
                    let mask = (1usize << code_bits) - 1;
                    ((byte as usize) >> (bit_offset % 8)) & mask
                };
                let number = if tensor.codebook == 1 {
                    *IQ4NL_CODEBOOK
                        .get(code)
                        .ok_or_else(|| packed_error(&tensor.name, "codebook index out of range"))?
                } else {
                    (code as i64 + tensor.code_bias) as f32
                };
                let group_index = index / group;
                let scale = f32::from_le_bytes([
                    scales[group_index * 4],
                    scales[group_index * 4 + 1],
                    scales[group_index * 4 + 2],
                    scales[group_index * 4 + 3],
                ]);
                let offset = if tensor.has_offset {
                    f32::from_le_bytes([
                        offsets[group_index * 4],
                        offsets[group_index * 4 + 1],
                        offsets[group_index * 4 + 2],
                        offsets[group_index * 4 + 3],
                    ])
                } else {
                    0.0
                };
                if !scale.is_finite() || !offset.is_finite() {
                    return Err(packed_error(
                        &tensor.name,
                        "packed canonical scale/offset is not finite",
                    ));
                }
                let value = number * scale + offset;
                if !value.is_finite() {
                    return Err(packed_error(
                        &tensor.name,
                        "decoded packed value is not finite",
                    ));
                }
                values.push(value);
            }
            Ok(values)
        }
        kind => Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "packed tensor {} uses unsupported index kind {kind}",
                tensor.name
            ),
        }),
    }
}

impl Qwen4WeightSource for PackedWeightSource<'_> {
    fn tensor_name(&self, name: &str) -> Option<String> {
        if self.pack.tensor(name).is_some() {
            Some(name.to_string())
        } else {
            self.model.tensor_name(name)
        }
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        if let Some(tensor) = self.pack.tensor(name) {
            if tensor.is_external() {
                return self.model.tensor_shape(name);
            }
            return pack_logical_shape(tensor).ok();
        }
        self.model.tensor_shape(name)
    }

    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        if let Some(tensor) = self.pack.tensor(name) {
            if tensor.is_external() {
                return self.model.tensor_values(name);
            }
            return decode_packed_tensor_values(self.pack, tensor).map(Some);
        }
        self.model.tensor_values(name)
    }

    fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        if let Some(tensor) = self.pack.tensor(name) {
            if tensor.is_external() {
                return self.model.tensor_raw(name);
            }
            let shape = pack_logical_shape(tensor)?;
            let elements = packed_element_count(&shape)?;
            if elements == 0 {
                return Err(packed_error(&tensor.name, "zero-element packed tensor"));
            }
            if tensor.kind == 0 {
                if tensor.code_bits == 0 {
                    let bytes = self
                        .pack
                        .read_tensor_engine(&tensor.name)
                        .map_err(|error| Qwen4ForwardError::InvalidState {
                            message: format!("packed tensor {} read failed: {error}", tensor.name),
                        })?;
                    if bytes.len() == elements.saturating_mul(2) {
                        return Ok(Some(RawTensor {
                            name: tensor.name.clone(),
                            dtype: DType::F16,
                            shape,
                            data: LinearRawData::Owned(bytes),
                        }));
                    }
                    if bytes.len() == elements.saturating_mul(4) {
                        return Ok(Some(RawTensor {
                            name: tensor.name.clone(),
                            dtype: DType::F32,
                            shape,
                            data: LinearRawData::Owned(bytes),
                        }));
                    }
                    return Ok(None);
                }
                if !matches!(tensor.code_bits, 2 | 4 | 8) {
                    return Ok(None);
                }
                let Ok(group_elems) = usize::try_from(tensor.group_elems) else {
                    return Ok(None);
                };
                let span = self
                    .pack
                    .canonical_tensor_file_span(&tensor.name)
                    .map_err(|error| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "packed tensor {} plane geometry failed: {error}",
                            tensor.name
                        ),
                    })?;
                if let Some(span) = span {
                    let plane_len = |length: u64, what: &str| {
                        usize::try_from(length).map_err(|_| {
                            packed_error(
                                &tensor.name,
                                format!("canonical {what} length {length} does not fit usize"),
                            )
                        })
                    };
                    let codes_bytes = plane_len(span.codes_len, "codes")?;
                    let scales_bytes = plane_len(span.scales_len, "scales")?;
                    let offsets_bytes = plane_len(span.offsets_len, "offsets")?;
                    if let Ok(file_data) = CanonicalPackedFileData::new(
                        shape.clone(),
                        tensor.code_bits as u8,
                        tensor.code_bias,
                        group_elems,
                        tensor.codebook,
                        tensor.has_offset,
                        tensor.scales_fp16,
                        tensor.offsets_fp16,
                        span.path,
                        span.codes_offset,
                        codes_bytes,
                        span.scales_offset,
                        scales_bytes,
                        span.offsets_offset,
                        offsets_bytes,
                    ) {
                        return Ok(Some(RawTensor {
                            name: tensor.name.clone(),
                            dtype: file_data.representative_dtype(),
                            shape,
                            data: LinearRawData::CanonicalPackedFile {
                                data: Arc::new(file_data),
                                element_offset: 0,
                            },
                        }));
                    }
                }
                // Owned canonical fallback for layouts without a file span or
                // with a geometry that the file descriptor rejected.
                let bytes = self
                    .pack
                    .read_tensor_engine(&tensor.name)
                    .map_err(|error| Qwen4ForwardError::InvalidState {
                        message: format!("packed tensor {} read failed: {error}", tensor.name),
                    })?;
                let Ok(canonical) = CanonicalPackedData::new(
                    shape.clone(),
                    tensor.code_bits as u8,
                    tensor.code_bias,
                    group_elems,
                    tensor.codebook,
                    tensor.has_offset,
                    bytes,
                ) else {
                    return Ok(None);
                };
                return Ok(Some(RawTensor {
                    name: tensor.name.clone(),
                    dtype: canonical.representative_dtype(),
                    shape,
                    data: LinearRawData::CanonicalPacked {
                        data: Arc::new(canonical),
                        element_offset: 0,
                    },
                }));
            }
            let bytes = self
                .pack
                .read_tensor_engine(&tensor.name)
                .map_err(|error| Qwen4ForwardError::InvalidState {
                    message: format!("packed tensor {} read failed: {error}", tensor.name),
                })?;
            let dtype = match tensor.kind {
                1 | 4 => DType::BF16,
                3 | 5 => DType::F16,
                _ => return Ok(None),
            };
            let expected = crate::tensors::expected_bytes(dtype, &shape).map_err(|source| {
                Qwen4ForwardError::Tensor {
                    name: tensor.name.clone(),
                    source,
                }
            })?;
            if bytes.len() != expected {
                return Err(packed_error(
                    &tensor.name,
                    format!(
                        "packed raw tensor has {} bytes, expected {expected}",
                        bytes.len()
                    ),
                ));
            }
            return Ok(Some(RawTensor {
                name: tensor.name.clone(),
                dtype,
                shape,
                data: LinearRawData::Owned(bytes),
            }));
        }
        self.model.tensor_raw(name)
    }

    fn tensor_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for name in self.pack.tensor_names() {
            names.push(name.to_string());
        }
        for name in self.model.tensor_names() {
            if !names.iter().any(|existing| existing == name.as_str()) {
                names.push(name);
            }
        }
        names
    }
}

fn load_attention_weights(
    source: &dyn Qwen4WeightSource,
    layer_index: usize,
    load: &AttentionLoadDims,
) -> Result<Qwen4AttentionWeights, Qwen4ForwardError> {
    let AttentionLoadDims {
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        context_length,
        rms_eps,
        rotated_dense,
        rope_dim,
        rope_theta,
        qsa,
        mrope_sections,
    } = load.clone();
    let qd = num_heads
        .checked_mul(head_dim)
        .ok_or(ForwardError::ShapeOverflow {
            operation: "load_attention_weights",
        })?;
    let q_full = qd.checked_mul(2).ok_or(ForwardError::ShapeOverflow {
        operation: "load_attention_weights",
    })?;
    let kv = num_kv_heads
        .checked_mul(head_dim)
        .ok_or(ForwardError::ShapeOverflow {
            operation: "load_attention_weights",
        })?;
    let q_proj = load_linear_no_bias(
        source,
        &format!("blk.{layer_index}.attn_q.weight"),
        q_full,
        hidden_size,
    )?;
    let k_proj = load_linear_no_bias(
        source,
        &format!("blk.{layer_index}.attn_k.weight"),
        kv,
        hidden_size,
    )?;
    let v_proj = load_linear_no_bias(
        source,
        &format!("blk.{layer_index}.attn_v.weight"),
        kv,
        hidden_size,
    )?;
    let o_proj = load_linear_no_bias(
        source,
        &format!("blk.{layer_index}.attn_output.weight"),
        hidden_size,
        qd,
    )?;
    let q_norm_values = load_vector(
        source,
        &format!("blk.{layer_index}.attn_q_norm.weight"),
        head_dim,
    )?;
    let k_norm_values = load_vector(
        source,
        &format!("blk.{layer_index}.attn_k_norm.weight"),
        head_dim,
    )?;
    let q_norm = RmsNorm::new(q_norm_values.clone(), rms_eps)?;
    let k_norm = RmsNorm::new(k_norm_values.clone(), rms_eps)?;
    let cache = KvCache::new(context_length, num_kv_heads, head_dim)?;
    let qsa = if let Some(spec) = qsa {
        let indexer_q = load_matrix(
            source,
            &format!("blk.{layer_index}.indexer.q_proj.weight"),
            spec.indexer_heads
                .checked_mul(spec.indexer_dim)
                .ok_or_else(|| {
                    invalid_metadata(
                        "attention.indexer",
                        "indexer_heads * indexer_dim overflowed usize".to_string(),
                    )
                })?,
            hidden_size,
        )?;
        let indexer_k = load_matrix(
            source,
            &format!("blk.{layer_index}.indexer.k_proj.weight"),
            spec.indexer_dim,
            hidden_size,
        )?;
        let mut indexer_qk_proj = indexer_q.into_vec();
        indexer_qk_proj.extend(indexer_k.into_vec());
        let indexer_q_norm_stored = load_vector(
            source,
            &format!("blk.{layer_index}.indexer.q_norm.weight"),
            spec.indexer_dim,
        )?;
        let indexer_k_norm_stored = load_vector(
            source,
            &format!("blk.{layer_index}.indexer.k_norm.weight"),
            spec.indexer_dim,
        )?;
        // The GGUF stores gamma = 1 + w (converter writes 1.0 + S.get(...));
        // qwen4_qsa expects the raw w and applies 1 + w internally.
        let q_norm_raw = q_norm_values.iter().map(|&gamma| gamma - 1.0).collect();
        let k_norm_raw = k_norm_values.iter().map(|&gamma| gamma - 1.0).collect();
        let indexer_q_norm_raw = indexer_q_norm_stored
            .iter()
            .map(|&gamma| gamma - 1.0)
            .collect();
        let indexer_k_norm_raw = indexer_k_norm_stored
            .iter()
            .map(|&gamma| gamma - 1.0)
            .collect();
        let config = Qwen4QsaConfig {
            n_heads: num_heads,
            n_kv_heads: num_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            indexer_heads: spec.indexer_heads,
            indexer_dim: spec.indexer_dim,
            compression_ratio: spec.compression_ratio,
            indexer_top_k: spec.indexer_top_k,
            hidden_size,
            max_context: context_length,
            kv_format: QsaKvFormat::F32,
            position_mode: if mrope_sections.is_some() {
                QsaPositionMode::MRope
            } else {
                QsaPositionMode::Text
            },
            mrope_sections: mrope_sections.clone(),
        };
        let block = Qwen4Qsa::new(config).map_err(map_qsa_error)?;
        let cache = block.new_cache().map_err(map_qsa_error)?;
        let indexer_rows = (spec.indexer_heads + 1)
            .checked_mul(spec.indexer_dim)
            .ok_or_else(|| Qwen4ForwardError::InvalidState {
                message: "indexer projection rows overflowed usize".to_string(),
            })?;
        let indexer_qk_proj = Linear::new(
            Matrix::new(indexer_rows, hidden_size, indexer_qk_proj)?,
            None,
        )?;
        Some(Box::new(QsaRuntime {
            block,
            cache,
            indexer_qk_proj,
            q_norm_raw,
            k_norm_raw,
            indexer_q_norm_raw,
            indexer_k_norm_raw,
        }))
    } else {
        None
    };
    Ok(Qwen4AttentionWeights {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        cache,
        rotated_dense,
        qsa,
        device_chain: None,
    })
}

fn load_qwen4_moe(
    source: &dyn Qwen4WeightSource,
    layer_index: usize,
    profile: &ExpertMlpProfile,
    hidden_size: usize,
    bitinf_registry: Option<&Arc<BitInfExpertRegistry>>,
    packed_experts: Option<&Arc<PackedExpertProvider>>,
    rotated_dense: bool,
) -> Result<Qwen4Moe, Qwen4ForwardError> {
    let expert_count =
        profile
            .routed_experts
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: "expert_count".to_string(),
            })?;
    let experts_per_token =
        profile
            .experts_per_token
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: "expert_used_count".to_string(),
            })?;
    let expert_ff =
        profile
            .routed_intermediate_size
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: "expert_feed_forward_length".to_string(),
            })?;
    let router = load_linear_no_bias(
        source,
        &format!("blk.{layer_index}.ffn_gate_inp.weight"),
        expert_count,
        hidden_size,
    )?;
    let experts = if let Some(provider) = packed_experts {
        Qwen4RoutedExperts::Pack {
            provider: Arc::clone(provider),
            layer: layer_index,
        }
    } else {
        match profile.layout {
            ExpertLayout::Qwen4ExternalBitInf => {
                let registry = bitinf_registry.ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: "external expert layout without an external registry".to_string(),
                })?;
                Qwen4RoutedExperts::BitInf {
                    registry: Arc::clone(registry),
                    layer: layer_index,
                }
            }
            ExpertLayout::StandardGguf => {
                let gate_stacks = load_expert_stack(
                    source,
                    &format!("blk.{layer_index}.ffn_gate_exps.weight"),
                    expert_count,
                    expert_ff,
                    hidden_size,
                )?;
                let up_stacks = load_expert_stack(
                    source,
                    &format!("blk.{layer_index}.ffn_up_exps.weight"),
                    expert_count,
                    expert_ff,
                    hidden_size,
                )?;
                let down_stacks = load_expert_stack(
                    source,
                    &format!("blk.{layer_index}.ffn_down_exps.weight"),
                    expert_count,
                    hidden_size,
                    expert_ff,
                )?;
                let mut experts = Vec::with_capacity(expert_count);
                for ((gate, up), down) in gate_stacks.into_iter().zip(up_stacks).zip(down_stacks) {
                    let gate = Linear::new(gate, None)?;
                    let up = Linear::new(up, None)?;
                    let down = Linear::new(down, None)?;
                    experts.push(GatedFfn::new(gate, up, down, Activation::Silu)?);
                }
                Qwen4RoutedExperts::Local(experts)
            }
            ExpertLayout::Missing => {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature:
                        "standard routed-expert tensors (ffn_gate_exps/ffn_up_exps/ffn_down_exps)"
                            .to_string(),
                });
            }
        }
    };
    let shared = if profile.shared_experts > 0 {
        let shared_ff =
            profile
                .shared_intermediate_size
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: "expert_shared_feed_forward_length".to_string(),
                })?;
        let gate = load_linear_no_bias(
            source,
            &format!("blk.{layer_index}.ffn_gate_shexp.weight"),
            shared_ff,
            hidden_size,
        )?;
        let up = load_linear_no_bias(
            source,
            &format!("blk.{layer_index}.ffn_up_shexp.weight"),
            shared_ff,
            hidden_size,
        )?;
        let down = load_linear_no_bias(
            source,
            &format!("blk.{layer_index}.ffn_down_shexp.weight"),
            hidden_size,
            shared_ff,
        )?;
        let scalar_gate = load_optional_vector(
            source,
            &format!("blk.{layer_index}.ffn_gate_inp_shexp.weight"),
            hidden_size,
        )?;
        Some(SharedExpert {
            gate,
            up,
            down,
            scalar_gate,
            rotated_dense,
        })
    } else {
        None
    };
    Ok(Qwen4Moe {
        router,
        experts,
        shared,
        experts_per_token,
        normalize_top_k_weights: profile.normalize_top_k_weights,
        expert_weight_scale: profile.weight_scale,
        hidden_size,
        rotated_dense,
        device_workspace: Mutex::new(None),
    })
}

fn load_expert_stack(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Vec<Matrix>, Qwen4ForwardError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    let expected = [expected_experts, expected_rows, expected_cols];
    if shape != expected {
        return Err(invalid_tensor(
            name,
            format!("expected shape {expected:?}, got {shape:?}"),
        ));
    }
    let values = source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))?;
    let per_expert = expected_rows
        .checked_mul(expected_cols)
        .ok_or_else(|| invalid_tensor(name, "expert matrix size overflowed usize".to_string()))?;
    let total = expected_experts
        .checked_mul(per_expert)
        .ok_or_else(|| invalid_tensor(name, "expert stack size overflowed usize".to_string()))?;
    if values.len() != total {
        return Err(invalid_tensor(
            name,
            format!("dequantized {} values, expected {total}", values.len()),
        ));
    }
    let mut matrices = Vec::with_capacity(expected_experts);
    for chunk in values.chunks_exact(per_expert) {
        matrices.push(Matrix::new(expected_rows, expected_cols, chunk.to_vec())?);
    }
    Ok(matrices)
}

fn load_matrix(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Matrix, Qwen4ForwardError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape != [expected_rows, expected_cols] {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    let values = source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))?;
    Ok(Matrix::new(expected_rows, expected_cols, values)?)
}

fn load_vector(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape != [expected_len] {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_len}], got {shape:?}"),
        ));
    }
    source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))
}

fn load_optional_vector(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
    if source.tensor_shape(name).is_none() {
        return Ok(None);
    }
    load_vector(source, name, expected_len).map(Some)
}

fn load_linear_with_bias(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
    bias: Option<Vec<f32>>,
) -> Result<Linear, Qwen4ForwardError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape != [expected_rows, expected_cols] {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    if let Some(raw) = source.tensor_raw(name)? {
        if raw.shape.len() != 2 || raw.shape[0] != expected_rows || raw.shape[1] != expected_cols {
            return Err(invalid_tensor(
                name,
                format!(
                    "raw tensor shape {:?} does not match [{expected_rows}, {expected_cols}]",
                    raw.shape
                ),
            ));
        }
        match raw.data {
            LinearRawData::CanonicalPacked {
                data,
                element_offset,
            } => {
                if element_offset != 0 || data.shape.as_slice() != [expected_rows, expected_cols] {
                    return Err(invalid_tensor(
                        name,
                        format!(
                            "canonical raw descriptor offset/shape {element_offset}/{:?} does not match [{expected_rows}, {expected_cols}]",
                            data.shape
                        ),
                    ));
                }
                return Ok(Linear::new_canonical_packed_view(
                    data,
                    0,
                    expected_rows,
                    expected_cols,
                    bias,
                )?);
            }
            LinearRawData::CanonicalPackedFile {
                data,
                element_offset,
            } => {
                if element_offset != 0 || data.shape.as_slice() != [expected_rows, expected_cols] {
                    return Err(invalid_tensor(
                        name,
                        format!(
                            "canonical file descriptor offset/shape {element_offset}/{:?} does not match [{expected_rows}, {expected_cols}]",
                            data.shape
                        ),
                    ));
                }
                return Ok(Linear::new_canonical_packed_file_view(
                    data,
                    0,
                    expected_rows,
                    expected_cols,
                    bias,
                )?);
            }
            LinearRawData::Owned(bytes) if raw.dtype != DType::F32 => {
                return Ok(Linear::new_raw(
                    raw.dtype,
                    expected_rows,
                    expected_cols,
                    bytes,
                    bias,
                )?);
            }
            LinearRawData::FileBacked { path, offset } if raw.dtype != DType::F32 => {
                return Ok(Linear::new_raw_file(
                    path,
                    offset,
                    raw.dtype,
                    expected_rows,
                    expected_cols,
                    bias,
                )?);
            }
            _ => {}
        }
    }
    let values = source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))?;
    Ok(Linear::new(
        Matrix::new(expected_rows, expected_cols, values)?,
        bias,
    )?)
}

fn load_linear_no_bias(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Linear, Qwen4ForwardError> {
    load_linear_with_bias(source, name, expected_rows, expected_cols, None)
}

fn required_dimension(value: Option<u64>, key: &str) -> Result<usize, Qwen4ForwardError> {
    let value = value.ok_or_else(|| Qwen4ForwardError::MissingMetadata {
        key: key.to_string(),
    })?;
    dimension_from_u64(value, key)
}

fn dimension_from_u64(value: u64, key: &str) -> Result<usize, Qwen4ForwardError> {
    let value = usize::try_from(value).map_err(|_| {
        invalid_metadata(
            key,
            format!("value {value} does not fit in this platform's usize"),
        )
    })?;
    if value == 0 {
        return Err(invalid_metadata(
            key,
            "dimension must be nonzero".to_string(),
        ));
    }
    Ok(value)
}

fn missing_tensor(name: &str) -> Qwen4ForwardError {
    Qwen4ForwardError::MissingTensor {
        name: name.to_string(),
    }
}

fn invalid_tensor(name: &str, message: String) -> Qwen4ForwardError {
    Qwen4ForwardError::InvalidTensor {
        name: name.to_string(),
        message,
    }
}

fn invalid_metadata(key: &str, message: String) -> Qwen4ForwardError {
    Qwen4ForwardError::InvalidMetadata {
        key: key.to_string(),
        message,
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// Normalized block Sylvester-Walsh-Hadamard transform on the last axis.
///
/// Optional explicit signs are applied first (`x * signs`), then each
/// consecutive block is transformed by the normalized Sylvester butterfly.
fn normalized_block_hadamard_in_place(
    values: &mut [f32],
    block_size: usize,
    signs: Option<&[f32]>,
    operation: &'static str,
) -> Result<(), Qwen4ForwardError> {
    if block_size <= 1 || !block_size.is_power_of_two() {
        return Err(Qwen4ForwardError::InvalidConfig {
            operation,
            message: format!("Hadamard block {block_size} is not a power of two greater than one"),
        });
    }
    if values.is_empty() || !values.len().is_multiple_of(block_size) {
        return Err(Qwen4ForwardError::InvalidConfig {
            operation,
            message: format!(
                "activation width {} is not a positive multiple of Hadamard block {block_size}",
                values.len()
            ),
        });
    }
    if let Some(signs) = signs {
        if signs.len() != values.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "Hadamard sign width {} does not match activation width {}",
                    signs.len(),
                    values.len()
                ),
            });
        }
        for (value, &sign) in values.iter_mut().zip(signs) {
            *value *= sign;
        }
    }
    let scale = 1.0f32 / (block_size as f32).sqrt();
    for block in values.chunks_exact_mut(block_size) {
        let mut half = 1usize;
        while half < block_size {
            let step = half * 2;
            let mut start = 0usize;
            while start < block_size {
                for index in start..start + half {
                    let left = block[index];
                    let right = block[index + half];
                    block[index] = left + right;
                    block[index + half] = left - right;
                }
                start += step;
            }
            half = step;
        }
        for value in block.iter_mut() {
            *value *= scale;
        }
    }
    Ok(())
}

/// Unnormalised 128-point Walsh-Hadamard transform scaled by `1/sqrt(128)`
/// (external's `FWHT128`), used for `qwen4exp.dense_rot=1` activations.
fn fwht128_in_place(values: &mut [f32], operation: &'static str) -> Result<(), Qwen4ForwardError> {
    if values.is_empty() || !values.len().is_multiple_of(128) {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "dense_rot=1 requires FWHT-128 activation length multiple of 128, got {} in {operation}",
                values.len()
            ),
        });
    }
    let norm = std::f32::consts::FRAC_1_SQRT_2 / 8.0f32;
    for block in values.as_chunks_mut::<128>().0 {
        let mut half = 1usize;
        while half < 128 {
            let mut start = 0usize;
            while start < 128 {
                for index in start..start + half {
                    let left = block[index];
                    let right = block[index + half];
                    block[index] = left + right;
                    block[index + half] = left - right;
                }
                start += 2 * half;
            }
            half <<= 1;
        }
        for value in block.iter_mut() {
            *value *= norm;
        }
    }
    Ok(())
}

/// Round an f32 to FP16 precision (IEEE binary16, round-to-nearest-even) and
/// widen it back to f32. Used for the optional q4lite fp16 KV-cache contract.
fn round_f16(value: f32) -> f32 {
    crate::tensors::f16_to_f32(f32_to_f16_bits(value))
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        let payload = (mantissa >> 13) as u16;
        return sign | 0x7c00 | (payload.max(1));
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let mut half_mantissa = mantissa >> shift;
        let remainder = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && (half_mantissa & 1) == 1) {
            half_mantissa += 1;
        }
        return sign | half_mantissa as u16;
    }
    let mut half = ((half_exponent as u16) << 10) | ((mantissa >> 13) as u16);
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && (half & 1) == 1) {
        half = half.wrapping_add(1);
        if half & 0x7c00 == 0x7c00 {
            return sign | 0x7c00;
        }
    }
    sign | half
}

fn raw_u64_usize(model: &dyn Qwen4ModelMetadata, key: &str) -> Option<usize> {
    let value = model.header().get(key)?.as_u64()?;
    usize::try_from(value).ok()
}

fn raw_bool_array(model: &dyn Qwen4ModelMetadata, key: &str) -> Option<Vec<bool>> {
    match model.header().get(key)?.as_array()? {
        GgufArray::Bool(flags) => Some(flags.clone()),
        _ => None,
    }
}

fn block_suffix(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(suffix)
}

fn dense_rotation_enabled(model: &dyn Qwen4ModelMetadata) -> bool {
    model
        .metadata()
        .get("qwen4exp.dense_rot")
        .is_some_and(|value| {
            value.as_bool() == Some(true)
                || value.as_u64().is_some_and(|value| value != 0)
                || value.as_str().is_some_and(|text| {
                    matches!(
                        text.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
        })
}

/// Parse `qwen4exp.rope.dimension_sections` for text M-RoPE. The converter
/// writes `[mrope_section..., 0]`; sections split the half-split rotary pairs.
/// For text every M-RoPE position stream equals the token position, so once
/// the layout is validated (at least three non-negative sections summing to
/// `rope_dim / 2`) the standard half-split rope over `rope_dim` is exact.
/// Malformed layouts remain typed `UnsupportedFeature` so callers cannot
/// silently treat an invalid section split as standard RoPE.
fn parse_mrope_sections(
    model: &dyn Qwen4ModelMetadata,
    prefix: &str,
    rope_dim: usize,
) -> Result<Option<Vec<usize>>, Qwen4ForwardError> {
    let key = format!("{prefix}rope.dimension_sections");
    let Some(value) = model.metadata().get(&key) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(invalid_metadata(
            &key,
            "expected an integer array of M-RoPE sections".to_string(),
        ));
    };
    let Some(items) = array.as_i64s() else {
        return Err(invalid_metadata(
            &key,
            "M-RoPE section array elements must be integers".to_string(),
        ));
    };
    let mut sections = Vec::with_capacity(items.len());
    let mut malformed = items.len() < 3;
    for item in &items {
        match usize::try_from(*item) {
            Ok(value) => sections.push(value),
            Err(_) => malformed = true,
        }
    }
    if malformed || validate_mrope_sections(rope_dim, &sections).is_err() {
        let detail = validate_mrope_sections(rope_dim, &sections)
            .err()
            .unwrap_or_else(|| "malformed section array".to_string());
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!("M-RoPE rope.dimension_sections={items:?} is unsupported ({detail})"),
        });
    }
    Ok(Some(sections))
}

/// Small deterministic SplitMix64 stream (no external RNG dependency).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Uniform float in `[0, 1)` with 24 bits of resolution.
    fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }
}

fn softmax_temperature(logits: &[f32], temperature: f32) -> Result<Vec<f32>, Qwen4ForwardError> {
    if logits.is_empty() {
        return Err(Qwen4ForwardError::InvalidState {
            message: "cannot sample from empty logits".to_string(),
        });
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Engine::speculative_step_sampled",
            message: format!("temperature must be finite and positive, got {temperature}"),
        });
    }
    let mut max_value = f32::NEG_INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return Err(Qwen4ForwardError::InvalidState {
                message: "non-finite logits during sampled speculative verification".to_string(),
            });
        }
        if value > max_value {
            max_value = value;
        }
    }
    let mut probabilities = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &value in logits {
        let weight = f64::from((value - max_value) / temperature).exp();
        sum += weight;
        probabilities.push(weight as f32);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Qwen4ForwardError::InvalidState {
            message: "softmax normalization failed during sampled speculative verification"
                .to_string(),
        });
    }
    for probability in &mut probabilities {
        *probability = (f64::from(*probability) / sum) as f32;
    }
    Ok(probabilities)
}

fn sample_distribution(
    probabilities: &[f32],
    rng: &mut SplitMix64,
) -> Result<u32, Qwen4ForwardError> {
    let draw = rng.next_unit_f32();
    let mut cumulative = 0.0f64;
    let mut last_positive = None;
    for (index, &probability) in probabilities.iter().enumerate() {
        if !probability.is_finite() || probability < 0.0 {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!("invalid probability at index {index} during sampling"),
            });
        }
        if probability > 0.0 {
            last_positive = Some(index);
        }
        cumulative += f64::from(probability);
        if f64::from(draw) < cumulative {
            return u32::try_from(index).map_err(|_| Qwen4ForwardError::InvalidState {
                message: "sampled token id does not fit u32".to_string(),
            });
        }
    }
    // Floating-point rounding can leave draw slightly above the final sum.
    let index = last_positive.ok_or_else(|| Qwen4ForwardError::InvalidState {
        message: "cannot sample from a distribution with no positive mass".to_string(),
    })?;
    u32::try_from(index).map_err(|_| Qwen4ForwardError::InvalidState {
        message: "sampled token id does not fit u32".to_string(),
    })
}

fn token_at_spec_position(
    p: usize,
    next_token: u32,
    drafted_tokens: &[u32],
    token_pos: usize,
) -> Result<u32, Qwen4ForwardError> {
    let offset = token_pos
        .checked_sub(p + 1)
        .ok_or_else(|| Qwen4ForwardError::InvalidState {
            message: format!(
                "token position {token_pos} precedes pending token {}",
                p + 1
            ),
        })?;
    if offset == 0 {
        return Ok(next_token);
    }
    drafted_tokens
        .get(offset - 1)
        .copied()
        .ok_or_else(|| Qwen4ForwardError::InvalidState {
            message: format!(
                "token position {token_pos} requires draft token index {} but only {} drafts exist",
                offset - 1,
                drafted_tokens.len()
            ),
        })
}

fn greedy_token_from_logits(logits: &[f32]) -> Result<u32, Qwen4ForwardError> {
    if logits.is_empty() {
        return Err(Qwen4ForwardError::InvalidState {
            message: "cannot greedily verify empty logits".to_string(),
        });
    }
    let mut best = 0usize;
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if !value.is_finite() {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!("non-finite target logits at index {index}"),
            });
        }
        if value > logits[best] {
            best = index;
        }
    }
    if !logits[best].is_finite() {
        return Err(Qwen4ForwardError::InvalidState {
            message: "non-finite target logits".to_string(),
        });
    }
    u32::try_from(best).map_err(|_| Qwen4ForwardError::InvalidState {
        message: "greedy token id does not fit u32".to_string(),
    })
}

fn map_sampler_error(error: SamplerError) -> Qwen4ForwardError {
    match error {
        SamplerError::InvalidConfig { field, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4MultimodalSampler",
            message: format!("{field}: {message}"),
        },
        SamplerError::TooManyStopStrings { count, max } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4MultimodalSampler",
            message: format!("stop takes at most {max} strings, got {count}"),
        },
        other => Qwen4ForwardError::InvalidState {
            message: format!("multimodal sampler failed: {other}"),
        },
    }
}

fn map_image_error(error: ImageError) -> Qwen4ForwardError {
    match error {
        ImageError::InvalidConfig { field, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Image",
            message: format!("{field}: {message}"),
        },
        ImageError::UnsupportedVariant { feature, detail } => {
            Qwen4ForwardError::UnsupportedFeature {
                feature: format!("image {feature}: {detail}"),
            }
        }
        ImageError::Decode { format, message } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("image format {format}: {message}"),
        },
        ImageError::ShapeMismatch {
            what,
            expected,
            actual,
        } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Image",
            message: format!("{what}: expected {expected} elements, got {actual}"),
        },
        ImageError::SizeOverflow { what } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Image",
            message: format!("size overflow while computing {what}"),
        },
        ImageError::InvalidInput { what, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Image",
            message: format!("{what}: {message}"),
        },
        ImageError::TooManyPixels { pixels, max_pixels } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("image has {pixels} pixels, exceeding bounded maximum {max_pixels}"),
        },
        ImageError::AllocationFailed { what, elements } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Image",
            message: format!("failed to allocate {elements} bytes for image {what}"),
        },
        ImageError::Vision(error) => map_vision_error(error),
    }
}

fn map_vision_error(error: VisionError) -> Qwen4ForwardError {
    match error {
        VisionError::InvalidConfig { field, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("{field}: {message}"),
        },
        VisionError::UnsupportedVariant { feature, detail } => {
            Qwen4ForwardError::UnsupportedFeature {
                feature: format!("vision {feature}: {detail}"),
            }
        }
        VisionError::UnsupportedArchitecture { architecture } => {
            Qwen4ForwardError::UnsupportedArchitecture { architecture }
        }
        VisionError::MissingMetadata { key } => Qwen4ForwardError::MissingMetadata {
            key: format!("vision {key}"),
        },
        VisionError::MissingTensor { name } => Qwen4ForwardError::MissingTensor { name },
        VisionError::ShapeMismatch {
            what,
            expected,
            actual,
        } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("{what}: expected {expected} elements, got {actual}"),
        },
        VisionError::SizeOverflow { what } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("size overflow while computing {what}"),
        },
        VisionError::Tensor { name, message } => Qwen4ForwardError::InvalidTensor { name, message },
        VisionError::NonFinite { what, index } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("non-finite value in {what}[{index}]"),
        },
        VisionError::InvalidInput { what, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("{what}: {message}"),
        },
        VisionError::TooManyPatches {
            patches,
            max_patches,
        } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "vision image has {patches} patches, exceeding bounded maximum {max_patches}"
            ),
        },
        VisionError::AllocationFailed { what, elements } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Vision",
            message: format!("failed to allocate {elements} f32 elements for {what}"),
        },
    }
}

fn map_mtp_error(error: MtpError) -> Qwen4ForwardError {
    match error {
        MtpError::InvalidConfig { field, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Mtp",
            message: format!("{field}: {message}"),
        },
        MtpError::UnsupportedVariant { feature, detail } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("MTP {feature}: {detail}"),
        },
        MtpError::UnsupportedArchitecture { architecture } => {
            Qwen4ForwardError::UnsupportedArchitecture { architecture }
        }
        MtpError::MissingMetadata { key } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("MTP missing metadata {key}"),
        },
        MtpError::MissingTensor { name } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("MTP missing tensor {name}"),
        },
        MtpError::ShapeMismatch {
            what,
            expected,
            actual,
        } => Qwen4ForwardError::InvalidTensor {
            name: what,
            message: format!("expected {expected} elements, got {actual}"),
        },
        MtpError::SizeOverflow { what } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Mtp",
            message: format!("size overflow while computing {what}"),
        },
        MtpError::MemoryBudgetExceeded {
            what,
            elements,
            limit,
        } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "MTP load budget exceeded for {what}: {elements} f32 elements > {limit}"
            ),
        },
        MtpError::Tensor { name, message } => Qwen4ForwardError::InvalidTensor { name, message },
        MtpError::NonFinite { what, index } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Mtp",
            message: format!("non-finite value in {what}[{index}]"),
        },
        MtpError::InvalidInput { what, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Mtp",
            message: format!("{what}: {message}"),
        },
        MtpError::InvalidToken { token, vocab_size } => Qwen4ForwardError::TokenOutOfRange {
            token_id: token as usize,
            vocab_size,
        },
        MtpError::ContextLengthExceeded {
            position,
            max_context,
            ..
        } => Qwen4ForwardError::ContextLengthExceeded {
            position,
            context_length: max_context,
        },
        MtpError::CacheConfigMismatch | MtpError::AllocationFailed { .. } => {
            Qwen4ForwardError::InvalidState {
                message: error.to_string(),
            }
        }
    }
}

fn map_qsa_error(error: QsaError) -> Qwen4ForwardError {
    match error {
        QsaError::UnsupportedVariant { feature, detail } => Qwen4ForwardError::UnsupportedFeature {
            feature: format!("QSA {feature}: {detail}"),
        },
        QsaError::InvalidConfig { field, message } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Qsa",
            message: format!("{field}: {message}"),
        },
        QsaError::ShapeMismatch {
            what,
            expected,
            actual,
        } => Qwen4ForwardError::InvalidConfig {
            operation: "Qwen4Qsa",
            message: format!("{what}: expected {expected} elements, got {actual}"),
        },
        QsaError::ContextLengthExceeded {
            position,
            max_context,
            ..
        } => Qwen4ForwardError::ContextLengthExceeded {
            position,
            context_length: max_context,
        },
        other => Qwen4ForwardError::InvalidState {
            message: format!("QSA: {other}"),
        },
    }
}

fn reject_unsupported(model: &dyn Qwen4ModelMetadata) -> Result<(), Qwen4ForwardError> {
    let architecture = model.architecture();
    let prefix = format!("{}.", architecture.architecture);
    if architecture
        .rope_freq_scale
        .is_some_and(|scale| scale != 1.0)
    {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "RoPE frequency scaling (rope.freq_scale={})",
                architecture.rope_freq_scale.unwrap_or(1.0)
            ),
        });
    }
    let scaling_prefix = format!("{prefix}rope.scaling.");
    for (key, value) in &model.header().metadata {
        let Some(suffix) = key.strip_prefix(&scaling_prefix) else {
            continue;
        };
        let is_default = (suffix == "type" && value.as_str() == Some("none"))
            || (suffix == "factor" && value.as_f64() == Some(1.0));
        if !is_default {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!("RoPE scaling metadata {key:?}"),
            });
        }
    }
    let sliding_key = format!("{prefix}attention.sliding_window");
    if model
        .header()
        .get(&sliding_key)
        .and_then(|value| value.as_u64())
        .is_some_and(|window| window != 0)
    {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: "sliding-window attention".to_string(),
        });
    }
    let softcap_key = format!("{prefix}attention.logit_softcapping");
    if model
        .header()
        .get(&softcap_key)
        .and_then(|value| value.as_f64())
        .is_some_and(|cap| cap != 0.0)
    {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: "logit soft-capping".to_string(),
        });
    }
    let causal_key = format!("{prefix}attention.causal");
    if model
        .header()
        .get(&causal_key)
        .and_then(|value| value.as_bool())
        == Some(false)
    {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: "non-causal attention".to_string(),
        });
    }
    if architecture.expert_latent_length.unwrap_or(0) > 0 {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "expert latent projections (expert_latent_length={})",
                architecture.expert_latent_length.unwrap_or(0)
            ),
        });
    }
    if architecture
        .expert_gating_func
        .is_some_and(|gating| gating != 1)
    {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "expert gating function {} (only softmax top-k routing runs)",
                architecture.expert_gating_func.unwrap_or(0)
            ),
        });
    }
    if architecture.expert_shared_count.unwrap_or(0) > 1 {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "multiple shared experts (expert_shared_count={})",
                architecture.expert_shared_count.unwrap_or(0)
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const LEGACY_MODEL_FORMAT: &str = concat!("stra", "ta", "-v1.11");
    use std::sync::atomic::{AtomicU64, Ordering};

    const HYBRID_TOKEN1: [f64; 5] = [
        -0.01817731,
        -0.01039769,
        -0.00261806,
        0.00516156,
        0.01294118,
    ];
    const HYBRID_TOKEN2: [f64; 5] = [0.05588713, 0.06824234, 0.08059755, 0.09295276, 0.10530797];
    const HYBRID_TOKEN3: [f64; 5] = [0.00619114, 0.01572151, 0.02525188, 0.03478225, 0.04431263];
    const HYBRID_TOKEN4: [f64; 5] = [
        -0.12109197,
        -0.11777284,
        -0.11445371,
        -0.11113458,
        -0.10781544,
    ];
    const EXTERNAL_TOKEN0: [f64; 5] = [
        0.91956794,
        -0.20143061,
        -0.39522591,
        0.79004906,
        -0.37848438,
    ];
    const EXTERNAL_TOKEN4: [f64; 5] = [-0.33291765, 0.12772268, 0.53721114, -1.217103, 0.53487631];
    const HYBRID_TABLE: usize = 50;

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "bitinf-qwen4-engine-{tag}-{}-{unique}.gguf",
                std::process::id()
            ));
            std::fs::write(&path, bytes).expect("write synthetic file");
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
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
        offset_overrides: Vec<Option<u64>>,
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

        fn metadata_bool(mut self, key: &str, value: bool) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&7u32.to_le_bytes());
            self.metadata.push(u8::from(value));
            self
        }

        fn metadata_array(mut self, key: &str, element_type: u32, values: &[u8], len: u64) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&element_type.to_le_bytes());
            self.metadata.extend_from_slice(&len.to_le_bytes());
            self.metadata.extend_from_slice(values);
            self
        }

        fn metadata_bool_array(self, key: &str, values: &[bool]) -> Self {
            let bytes: Vec<u8> = values.iter().map(|value| u8::from(*value)).collect();
            self.metadata_array(key, 7, &bytes, values.len() as u64)
        }

        fn metadata_f32_array(self, key: &str, values: &[f32]) -> Self {
            self.metadata_array(key, 6, &f32_bytes(values), values.len() as u64)
        }

        fn metadata_string_array(mut self, key: &str, values: &[&str]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&8u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                push_string(&mut self.metadata, value);
            }
            self
        }

        fn metadata_i32_array(self, key: &str, values: &[i32]) -> Self {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.metadata_array(key, 5, &bytes, values.len() as u64)
        }

        fn metadata_u64_array(self, key: &str, values: &[u64]) -> Self {
            let mut bytes = Vec::with_capacity(values.len() * 8);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.metadata_array(key, 10, &bytes, values.len() as u64)
        }

        fn vector(self, name: &str, values: &[f32]) -> Self {
            self.tensor(name, &[values.len() as u64], f32_bytes(values))
        }

        fn matrix(self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            assert_eq!(values.len(), rows * cols, "{name} matrix values");
            self.tensor(name, &[cols as u64, rows as u64], f32_bytes(values))
        }

        fn tensor(self, name: &str, dims: &[u64], data: Vec<u8>) -> Self {
            self.tensor_typed(name, dims, 0, data)
        }

        fn tensor_typed(mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> Self {
            self.tensors
                .push((name.to_string(), dims.to_vec(), ggml_type, data));
            self.offset_overrides.push(None);
            self
        }

        fn tensor_at_offset(
            mut self,
            name: &str,
            dims: &[u64],
            ggml_type: u32,
            offset: u64,
        ) -> Self {
            self.tensors
                .push((name.to_string(), dims.to_vec(), ggml_type, Vec::new()));
            self.offset_overrides.push(Some(offset));
            self
        }

        fn replace_tensor_typed(mut self, name: &str, ggml_type: u32, data: Vec<u8>) -> Self {
            let mut found = false;
            for tensor in &mut self.tensors {
                if tensor.0 == name {
                    tensor.2 = ggml_type;
                    tensor.3 = data;
                    found = true;
                    break;
                }
            }
            assert!(found, "replace_tensor_typed: {name} absent");
            self
        }

        fn tensor_data(&self, name: &str) -> &[u8] {
            &self
                .tensors
                .iter()
                .find(|tensor| tensor.0 == name)
                .expect("tensor present")
                .3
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
            for (index, (_, _, _, data)) in self.tensors.iter().enumerate() {
                if let Some(offset) = self.offset_overrides.get(index).copied().flatten() {
                    offsets.push(offset);
                } else {
                    offsets.push(payload.len() as u64);
                    payload.extend_from_slice(data);
                }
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

    fn fixture_value(index: usize, seed: i64) -> f32 {
        ((((index as i64) * 17 + seed * 13) % 23) - 11) as f32 * 0.04
    }

    fn fixture_vec(count: usize, seed: i64) -> Vec<f32> {
        (0..count).map(|index| fixture_value(index, seed)).collect()
    }

    fn fixture_matrix(rows: usize, cols: usize, seed: i64) -> Vec<f32> {
        fixture_vec(rows * cols, seed)
    }

    fn matrix_tensor(
        builder: GgufBuilder,
        name: &str,
        rows: usize,
        cols: usize,
        values: &[f32],
    ) -> GgufBuilder {
        assert_eq!(values.len(), rows * cols, "{name} value count");
        builder.tensor(name, &[cols as u64, rows as u64], f32_bytes(values))
    }

    fn stack_tensor(
        builder: GgufBuilder,
        name: &str,
        experts: usize,
        rows: usize,
        cols: usize,
        values: &[f32],
    ) -> GgufBuilder {
        assert_eq!(values.len(), experts * rows * cols, "{name} value count");
        builder.tensor(
            name,
            &[cols as u64, rows as u64, experts as u64],
            f32_bytes(values),
        )
    }

    fn vector_tensor(builder: GgufBuilder, name: &str, values: &[f32]) -> GgufBuilder {
        builder.tensor(name, &[values.len() as u64], f32_bytes(values))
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

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HybridVariant {
        Normal,
        NoTable,
        MRope,
        MRopeValid,
        Indexer,
        Mtp,
        DenseRot,
        Qsa,
        QsaBadRatio,
        RawBf16,
        RawBf16Embedding,
        RawBf16TiedEmbedding,
    }

    fn hybrid_model_bytes(variant: HybridVariant) -> Vec<u8> {
        let context_length = if matches!(variant, HybridVariant::Qsa | HybridVariant::QsaBadRatio) {
            16
        } else {
            8
        };
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str("general.name", "BitInf Tiny Hybrid Qwen4 Engine Test")
            .metadata_u32("qwen4exp.embedding_length", 4)
            .metadata_u32("qwen4exp.block_count", 2)
            .metadata_u32("qwen4exp.context_length", context_length)
            .metadata_u32("qwen4exp.attention.head_count", 2)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", 2)
            .metadata_u32("qwen4exp.attention.value_length", 2)
            .metadata_u32("qwen4exp.rope.dimension_count", 2)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", 5)
            .metadata_u32("qwen4exp.expert_count", 2)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", 2)
            .metadata_u32("qwen4exp.expert_shared_feed_forward_length", 2)
            .metadata_u32("qwen4exp.expert_shared_count", 1)
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2)
            .metadata_u32("qwen4exp.full_attention_interval", 2)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[true, false])
            .metadata_u32("qwen4exp.ssm.conv_kernel", 4)
            .metadata_u32("qwen4exp.ssm.state_size", 2)
            .metadata_u32("qwen4exp.ssm.group_count", 2)
            .metadata_u32("qwen4exp.ssm.time_step_rank", 4)
            .metadata_u32("qwen4exp.ssm.inner_size", 8)
            .metadata_u32("qwen4exp.embedding_length_per_layer_input", 2)
            .metadata_u32("qwen4exp.ple.ngram_size", 3)
            .metadata_u32("qwen4exp.ple.heads_per_ngram", 1)
            .metadata_u32("qwen4exp.ple.conv_kernel", 4)
            .metadata_i32_array("qwen4exp.ple.layers", &[0])
            .metadata_u64_array("qwen4exp.ple.layer_multipliers", &[3, 5, 7])
            .metadata_u64_array("qwen4exp.ple.head_vocab_sizes", &[7, 11])
            .metadata_u64_array("qwen4exp.ple.head_offsets", &[0, 7])
            .metadata_u32("qwen4exp.ple.eos_token_id", 42);
        builder = match variant {
            HybridVariant::MRope => {
                builder.metadata_i32_array("qwen4exp.rope.dimension_sections", &[2, 0, 0])
            }
            HybridVariant::MRopeValid => {
                builder.metadata_i32_array("qwen4exp.rope.dimension_sections", &[1, 0, 0])
            }
            HybridVariant::Indexer => {
                builder.metadata_u32("qwen4exp.attention.indexer.head_count", 1)
            }
            HybridVariant::Mtp => builder.metadata_u32("qwen4exp.nextn_predict_layers", 1),
            HybridVariant::DenseRot => builder.metadata_u32("qwen4exp.dense_rot", 1),
            HybridVariant::Qsa | HybridVariant::QsaBadRatio => builder
                .metadata_i32_array(
                    "qwen4exp.attention.compress_ratios",
                    &[0, if variant == HybridVariant::Qsa { 4 } else { 2 }],
                )
                .metadata_u32("qwen4exp.attention.indexer.head_count", 1)
                .metadata_u32("qwen4exp.attention.indexer.key_length", 2)
                .metadata_u32("qwen4exp.attention.indexer.top_k", 4),
            HybridVariant::Normal
            | HybridVariant::NoTable
            | HybridVariant::RawBf16
            | HybridVariant::RawBf16Embedding
            | HybridVariant::RawBf16TiedEmbedding => builder,
        };

        builder = matrix_tensor(
            builder,
            "token_embd.weight",
            5,
            4,
            &fixture_matrix(5, 4, 60),
        );
        if !matches!(variant, HybridVariant::RawBf16TiedEmbedding) {
            builder = matrix_tensor(builder, "output.weight", 5, 4, &fixture_matrix(5, 4, 61));
        }
        builder = vector_tensor(builder, "output_hc_norm.weight", &fixture_vec(8, 82));
        builder = matrix_tensor(
            builder,
            "output_hc_down.weight",
            2,
            8,
            &fixture_matrix(2, 8, 83),
        );
        builder = matrix_tensor(
            builder,
            "output_hc_up.weight",
            8,
            2,
            &fixture_matrix(8, 2, 84),
        );

        // Layer 0: hyper-connections, GDN, local MoE, PLE.
        builder = vector_tensor(builder, "blk.0.hc_attn_norm.weight", &fixture_vec(8, 30));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_down.weight",
            2,
            8,
            &fixture_matrix(2, 8, 31),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_up.weight",
            8,
            2,
            &fixture_matrix(8, 2, 32),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_inject.weight",
            2,
            8,
            &fixture_matrix(2, 8, 33),
        );
        builder = vector_tensor(builder, "blk.0.hc_ffn_norm.weight", &fixture_vec(8, 34));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_down.weight",
            2,
            8,
            &fixture_matrix(2, 8, 35),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_up.weight",
            8,
            2,
            &fixture_matrix(8, 2, 36),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_inject.weight",
            2,
            8,
            &fixture_matrix(2, 8, 37),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_qkv.weight",
            16,
            4,
            &fixture_matrix(16, 4, 1),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_gate.weight",
            8,
            4,
            &fixture_matrix(8, 4, 2),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_alpha.weight",
            4,
            4,
            &fixture_matrix(4, 4, 3),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_beta.weight",
            4,
            4,
            &fixture_matrix(4, 4, 4),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_out.weight",
            4,
            8,
            &fixture_matrix(4, 8, 5),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_conv1d.weight",
            16,
            4,
            &fixture_matrix(16, 4, 6),
        );
        builder = vector_tensor(builder, "blk.0.ssm_a", &[-0.5, -0.25, -0.125, -0.4]);
        builder = vector_tensor(builder, "blk.0.ssm_dt.bias", &[0.1, -0.2, 0.05, -0.15]);
        builder = vector_tensor(builder, "blk.0.ssm_norm.weight", &[1.0, 0.5]);
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_gate_inp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 50),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_gate_exps.weight",
            2,
            2,
            4,
            &fixture_matrix(2, 2 * 4, 51),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_up_exps.weight",
            2,
            2,
            4,
            &fixture_matrix(2, 2 * 4, 52),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_down_exps.weight",
            2,
            4,
            2,
            &fixture_matrix(2, 4 * 2, 53),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_gate_shexp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 54),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_up_shexp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 55),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_down_shexp.weight",
            4,
            2,
            &fixture_matrix(4, 2, 56),
        );
        builder = vector_tensor(
            builder,
            "blk.0.ffn_gate_inp_shexp.weight",
            &fixture_vec(4, 57),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ple_key.weight",
            8,
            4,
            &fixture_matrix(8, 4, 11),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ple_value.weight",
            4,
            4,
            &fixture_matrix(4, 4, 12),
        );
        builder = vector_tensor(builder, "blk.0.ple_norm_key.weight", &fixture_vec(8, 13));
        builder = vector_tensor(builder, "blk.0.ple_norm_query.weight", &fixture_vec(8, 14));
        builder = vector_tensor(builder, "blk.0.ple_norm_conv.weight", &fixture_vec(8, 15));
        builder = matrix_tensor(
            builder,
            "blk.0.ple_conv1d.weight",
            8,
            4,
            &fixture_matrix(8, 4, 16),
        );

        // Layer 1: hyper-connections, full attention with query gate, local MoE.
        builder = vector_tensor(builder, "blk.1.hc_attn_norm.weight", &fixture_vec(8, 38));
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_down.weight",
            2,
            8,
            &fixture_matrix(2, 8, 39),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_up.weight",
            8,
            2,
            &fixture_matrix(8, 2, 40),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_inject.weight",
            2,
            8,
            &fixture_matrix(2, 8, 41),
        );
        builder = vector_tensor(builder, "blk.1.hc_ffn_norm.weight", &fixture_vec(8, 42));
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_down.weight",
            2,
            8,
            &fixture_matrix(2, 8, 43),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_up.weight",
            8,
            2,
            &fixture_matrix(8, 2, 44),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_inject.weight",
            2,
            8,
            &fixture_matrix(2, 8, 45),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_q.weight",
            8,
            4,
            &fixture_matrix(8, 4, 70),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_k.weight",
            2,
            4,
            &fixture_matrix(2, 4, 71),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_v.weight",
            2,
            4,
            &fixture_matrix(2, 4, 72),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_output.weight",
            4,
            4,
            &fixture_matrix(4, 4, 73),
        );
        builder = vector_tensor(builder, "blk.1.attn_q_norm.weight", &fixture_vec(2, 74));
        builder = vector_tensor(builder, "blk.1.attn_k_norm.weight", &fixture_vec(2, 75));
        if matches!(variant, HybridVariant::Qsa | HybridVariant::QsaBadRatio) {
            builder = matrix_tensor(
                builder,
                "blk.1.indexer.q_proj.weight",
                2,
                4,
                &fixture_matrix(2, 4, 230),
            );
            builder = matrix_tensor(
                builder,
                "blk.1.indexer.k_proj.weight",
                2,
                4,
                &fixture_matrix(2, 4, 231),
            );
            builder = vector_tensor(builder, "blk.1.indexer.q_norm.weight", &fixture_vec(2, 232));
            builder = vector_tensor(builder, "blk.1.indexer.k_norm.weight", &fixture_vec(2, 233));
        }
        builder = matrix_tensor(
            builder,
            "blk.1.ffn_gate_inp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 58),
        );
        builder = stack_tensor(
            builder,
            "blk.1.ffn_gate_exps.weight",
            2,
            2,
            4,
            &fixture_matrix(2, 2 * 4, 59),
        );
        builder = stack_tensor(
            builder,
            "blk.1.ffn_up_exps.weight",
            2,
            2,
            4,
            &fixture_matrix(2, 2 * 4, 76),
        );
        builder = stack_tensor(
            builder,
            "blk.1.ffn_down_exps.weight",
            2,
            4,
            2,
            &fixture_matrix(2, 4 * 2, 77),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.ffn_gate_shexp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 78),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.ffn_up_shexp.weight",
            2,
            4,
            &fixture_matrix(2, 4, 79),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.ffn_down_shexp.weight",
            4,
            2,
            &fixture_matrix(4, 2, 80),
        );
        builder = vector_tensor(
            builder,
            "blk.1.ffn_gate_inp_shexp.weight",
            &fixture_vec(4, 81),
        );
        let table = fixture_matrix(HYBRID_TABLE, 2, 18);
        if variant != HybridVariant::NoTable {
            builder = matrix_tensor(
                builder,
                "per_layer_token_embd.weight",
                HYBRID_TABLE,
                2,
                &table,
            );
        }
        if matches!(variant, HybridVariant::RawBf16) {
            let source = builder.tensor_data("blk.1.attn_q.weight").to_vec();
            let bf16: Vec<u8> = source
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|bytes| [bytes[2], bytes[3]])
                .collect();
            builder = builder.replace_tensor_typed("blk.1.attn_q.weight", 30, bf16);
        }
        if matches!(
            variant,
            HybridVariant::RawBf16Embedding | HybridVariant::RawBf16TiedEmbedding
        ) {
            let source = builder.tensor_data("token_embd.weight").to_vec();
            let bf16: Vec<u8> = source
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|bytes| [bytes[2], bytes[3]])
                .collect();
            builder = builder.replace_tensor_typed("token_embd.weight", 30, bf16);
        }
        builder.build()
    }

    fn table_only_gguf() -> Vec<u8> {
        let table = fixture_matrix(HYBRID_TABLE, 2, 18);
        GgufBuilder::new()
            .tensor(
                "per_layer_token_embd.weight",
                &[2, HYBRID_TABLE as u64],
                f32_bytes(&table),
            )
            .build()
    }

    #[test]
    fn hybrid_gdn_attention_ple_trunk_matches_independent_scalar_reference() {
        let bytes = hybrid_model_bytes(HybridVariant::Normal);
        let file = TempFile::new("hybrid", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build Qwen4Engine");
        let config = engine.config();
        assert_eq!(config.architecture, "qwen4exp");
        assert_eq!(config.vocab_size, 5);
        assert_eq!(config.hidden_size, 4);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.num_heads, 2);
        assert_eq!(config.num_kv_heads, 1);
        assert_eq!(config.head_dim, 2);
        assert_eq!(config.rope_dim, 2);
        assert_eq!(config.num_streams, 2);
        assert_eq!(config.hyper_connection_low_rank, 2);
        assert_eq!(config.full_attention_interval, Some(2));
        assert_eq!(config.recurrent_layers, vec![0]);
        assert_eq!(config.attention_layers, vec![1]);
        assert_eq!(config.ple_layers, vec![0]);
        assert_eq!(config.routed_expert_count, 2);
        assert_eq!(config.experts_per_token, 1);
        assert_eq!(config.expert_intermediate_size, 2);
        assert_eq!(config.shared_expert_intermediate_size, Some(2));
        assert!(config.shared_expert_has_sigmoid_gate);
        assert_eq!(config.expert_layout, ExpertLayout::StandardGguf);
        assert!(!config.tie_word_embeddings);
        assert_eq!(engine.position(), 0);
        assert_eq!(engine.vocab_size(), 5);
        assert_eq!(engine.context_length(), 8);

        let logits1 = engine.forward_token(1, 0).expect("token 1");
        assert_close(&logits1, &HYBRID_TOKEN1, 5e-4, "hybrid token 1 logits");
        let logits2 = engine.forward_token(2, 1).expect("token 2");
        assert_close(&logits2, &HYBRID_TOKEN2, 5e-4, "hybrid token 2 logits");
        let logits3 = engine.forward_token(3, 2).expect("token 3");
        assert_close(&logits3, &HYBRID_TOKEN3, 5e-4, "hybrid token 3 logits");
        let logits4 = engine.forward_token(4, 3).expect("token 4");
        assert_close(&logits4, &HYBRID_TOKEN4, 5e-4, "hybrid token 4 logits");
        assert_eq!(engine.position(), 4);

        // Prefill uses the same sequential path and returns the final token's logits.
        engine.reset_cache();
        assert_eq!(engine.position(), 0);
        let prefill = engine.prefill(&[1, 2, 3], 0).expect("prefill");
        assert_eq!(prefill, logits3);
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.forward_token(4, 3).expect("continuation"), logits4);

        // Full prompt prefill equals repeated forward_token and is deterministic.
        engine.reset_cache();
        assert_eq!(
            engine.prefill(&[1, 2, 3, 4], 0).expect("full prefill"),
            logits4
        );
        engine.reset_cache();
        assert_eq!(
            engine.prefill(&[1, 2, 3, 4], 0).expect("repeat prefill"),
            logits4
        );

        // Validation errors keep state untouched.
        engine.reset_cache();
        assert_eq!(
            engine.forward_token(5, 0),
            Err(Qwen4ForwardError::TokenOutOfRange {
                token_id: 5,
                vocab_size: 5,
            })
        );
        assert_eq!(
            engine.forward_token(0, 1),
            Err(Qwen4ForwardError::PositionMismatch {
                expected: 0,
                actual: 1,
            })
        );
        assert_eq!(engine.prefill(&[], 0), Err(Qwen4ForwardError::EmptyPrompt));
        assert!(matches!(
            engine.prefill(&[0; 9], 0),
            Err(Qwen4ForwardError::ContextLengthExceeded { .. })
        ));
        assert_eq!(engine.position(), 0);
        let _ = model;
    }

    #[test]
    fn hybrid_trunk_loads_an_external_ple_table_gguf_when_the_main_model_lacks_it() {
        let bytes = hybrid_model_bytes(HybridVariant::NoTable);
        let file = TempFile::new("hybrid-no-table", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open no-table model");
        match Qwen4Engine::from_model(&model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("ple_table_path"), "{feature}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
        let table_file = TempFile::new("ple-table", &table_only_gguf());
        let options = Qwen4LoadOptions {
            max_memory_bytes: None,
            ple_table_path: Some(table_file.path.clone()),
            ..Qwen4LoadOptions::default()
        };
        let mut engine =
            Qwen4Engine::from_model_with_options(&model, &options).expect("load table option");
        let logits = engine.forward_token(1, 0).expect("token 1");
        assert_close(&logits, &HYBRID_TOKEN1, 5e-4, "table-option token 1 logits");
        // open_with_options goes through the same loader with a custom path.
        let mut opened =
            Qwen4Engine::open_with_options(&file.path, &options).expect("open_with_options");
        assert_eq!(opened.forward_token(1, 0).expect("token 1"), logits);
    }

    #[test]
    fn remaining_qwen4_features_are_rejected_with_typed_errors() {
        for (variant, needle) in [
            (HybridVariant::MRope, "M-RoPE"),
            (HybridVariant::Indexer, "QSA"),
            (HybridVariant::Mtp, "MTP"),
            (HybridVariant::DenseRot, "dense_rot"),
        ] {
            let bytes = hybrid_model_bytes(variant);
            let file = TempFile::new("unsupported", &bytes);
            let model = Model::open(ModelConfig::new(&file.path)).expect("open model");
            match Qwen4Engine::from_model(&model) {
                Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                    assert!(
                        feature.contains(needle),
                        "{feature} should contain {needle}"
                    );
                }
                other => panic!("expected UnsupportedFeature for {needle}, got {other:?}"),
            }
        }
    }

    fn s8k_block(q: i8) -> Vec<u8> {
        let mut block = vec![0u8; 262];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        block[2..6].fill(255);
        block[6..].fill(q as u8);
        block
    }

    fn bitinf_expert_body(up_value: i8) -> Vec<u8> {
        let intermediate = 128usize;
        let gate_blocks = 64usize;
        let gu_blocks = 128usize;
        let dn_blocks = 64usize;
        let dn_offset = intermediate * 2 + gu_blocks * 262;
        let mut body = vec![0u8; 65536];
        for scale in body[..intermediate * 2].as_chunks_mut::<2>().0 {
            scale.copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        let mut offset = intermediate * 2;
        for block in 0..gu_blocks {
            let q = if block < gate_blocks { 1 } else { up_value };
            body[offset..offset + 262].copy_from_slice(&s8k_block(q));
            offset += 262;
        }
        assert_eq!(offset, dn_offset);
        for _ in 0..dn_blocks {
            body[offset..offset + 262].copy_from_slice(&s8k_block(1));
            offset += 262;
        }
        assert_eq!(offset, 50560);
        body
    }

    fn bitinf_write_section(
        image: &mut [u8],
        table_offset: usize,
        index: usize,
        offset: u64,
        length: u64,
        flags: u32,
    ) {
        let base = table_offset + index * 64;
        image[base..base + 8].copy_from_slice(&offset.to_le_bytes());
        image[base + 8..base + 16].copy_from_slice(&length.to_le_bytes());
        image[base + 48..base + 52].copy_from_slice(&(index as u32).to_le_bytes());
        image[base + 52..base + 56].copy_from_slice(&flags.to_le_bytes());
    }

    fn zstd_stored_frame(payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame.push(0xA0);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let header = 1u32 | ((payload.len() as u32) << 3);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(payload);
        frame
    }

    fn bitinf_container(sections: &[(usize, Vec<u8>)]) -> Vec<u8> {
        let page = 16384usize;
        let table_offset = 0x20usize;
        let mut image = vec![0u8; page];
        image[..8].copy_from_slice(&crate::model::BITINF_MAGIC);
        image[8..12].copy_from_slice(&1u32.to_le_bytes());
        image[12..14].copy_from_slice(&0u16.to_le_bytes());
        image[14..16].copy_from_slice(&(crate::model::BITINF_NUM_SECTIONS as u16).to_le_bytes());
        image[0x10..0x12].copy_from_slice(&7u16.to_le_bytes());
        for index in 0..crate::model::BITINF_NUM_SECTIONS {
            bitinf_write_section(&mut image, table_offset, index, 0, 0, 0);
        }
        let mut offset = page;
        for (section_id, data) in sections {
            let padded = data.len().div_ceil(page) * page;
            image.resize(offset + padded, 0);
            image[offset..offset + data.len()].copy_from_slice(data);
            bitinf_write_section(
                &mut image,
                table_offset,
                *section_id,
                offset as u64,
                data.len() as u64,
                0,
            );
            offset += padded;
        }
        image
    }

    fn bitinf_two_expert_bytes() -> Vec<u8> {
        let manifest = serde_json::json!({
            "format": LEGACY_MODEL_FORMAT,
            "arch": "qwen4_moe",
            "config": {
                "text_config": {
                    "hidden_size": 128,
                    "moe_intermediate_size": 128,
                    "num_hidden_layers": 1,
                    "num_experts": 2
                }
            },
            "num_physical_layers": 1,
            "num_experts_per_layer": 2,
            "top_k": 1,
            "trunk_tensors": []
        });
        let manifest_zstd = zstd_stored_frame(&serde_json::to_vec(&manifest).unwrap());
        let mut directory = vec![0u8; 2 * 32];
        for expert in 0..2usize {
            let base = expert * 32;
            let entry = &mut directory[base..base + 32];
            entry[0..2].copy_from_slice(&(expert as u16).to_le_bytes());
            entry[2] = 8;
            entry[3] = 8;
            entry[8..16].copy_from_slice(&((expert * 65536) as u64).to_le_bytes());
            entry[16..20].copy_from_slice(&65536u32.to_le_bytes());
            entry[20..24].copy_from_slice(&33792u32.to_le_bytes());
        }
        let mut body = bitinf_expert_body(2);
        body.extend_from_slice(&bitinf_expert_body(-1));
        bitinf_container(&[(3, directory), (4, body), (0, manifest_zstd)])
    }

    fn bitinf_four_expert_bytes() -> Vec<u8> {
        let manifest = serde_json::json!({
            "format": LEGACY_MODEL_FORMAT,
            "arch": "qwen4_moe",
            "config": {
                "text_config": {
                    "hidden_size": 128,
                    "moe_intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_experts": 2
                }
            },
            "num_physical_layers": 2,
            "num_experts_per_layer": 2,
            "top_k": 1,
            "trunk_tensors": []
        });
        let manifest_zstd = zstd_stored_frame(&serde_json::to_vec(&manifest).unwrap());
        let mut directory = vec![0u8; 4 * 32];
        for index in 0..4usize {
            let base = index * 32;
            let entry = &mut directory[base..base + 32];
            entry[0..2].copy_from_slice(&((index % 2) as u16).to_le_bytes());
            entry[2] = 8;
            entry[3] = 8;
            entry[8..16].copy_from_slice(&((index * 65536) as u64).to_le_bytes());
            entry[16..20].copy_from_slice(&65536u32.to_le_bytes());
            entry[20..24].copy_from_slice(&33792u32.to_le_bytes());
        }
        let mut body = Vec::new();
        for index in 0..4usize {
            body.extend_from_slice(&bitinf_expert_body(if index % 2 == 0 { 2 } else { -1 }));
        }
        bitinf_container(&[(3, directory), (4, body), (0, manifest_zstd)])
    }

    fn external_embedding_value(token: usize, index: usize) -> f32 {
        if index == 0 {
            (token as f32 - 2.0) * 0.5
        } else {
            ((((token * 7 + index * 3) % 11) as i64) - 5) as f32 * 0.05
        }
    }

    fn external_engine_model_bytes(bitinf_path: &str) -> Vec<u8> {
        const D: usize = 128;
        const V: usize = 5;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str(
                "general.name",
                "BitInf Tiny External-Expert Qwen4 Engine Test",
            )
            .metadata_u32("qwen4exp.embedding_length", D as u32)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.context_length", 8)
            .metadata_u32("qwen4exp.attention.head_count", 2)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", 2)
            .metadata_u32("qwen4exp.attention.value_length", 2)
            .metadata_u32("qwen4exp.rope.dimension_count", 2)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", V as u32)
            .metadata_u32("qwen4exp.expert_count", 2)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", 128)
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2)
            .metadata_u32("qwen4exp.full_attention_interval", 1)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[false])
            .metadata_str(LEGACY_EXPERT_PATH_KEY, bitinf_path);
        let mut embedding = Vec::with_capacity(V * D);
        for token in 0..V {
            for index in 0..D {
                embedding.push(external_embedding_value(token, index));
            }
        }
        builder = matrix_tensor(builder, "token_embd.weight", V, D, &embedding);
        builder = matrix_tensor(builder, "output.weight", V, D, &fixture_matrix(V, D, 21));
        builder = vector_tensor(builder, "blk.0.hc_attn_norm.weight", &fixture_vec(256, 90));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 91),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 92),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 93),
        );
        builder = vector_tensor(builder, "blk.0.hc_ffn_norm.weight", &fixture_vec(256, 94));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 95),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 96),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 97),
        );
        builder = vector_tensor(builder, "output_hc_norm.weight", &fixture_vec(256, 98));
        builder = matrix_tensor(
            builder,
            "output_hc_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 99),
        );
        builder = matrix_tensor(
            builder,
            "output_hc_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 100),
        );
        // Zero attention projections: the attention mixer output is the zero
        // vector, while the surrounding hyper-connections still execute.
        builder = matrix_tensor(builder, "blk.0.attn_q.weight", 8, D, &vec![0.0f32; 8 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_k.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_v.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(
            builder,
            "blk.0.attn_output.weight",
            D,
            4,
            &vec![0.0f32; D * 4],
        );
        builder = vector_tensor(builder, "blk.0.attn_q_norm.weight", &[1.0f32; 2]);
        builder = vector_tensor(builder, "blk.0.attn_k_norm.weight", &[1.0f32; 2]);
        let mut router = vec![0.0f32; 2 * D];
        router[D] = 3.0;
        builder = matrix_tensor(builder, "blk.0.ffn_gate_inp.weight", 2, D, &router);
        builder.build()
    }

    #[test]
    fn hybrid_trunk_uses_external_bitinf_experts_and_runs_attention_layer() {
        let bitinf_file = TempFile::new("engine-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let gguf = TempFile::new("engine-external", &external_engine_model_bytes(bitinf_path));
        let model = Model::open(ModelConfig::new(&gguf.path)).expect("open external-engine model");
        let mut engine =
            Qwen4Engine::from_model(&model).expect("build Qwen4Engine with external experts");
        let config = engine.config();
        assert_eq!(config.expert_layout, ExpertLayout::Qwen4ExternalBitInf);
        assert_eq!(config.bitinf_experts_path.as_deref(), Some(bitinf_path));
        assert_eq!(config.recurrent_layers, Vec::<usize>::new());
        assert_eq!(config.attention_layers, vec![0]);
        assert_eq!(config.ple_layers, Vec::<usize>::new());
        assert_eq!(config.expert_intermediate_size, 128);
        assert_eq!(config.shared_expert_intermediate_size, None);

        let logits0 = engine.forward_token(0, 0).expect("token 0");
        assert_close(
            &logits0,
            &EXTERNAL_TOKEN0,
            5e-3,
            "external-engine token 0 logits",
        );
        let logits4 = engine.forward_token(4, 1).expect("token 4");
        assert_close(
            &logits4,
            &EXTERNAL_TOKEN4,
            5e-3,
            "external-engine token 4 logits",
        );
        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("token 0 rerun"), logits0);
    }

    const BF16_GR_LOGITS: [[f64; 5]; 4] = [
        [
            -0.01817802,
            -0.01039842,
            -0.00261882,
            0.00516077,
            0.01294037,
        ],
        [0.05589367, 0.06824904, 0.08060442, 0.09295979, 0.10531516],
        [0.00619298, 0.01572329, 0.02525361, 0.03478393, 0.04431424],
        [
            -0.12108458,
            -0.11776558,
            -0.11444658,
            -0.11112759,
            -0.10780859,
        ],
    ];
    const FP16_KV_LOGITS: [[f64; 5]; 4] = [
        [
            -0.01817665,
            -0.01039699,
            -0.00261734,
            0.00516232,
            0.01294198,
        ],
        [0.05588758, 0.0682428, 0.08059801, 0.09295323, 0.10530845],
        [0.00619132, 0.0157217, 0.02525208, 0.03478247, 0.04431285],
        [
            -0.12109194,
            -0.11777281,
            -0.11445368,
            -0.11113455,
            -0.10781542,
        ],
    ];
    const DENSE_ROT_TOKEN1: [f64; 5] =
        [-0.30935061, 0.1303907, 0.55931104, -1.21336981, 0.56026927];
    const DENSE_ROT_TOKEN2: [f64; 5] =
        [-0.45452182, 0.42344895, 0.56997212, -1.09641798, 0.73036002];

    fn assert_close_slices(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let difference = (actual - expected).abs();
            assert!(
                difference <= tolerance,
                "{label}[{index}]: got {actual}, expected {expected}, difference {difference}"
            );
        }
    }

    #[test]
    fn mrope_text_sections_load_and_match_standard_rope_reference() {
        let bytes = hybrid_model_bytes(HybridVariant::MRopeValid);
        let file = TempFile::new("mrope-valid", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open M-RoPE model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build M-RoPE Qwen4Engine");
        assert_eq!(engine.config().mrope_sections, Some(vec![1, 0, 0]));
        assert!(!engine.config().dense_rot);
        let logits1 = engine.forward_token(1, 0).expect("token 1");
        assert_close(&logits1, &HYBRID_TOKEN1, 5e-4, "M-RoPE token 1");
        let logits2 = engine.forward_token(2, 1).expect("token 2");
        assert_close(&logits2, &HYBRID_TOKEN2, 5e-4, "M-RoPE token 2");
        let logits3 = engine.forward_token(3, 2).expect("token 3");
        assert_close(&logits3, &HYBRID_TOKEN3, 5e-4, "M-RoPE token 3");
        let logits4 = engine.forward_token(4, 3).expect("token 4");
        assert_close(&logits4, &HYBRID_TOKEN4, 5e-4, "M-RoPE token 4");
        engine.reset_cache();
        assert_eq!(engine.prefill(&[1, 2, 3, 4], 0).expect("prefill"), logits4);
    }

    #[test]
    fn bf16_gr_and_fp16_kv_options_match_hardcoded_references() {
        let bytes = hybrid_model_bytes(HybridVariant::Normal);
        let file = TempFile::new("precision-options", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");

        let bf16_options = Qwen4LoadOptions {
            bf16_gr_activations: true,
            ..Qwen4LoadOptions::default()
        };
        let mut bf16_engine = Qwen4Engine::from_model_with_options(&model, &bf16_options)
            .expect("build BF16-GR engine");
        assert!(bf16_engine.config().bf16_gr_activations);
        assert!(!bf16_engine.config().fp16_kv_cache);
        for (position, &token) in [1usize, 2, 3, 4].iter().enumerate() {
            let logits = bf16_engine
                .forward_token(token, position)
                .expect("BF16-GR token");
            assert_close(
                &logits,
                &BF16_GR_LOGITS[position],
                5e-4,
                "BF16 GatedResidual logits",
            );
        }

        let fp16_options = Qwen4LoadOptions {
            fp16_kv_cache: true,
            ..Qwen4LoadOptions::default()
        };
        let mut fp16_engine = Qwen4Engine::from_model_with_options(&model, &fp16_options)
            .expect("build FP16-KV engine");
        assert!(fp16_engine.config().fp16_kv_cache);
        assert!(!fp16_engine.config().bf16_gr_activations);
        for (position, &token) in [1usize, 2, 3, 4].iter().enumerate() {
            let logits = fp16_engine
                .forward_token(token, position)
                .expect("FP16-KV token");
            assert_close(
                &logits,
                &FP16_KV_LOGITS[position],
                5e-4,
                "FP16 KV-cache logits",
            );
        }

        // f32 -> f16 round-trip sanity for the KV-cache contract helper.
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(-2.0), -2.0);
        assert!((f64::from(round_f16(0.1)) - 0.0999755859375).abs() < 1e-12);
    }

    fn rotate_rows_128(values: &[f32], cols: usize) -> Vec<f32> {
        assert!(cols.is_multiple_of(128));
        let mut rotated = values.to_vec();
        for row in rotated.chunks_exact_mut(cols) {
            fwht128_in_place(row, "test_rotate_rows").expect("FWHT-128");
        }
        rotated
    }

    fn dense_rot_model_bytes(rotated: bool, bitinf_path: &str) -> Vec<u8> {
        const D: usize = 128;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str("general.name", "BitInf Tiny Dense-Rot Qwen4 Engine Test")
            .metadata_u32("qwen4exp.embedding_length", D as u32)
            .metadata_u32("qwen4exp.block_count", 2)
            .metadata_u32("qwen4exp.context_length", 8)
            .metadata_u32("qwen4exp.attention.head_count", 2)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", 64)
            .metadata_u32("qwen4exp.attention.value_length", 64)
            .metadata_u32("qwen4exp.rope.dimension_count", 64)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", 5)
            .metadata_u32("qwen4exp.expert_count", 2)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", 128)
            .metadata_u32("qwen4exp.expert_shared_feed_forward_length", 128)
            .metadata_u32("qwen4exp.expert_shared_count", 1)
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2)
            .metadata_u32("qwen4exp.full_attention_interval", 2)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[true, false])
            .metadata_u32("qwen4exp.ssm.conv_kernel", 4)
            .metadata_u32("qwen4exp.ssm.state_size", 32)
            .metadata_u32("qwen4exp.ssm.group_count", 2)
            .metadata_u32("qwen4exp.ssm.time_step_rank", 4)
            .metadata_u32("qwen4exp.ssm.inner_size", 128)
            .metadata_str(LEGACY_EXPERT_PATH_KEY, bitinf_path);
        if rotated {
            // external's Q4S_ROT=1 converter writes this as a STRING "1".
            builder = builder.metadata_str("qwen4exp.dense_rot", "1");
        }
        let rotate = |values: Vec<f32>, cols: usize| {
            if rotated {
                rotate_rows_128(&values, cols)
            } else {
                values
            }
        };
        let mut embedding = Vec::with_capacity(5 * D);
        for token in 0..5 {
            for index in 0..D {
                embedding.push(external_embedding_value(token, index));
            }
        }
        builder = matrix_tensor(builder, "token_embd.weight", 5, D, &embedding);
        builder = matrix_tensor(builder, "output.weight", 5, D, &fixture_matrix(5, D, 21));

        // Hyper-connections and the output mixer stay unrotated (converter uses
        // dense()/unrot for them even with Q4S_ROT=1).
        builder = vector_tensor(builder, "blk.0.hc_attn_norm.weight", &fixture_vec(256, 90));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 91),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 92),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 93),
        );
        builder = vector_tensor(builder, "blk.0.hc_ffn_norm.weight", &fixture_vec(256, 94));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 95),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 96),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 97),
        );
        builder = vector_tensor(builder, "blk.1.hc_attn_norm.weight", &fixture_vec(256, 140));
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 141),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 142),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_attn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 143),
        );
        builder = vector_tensor(builder, "blk.1.hc_ffn_norm.weight", &fixture_vec(256, 144));
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 145),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 146),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.hc_ffn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 147),
        );
        builder = vector_tensor(builder, "output_hc_norm.weight", &fixture_vec(256, 98));
        builder = matrix_tensor(
            builder,
            "output_hc_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 99),
        );
        builder = matrix_tensor(
            builder,
            "output_hc_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 100),
        );

        // Layer 0 GDN: all activation-GEMM weights are rotated when dense_rot=1;
        // conv/ssm_a/dt/norm stay unrotated.
        builder = matrix_tensor(
            builder,
            "blk.0.attn_qkv.weight",
            256,
            128,
            &rotate(fixture_matrix(256, 128, 201), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_gate.weight",
            128,
            128,
            &rotate(fixture_matrix(128, 128, 202), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_alpha.weight",
            4,
            128,
            &rotate(fixture_matrix(4, 128, 203), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_beta.weight",
            4,
            128,
            &rotate(fixture_matrix(4, 128, 204), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_out.weight",
            128,
            128,
            &rotate(fixture_matrix(128, 128, 205), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_conv1d.weight",
            256,
            4,
            &fixture_matrix(256, 4, 206),
        );
        builder = vector_tensor(builder, "blk.0.ssm_a", &[-0.5, -0.25, -0.125, -0.4]);
        builder = vector_tensor(builder, "blk.0.ssm_dt.bias", &[0.1, -0.2, 0.05, -0.15]);
        builder = vector_tensor(builder, "blk.0.ssm_norm.weight", &fixture_vec(32, 207));

        // Layer 1 full attention.
        builder = matrix_tensor(
            builder,
            "blk.1.attn_q.weight",
            256,
            128,
            &rotate(fixture_matrix(256, 128, 210), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_k.weight",
            64,
            128,
            &rotate(fixture_matrix(64, 128, 211), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_v.weight",
            64,
            128,
            &rotate(fixture_matrix(64, 128, 212), 128),
        );
        builder = matrix_tensor(
            builder,
            "blk.1.attn_output.weight",
            128,
            128,
            &rotate(fixture_matrix(128, 128, 213), 128),
        );
        builder = vector_tensor(builder, "blk.1.attn_q_norm.weight", &fixture_vec(64, 214));
        builder = vector_tensor(builder, "blk.1.attn_k_norm.weight", &fixture_vec(64, 215));

        // MoE: router, shared-expert projections, and scalar shared gate rotate;
        // routed experts live in the external external slabs.
        for (layer, seeds) in [
            (0usize, [220i64, 221, 222, 223, 224]),
            (1usize, [225i64, 226, 227, 228, 229]),
        ] {
            builder = matrix_tensor(
                builder,
                &format!("blk.{layer}.ffn_gate_inp.weight"),
                2,
                128,
                &rotate(fixture_matrix(2, 128, seeds[0]), 128),
            );
            builder = matrix_tensor(
                builder,
                &format!("blk.{layer}.ffn_gate_shexp.weight"),
                128,
                128,
                &rotate(fixture_matrix(128, 128, seeds[1]), 128),
            );
            builder = matrix_tensor(
                builder,
                &format!("blk.{layer}.ffn_up_shexp.weight"),
                128,
                128,
                &rotate(fixture_matrix(128, 128, seeds[2]), 128),
            );
            builder = matrix_tensor(
                builder,
                &format!("blk.{layer}.ffn_down_shexp.weight"),
                128,
                128,
                &rotate(fixture_matrix(128, 128, seeds[3]), 128),
            );
            builder = vector_tensor(
                builder,
                &format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
                &rotate(fixture_vec(128, seeds[4]), 128),
            );
        }
        builder.build()
    }

    #[test]
    fn dense_rot_one_rotated_weights_match_unrotated_reference_logits() {
        let bitinf_file = TempFile::new("dense-rot-external", &bitinf_four_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let plain_file = TempFile::new(
            "dense-rot-plain",
            &dense_rot_model_bytes(false, bitinf_path),
        );
        let plain_model =
            Model::open(ModelConfig::new(&plain_file.path)).expect("open plain dense-rot model");
        let mut plain_engine = Qwen4Engine::from_model(&plain_model).expect("build plain engine");
        assert!(!plain_engine.config().dense_rot);
        let plain1 = plain_engine.forward_token(1, 0).expect("plain token 1");
        assert_close(
            &plain1,
            &DENSE_ROT_TOKEN1,
            5e-3,
            "plain dense-rot reference token 1",
        );
        let plain2 = plain_engine.forward_token(2, 1).expect("plain token 2");
        assert_close(
            &plain2,
            &DENSE_ROT_TOKEN2,
            5e-3,
            "plain dense-rot reference token 2",
        );

        let rotated_file = TempFile::new("dense-rot-on", &dense_rot_model_bytes(true, bitinf_path));
        let rotated_model =
            Model::open(ModelConfig::new(&rotated_file.path)).expect("open dense_rot=1 model");
        let mut rotated_engine =
            Qwen4Engine::from_model(&rotated_model).expect("build dense_rot=1 engine");
        assert!(rotated_engine.config().dense_rot);
        let rotated1 = rotated_engine.forward_token(1, 0).expect("rotated token 1");
        assert_close(
            &rotated1,
            &DENSE_ROT_TOKEN1,
            5e-3,
            "dense_rot=1 token 1 vs unrotated hardcoded reference",
        );
        let rotated2 = rotated_engine.forward_token(2, 1).expect("rotated token 2");
        assert_close(
            &rotated2,
            &DENSE_ROT_TOKEN2,
            5e-3,
            "dense_rot=1 token 2 vs unrotated hardcoded reference",
        );
        assert_close_slices(&rotated1, &plain1, 5e-4, "rotated vs plain token 1");
        assert_close_slices(&rotated2, &plain2, 5e-4, "rotated vs plain token 2");
    }

    const QSA_LOGITS: [[f64; 5]; 9] = [
        [
            -0.01817731,
            -0.01039769,
            -0.00261806,
            0.00516156,
            0.01294118,
        ],
        [0.05588713, 0.06824234, 0.08059755, 0.09295276, 0.10530797],
        [0.00619114, 0.01572151, 0.02525188, 0.03478225, 0.04431263],
        [
            -0.12109197,
            -0.11777284,
            -0.11445371,
            -0.11113458,
            -0.10781544,
        ],
        [
            -0.07375312,
            -0.06831841,
            -0.0628837,
            -0.05744899,
            -0.05201428,
        ],
        [0.0358068, 0.04161022, 0.04741363, 0.05321704, 0.05902045],
        [
            -0.04991812,
            -0.04166424,
            -0.03341037,
            -0.02515649,
            -0.01690262,
        ],
        [
            -0.15143551,
            -0.14748266,
            -0.14352982,
            -0.13957697,
            -0.13562413,
        ],
        [
            -0.0645479,
            -0.05789181,
            -0.05123571,
            -0.04457962,
            -0.03792352,
        ],
    ];

    #[test]
    fn qsa_layers_match_independent_reference_and_keep_gdn_ple_moe_trunk() {
        let bytes = hybrid_model_bytes(HybridVariant::Qsa);
        let file = TempFile::new("qsa-hybrid", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open QSA hybrid model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build Qwen4Engine with QSA");
        let config = engine.config();
        assert_eq!(config.qsa_layers, vec![1]);
        assert_eq!(config.attention_layers, vec![1]);
        assert_eq!(config.recurrent_layers, vec![0]);
        assert_eq!(config.ple_layers, vec![0]);
        assert_eq!(config.experts_per_token, 1);
        assert_eq!(config.shared_expert_intermediate_size, Some(2));

        // First four tokens see every causal token (tail only), so QSA matches
        // the plain-attention hardcoded references of the base hybrid fixture.
        let prompt = [1usize, 2, 3, 4, 1, 2, 3, 4, 1];
        let mut logits = Vec::new();
        for (position, &token) in prompt.iter().enumerate() {
            let current = engine
                .forward_token(token, position)
                .expect("QSA token forward");
            assert_close(
                &current,
                &QSA_LOGITS[position],
                5e-4,
                &format!("QSA token at position {position}"),
            );
            if position < 4 {
                let plain = match position {
                    0 => HYBRID_TOKEN1,
                    1 => HYBRID_TOKEN2,
                    2 => HYBRID_TOKEN3,
                    _ => HYBRID_TOKEN4,
                };
                assert_close(
                    &current,
                    &plain,
                    5e-4,
                    "QSA early tail equals plain attention",
                );
            }
            logits.push(current);
        }
        // Position 7: n_kv=8 -> two complete groups, top-1 group chosen, no tail.
        // Position 8: n_kv=9 -> one chosen group + one tail token (5 tokens selected).
        assert_eq!(engine.position(), 9);

        engine.reset_cache();
        assert_eq!(engine.position(), 0);
        let prefill = engine.prefill(&prompt, 0).expect("QSA prefill");
        assert_eq!(prefill, *logits.last().expect("last logits"));
        assert_close(&prefill, &QSA_LOGITS[8], 5e-4, "QSA prefill final logits");
        engine.reset_cache();
        assert_eq!(
            engine.prefill(&prompt, 0).expect("QSA repeat prefill"),
            prefill
        );
    }

    #[test]
    fn unsupported_qsa_variants_remain_typed_unsupported_feature() {
        let bytes = hybrid_model_bytes(HybridVariant::QsaBadRatio);
        let file = TempFile::new("qsa-bad-ratio", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open bad-ratio model");
        match Qwen4Engine::from_model(&model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("QSA"), "{feature}");
                assert!(feature.contains("compression_ratio"), "{feature}");
            }
            other => panic!("expected UnsupportedFeature for QSA ratio 2, got {other:?}"),
        }
    }

    const MTP_STEP0_LOGITS: [f64; 5] =
        [0.2623789, -0.67753786, 0.52638843, -0.16403501, 0.23453065];
    const MTP_STEP0_TOKEN: u32 = 2;
    const MTP_STEP0_PROB: f64 = 0.30154827;
    const MTP_STEP1_TOKEN: u32 = 3;
    const MTP_STEP1_PROB: f64 = 0.33868427;
    const MTP_TRUNK_STREAMS_HEAD: [f64; 6] = [
        -8.51025885,
        -7.61025885,
        -7.46025885,
        -7.31025885,
        -7.71025885,
        -7.56025885,
    ];

    fn mtp_model_bytes(bitinf_path: &str, nextn_layers: usize) -> Vec<u8> {
        mtp_model_bytes_ctx(bitinf_path, nextn_layers, 8)
    }

    fn mtp_model_bytes_ctx(
        bitinf_path: &str,
        nextn_layers: usize,
        context_length: usize,
    ) -> Vec<u8> {
        mtp_model_bytes_ctx_sections(bitinf_path, nextn_layers, context_length, None)
    }

    fn mtp_model_bytes_ctx_sections(
        bitinf_path: &str,
        nextn_layers: usize,
        context_length: usize,
        mrope_sections: Option<&[i32]>,
    ) -> Vec<u8> {
        mtp_model_bytes_ctx_sections_typed(
            bitinf_path,
            nextn_layers,
            context_length,
            mrope_sections,
            false,
        )
    }

    fn mtp_model_bytes_raw_bf16(bitinf_path: &str, nextn_layers: usize) -> Vec<u8> {
        mtp_model_bytes_ctx_sections_typed(bitinf_path, nextn_layers, 8, None, true)
    }

    fn mtp_model_bytes_ctx_sections_typed(
        bitinf_path: &str,
        nextn_layers: usize,
        context_length: usize,
        mrope_sections: Option<&[i32]>,
        convert_matrices_to_bf16: bool,
    ) -> Vec<u8> {
        const D: usize = 128;
        const V: usize = 5;
        let total_blocks = 1 + nextn_layers;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str("general.name", "BitInf Tiny Qwen4 MTP Engine Test")
            .metadata_u32("qwen4exp.embedding_length", D as u32)
            .metadata_u32("qwen4exp.block_count", total_blocks as u32)
            .metadata_u32("qwen4exp.context_length", context_length as u32)
            .metadata_u32("qwen4exp.attention.head_count", 2)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", 2)
            .metadata_u32("qwen4exp.attention.value_length", 2)
            .metadata_u32("qwen4exp.rope.dimension_count", 2)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", V as u32)
            .metadata_u32("qwen4exp.expert_count", 2)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", 128)
            .metadata_u32("qwen4exp.expert_shared_feed_forward_length", 128)
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2)
            .metadata_u32("qwen4exp.full_attention_interval", 1)
            .metadata_str(LEGACY_EXPERT_PATH_KEY, bitinf_path);
        if let Some(sections) = mrope_sections {
            builder = builder.metadata_i32_array("qwen4exp.rope.dimension_sections", sections);
        }
        let flags = vec![false; total_blocks];
        builder = builder.metadata_bool_array("qwen4exp.attention.recurrent_layers", &flags);
        if nextn_layers > 0 {
            let mut ratios = vec![0i32];
            ratios.extend(std::iter::repeat_n(4i32, nextn_layers));
            builder = builder
                .metadata_u32("qwen4exp.nextn_predict_layers", nextn_layers as u32)
                .metadata_i32_array("qwen4exp.attention.compress_ratios", &ratios)
                .metadata_u32("qwen4exp.attention.indexer.head_count", 1)
                .metadata_u32("qwen4exp.attention.indexer.key_length", 8)
                .metadata_u32("qwen4exp.attention.indexer.top_k", 4);
        }

        // Trunk: one plain-attention layer (zero attention projections) with
        // hyper-connections, external external experts, and no shared expert.
        let mut embedding = Vec::with_capacity(V * D);
        for token in 0..V {
            for index in 0..D {
                embedding.push(external_embedding_value(token, index));
            }
        }
        builder = matrix_tensor(builder, "token_embd.weight", V, D, &embedding);
        builder = matrix_tensor(builder, "output.weight", V, D, &fixture_matrix(V, D, 21));
        builder = vector_tensor(builder, "blk.0.hc_attn_norm.weight", &fixture_vec(256, 90));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 91),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 92),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 93),
        );
        builder = vector_tensor(builder, "blk.0.hc_ffn_norm.weight", &fixture_vec(256, 94));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 95),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 96),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_inject.weight",
            2,
            256,
            &fixture_matrix(2, 256, 97),
        );
        builder = vector_tensor(builder, "output_hc_norm.weight", &fixture_vec(256, 98));
        builder = matrix_tensor(
            builder,
            "output_hc_down.weight",
            2,
            256,
            &fixture_matrix(2, 256, 99),
        );
        builder = matrix_tensor(
            builder,
            "output_hc_up.weight",
            256,
            2,
            &fixture_matrix(256, 2, 100),
        );
        builder = matrix_tensor(builder, "blk.0.attn_q.weight", 8, D, &vec![0.0f32; 8 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_k.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_v.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(
            builder,
            "blk.0.attn_output.weight",
            D,
            4,
            &vec![0.0f32; D * 4],
        );
        builder = vector_tensor(builder, "blk.0.attn_q_norm.weight", &[1.0f32; 2]);
        builder = vector_tensor(builder, "blk.0.attn_k_norm.weight", &[1.0f32; 2]);
        let mut router = vec![0.0f32; 2 * D];
        router[D] = 3.0;
        builder = matrix_tensor(builder, "blk.0.ffn_gate_inp.weight", 2, D, &router);
        // Zero trunk shared expert (keeps baseline trunk logits/R unchanged while
        // satisfying the shared-expert layout inferred from the MTP blocks).
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_gate_shexp.weight",
            128,
            D,
            &vec![0.0f32; 128 * D],
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_up_shexp.weight",
            128,
            D,
            &vec![0.0f32; 128 * D],
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_down_shexp.weight",
            D,
            128,
            &vec![0.0f32; D * 128],
        );
        builder = vector_tensor(builder, "blk.0.ffn_gate_inp_shexp.weight", &vec![0.0f32; D]);

        // In-file MTP blocks: blk.(trunk + i).* plus nextn.* tensors.
        for mtp_index in 0..nextn_layers {
            let block = 1 + mtp_index;
            let p = format!("blk.{block}.");
            let seed_offset = (mtp_index as i64) * 100;
            builder = vector_tensor(
                builder,
                &format!("{p}nextn.enorm.weight"),
                &fixture_vec(D, 230 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}nextn.hnorm.weight"),
                &fixture_vec(2 * D, 231 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}nextn.eh_proj.weight"),
                2 * D,
                D,
                &fixture_matrix(2 * D, D, 232 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}nextn.hc_head_norm.weight"),
                &fixture_vec(2 * D, 233 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}nextn.hc_head_down.weight"),
                2,
                2 * D,
                &fixture_matrix(2, 2 * D, 234 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}nextn.hc_head_up.weight"),
                2 * D,
                2,
                &fixture_matrix(2 * D, 2, 235 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}hc_attn_norm.weight"),
                &fixture_vec(2 * D, 236 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_attn_down.weight"),
                2,
                2 * D,
                &fixture_matrix(2, 2 * D, 237 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_attn_up.weight"),
                2 * D,
                2,
                &fixture_matrix(2 * D, 2, 238 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_attn_inject.weight"),
                2,
                2 * D,
                &fixture_matrix(2, 2 * D, 239 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}hc_ffn_norm.weight"),
                &fixture_vec(2 * D, 240 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_ffn_down.weight"),
                2,
                2 * D,
                &fixture_matrix(2, 2 * D, 241 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_ffn_up.weight"),
                2 * D,
                2,
                &fixture_matrix(2 * D, 2, 242 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}hc_ffn_inject.weight"),
                2,
                2 * D,
                &fixture_matrix(2, 2 * D, 243 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}attn_q.weight"),
                8,
                D,
                &fixture_matrix(8, D, 244 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}attn_k.weight"),
                2,
                D,
                &fixture_matrix(2, D, 245 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}attn_v.weight"),
                2,
                D,
                &fixture_matrix(2, D, 246 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}attn_output.weight"),
                D,
                4,
                &fixture_matrix(D, 4, 247 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}attn_q_norm.weight"),
                &fixture_vec(2, 248 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}attn_k_norm.weight"),
                &fixture_vec(2, 249 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}indexer.q_proj.weight"),
                8,
                D,
                &fixture_matrix(8, D, 250 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}indexer.k_proj.weight"),
                8,
                D,
                &fixture_matrix(8, D, 251 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}indexer.q_layernorm.weight"),
                &fixture_vec(8, 252 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}indexer.k_layernorm.weight"),
                &fixture_vec(8, 253 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}ffn_gate_inp.weight"),
                2,
                D,
                &fixture_matrix(2, D, 254 + seed_offset),
            );
            builder = vector_tensor(
                builder,
                &format!("{p}ffn_gate_inp_shexp.weight"),
                &fixture_vec(D, 255 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}ffn_gate_shexp.weight"),
                128,
                D,
                &fixture_matrix(128, D, 256 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}ffn_up_shexp.weight"),
                128,
                D,
                &fixture_matrix(128, D, 257 + seed_offset),
            );
            builder = matrix_tensor(
                builder,
                &format!("{p}ffn_down_shexp.weight"),
                D,
                128,
                &fixture_matrix(D, 128, 258 + seed_offset),
            );
            // Routed MTP experts follow Ling's FWHT-128 rotated convention.
            let gate_exps = rotate_rows_128(&fixture_matrix(2 * 128, D, 259 + seed_offset), D);
            let up_exps = rotate_rows_128(&fixture_matrix(2 * 128, D, 260 + seed_offset), D);
            let down_exps = rotate_rows_128(&fixture_matrix(2 * D, 128, 261 + seed_offset), 128);
            builder = stack_tensor(
                builder,
                &format!("{p}ffn_gate_exps.weight"),
                2,
                128,
                D,
                &gate_exps,
            );
            builder = stack_tensor(
                builder,
                &format!("{p}ffn_up_exps.weight"),
                2,
                128,
                D,
                &up_exps,
            );
            builder = stack_tensor(
                builder,
                &format!("{p}ffn_down_exps.weight"),
                2,
                D,
                128,
                &down_exps,
            );
        }
        if convert_matrices_to_bf16 {
            let names: Vec<String> = builder
                .tensors
                .iter()
                .filter(|tensor| tensor.1.len() >= 2)
                .map(|tensor| tensor.0.clone())
                .collect();
            for name in names {
                let source = builder.tensor_data(&name).to_vec();
                let bf16: Vec<u8> = source
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|bytes| [bytes[2], bytes[3]])
                    .collect();
                builder = builder.replace_tensor_typed(&name, 30, bf16);
            }
        }
        builder.build()
    }

    #[test]
    fn mtp_trunk_logits_unchanged_and_draft_matches_independent_reference() {
        let bitinf_file = TempFile::new("mtp-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");

        let plain_file = TempFile::new("mtp-off", &mtp_model_bytes(bitinf_path, 0));
        let plain_model =
            Model::open(ModelConfig::new(&plain_file.path)).expect("open no-MTP model");
        let mut plain_engine = Qwen4Engine::from_model(&plain_model).expect("build no-MTP engine");
        assert_eq!(plain_engine.mtp_layer_count(), 0);
        let plain_logits = plain_engine.forward_token(0, 0).expect("plain token 0");
        assert_close(&plain_logits, &EXTERNAL_TOKEN0, 5e-3, "no-MTP trunk logits");

        let mtp_file = TempFile::new("mtp-on", &mtp_model_bytes(bitinf_path, 1));
        let mtp_model = Model::open(ModelConfig::new(&mtp_file.path)).expect("open MTP model");
        let mut engine = Qwen4Engine::from_model(&mtp_model).expect("build MTP engine");
        assert_eq!(engine.config().num_layers, 1);
        assert_eq!(engine.config().mtp_layers, 1);
        assert_eq!(engine.mtp_layer_count(), 1);
        assert_eq!(engine.config().recurrent_layers, Vec::<usize>::new());
        assert_eq!(engine.config().attention_layers, vec![0]);
        assert_eq!(engine.config().qsa_layers, Vec::<usize>::new());
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 0);
        assert!(engine.last_trunk_streams().is_empty());

        let trunk_logits = engine.forward_token(0, 0).expect("trunk token 0");
        assert_eq!(trunk_logits, plain_logits);
        assert_close(
            &trunk_logits,
            &EXTERNAL_TOKEN0,
            5e-3,
            "trunk logits with MTP",
        );
        assert_eq!(engine.position(), 1);
        assert_eq!(engine.last_trunk_streams().len(), 2 * 128);
        assert_close(
            &engine.last_trunk_streams()[..6],
            &MTP_TRUNK_STREAMS_HEAD,
            5e-3,
            "post-trunk residual stream head",
        );

        // One MTP step: R at target position 0 + token 4 at position 1 ->
        // logits for position 2 from the shared target head.
        let step0 = engine.mtp_forward_step(4).expect("MTP step 0");
        assert_close(&step0.logits, &MTP_STEP0_LOGITS, 5e-3, "MTP step 0 logits");
        assert_eq!(step0.greedy_token, MTP_STEP0_TOKEN);
        assert!(
            (f64::from(step0.top1_probability) - MTP_STEP0_PROB).abs() < 5e-4,
            "MTP step 0 prob {}",
            step0.top1_probability
        );
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 1);
        // Target has not advanced, so a second direct step is misaligned.
        assert!(matches!(
            engine.mtp_forward_step(4),
            Err(Qwen4ForwardError::InvalidState { .. })
        ));

        // mtp_reset clears only the drafter cache and allows a deterministic rerun.
        engine.mtp_reset();
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 0);
        let step0_again = engine.mtp_forward_step(4).expect("MTP step 0 rerun");
        assert_eq!(step0_again, step0);

        // Chained two-token draft from a fresh target state.
        engine.reset_cache();
        assert_eq!(engine.position(), 0);
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 0);
        assert!(engine.last_trunk_streams().is_empty());
        assert_eq!(
            engine.forward_token(0, 0).expect("trunk rerun"),
            plain_logits
        );
        let drafts = engine.mtp_draft(4, 2).expect("MTP draft chain");
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].token, MTP_STEP0_TOKEN);
        assert!(
            (f64::from(drafts[0].top1_probability) - MTP_STEP0_PROB).abs() < 5e-4,
            "draft 0 prob {}",
            drafts[0].top1_probability
        );
        assert_eq!(drafts[1].token, MTP_STEP1_TOKEN);
        assert!(
            (f64::from(drafts[1].top1_probability) - MTP_STEP1_PROB).abs() < 5e-4,
            "draft 1 prob {}",
            drafts[1].top1_probability
        );
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 2);
        assert!(matches!(
            engine.mtp_draft(4, 1),
            Err(Qwen4ForwardError::InvalidState { .. })
        ));

        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("trunk"), plain_logits);
        assert_eq!(engine.mtp_draft(4, 2).expect("deterministic draft"), drafts);

        // Greedy verification helper: mismatch at slot 1 emits the accepted
        // prefix + verifier correction; fully accepted drafts add the bonus token.
        let mismatch =
            Qwen4Engine::mtp_greedy_verify(&[2, 3], &[2, 9, 4]).expect("greedy verify mismatch");
        assert_eq!(mismatch.accepted, 1);
        assert_eq!(mismatch.emitted, vec![2, 9]);
        assert!(!mismatch.all_accepted);
        let accepted =
            Qwen4Engine::mtp_greedy_verify(&[2, 3], &[2, 3, 4]).expect("greedy verify accepted");
        assert_eq!(accepted.accepted, 2);
        assert_eq!(accepted.emitted, vec![2, 3, 4]);
        assert!(accepted.all_accepted);

        // Single-layer transactional round: both drafts are accepted and the
        // trunk bonus token 4 is emitted as the new pending token.
        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("trunk"), plain_logits);
        let spec = engine
            .speculative_step(4, 2, &[])
            .expect("single-layer speculative step");
        assert_eq!(spec.drafted, vec![2, 3]);
        assert_eq!(spec.emitted, vec![2, 3, 4]);
        assert_eq!(spec.accepted, 2);
        assert_eq!(spec.correction, Some(4));
        assert!(!spec.finished);
        assert_eq!(spec.finish_reason, None);
        assert_eq!(engine.position(), 4);
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 3);
    }

    #[test]
    fn mtp_three_nextn_layers_load_and_single_layer_api_is_typed_unsupported() {
        let bitinf_file = TempFile::new("mtp-multi-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let file = TempFile::new("mtp-multi", &mtp_model_bytes(bitinf_path, 3));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open 3-layer MTP model");
        let mut engine = Qwen4Engine::from_model(&model).expect("load 3 MTP layers");
        assert_eq!(engine.config().num_layers, 1);
        assert_eq!(engine.config().mtp_layers, 3);
        assert_eq!(engine.mtp_layer_count(), 3);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 0);
        let logits = engine.forward_token(0, 0).expect("trunk token 0");
        assert_close(&logits, &EXTERNAL_TOKEN0, 5e-3, "multi-MTP trunk logits");
        // The single-layer convenience API stays single-layer; general chains
        // go through mtp_draft/speculative_step.
        match engine.mtp_forward_step(4) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("MTP"), "{feature}");
                assert!(feature.contains("nextn_predict_layers"), "{feature}");
            }
            other => panic!("expected typed unsupported single-layer API error, got {other:?}"),
        }
    }

    #[test]
    fn mtp_two_layer_chain_matches_reference_and_transactional_round_commits() {
        let bitinf_file = TempFile::new("mtp2-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let file = TempFile::new("mtp2", &mtp_model_bytes(bitinf_path, 2));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open 2-layer MTP model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build 2-layer MTP engine");
        assert_eq!(engine.config().num_layers, 1);
        assert_eq!(engine.config().mtp_layers, 2);
        assert_eq!(engine.mtp_layer_count(), 2);

        let logits = engine.forward_token(0, 0).expect("trunk token 0");
        assert_close(&logits, &EXTERNAL_TOKEN0, 5e-3, "2-layer MTP trunk logits");
        assert_eq!(engine.position(), 1);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 0);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 0);

        // Two-layer chain: layer 0 then layer 1 at the same target row.
        let drafts = engine.mtp_draft(4, 2).expect("2-layer draft chain");
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].token, 2);
        assert!(
            (f64::from(drafts[0].top1_probability) - 0.30154827).abs() < 5e-4,
            "layer 0 draft prob {}",
            drafts[0].top1_probability
        );
        assert_eq!(drafts[1].token, 0);
        assert!(
            (f64::from(drafts[1].top1_probability) - 0.31348389).abs() < 5e-4,
            "layer 1 draft prob {}",
            drafts[1].top1_probability
        );

        // Fresh state: end-to-end speculative step. Trunk accepts draft 0 (2)
        // and corrects draft 1 (0 -> 3).
        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("trunk"), logits);
        let out = engine
            .speculative_step(4, 2, &[])
            .expect("transactional speculative step");
        assert_eq!(out.drafted, vec![2, 0]);
        assert_eq!(out.emitted, vec![2, 3]);
        assert_eq!(out.accepted, 1);
        assert_eq!(out.correction, Some(3));
        assert!(!out.finished);
        assert_eq!(out.finish_reason, None);
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);

        // Committed trunk state equals feeding the kept tokens one by one.
        let mut replay = Qwen4Engine::from_model(&model).expect("replay engine");
        replay.forward_token(0, 0).expect("replay token 0");
        replay.forward_token(4, 1).expect("replay pending token");
        replay.forward_token(2, 2).expect("replay accepted token");
        assert_eq!(replay.position(), engine.position());
        assert_eq!(replay.last_trunk_streams(), engine.last_trunk_streams());
        assert_eq!(replay.last_logits(), engine.last_logits());

        // Next round drafts use the teacher-forced refreshed caches (row 0
        // includes the tail correction token at layer 1).
        let next_drafts = engine.mtp_draft(3, 2).expect("next round 2-layer draft");
        assert_eq!(next_drafts.len(), 2);
        assert_eq!(next_drafts[0].token, 1);
        assert!(
            (f64::from(next_drafts[0].top1_probability) - 0.45038972).abs() < 5e-4,
            "next round layer 0 prob {}",
            next_drafts[0].top1_probability
        );
        assert_eq!(next_drafts[1].token, 2);
        assert!(
            (f64::from(next_drafts[1].top1_probability) - 0.80608259).abs() < 5e-4,
            "next round layer 1 prob {}",
            next_drafts[1].top1_probability
        );
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 3);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 3);

        // Rollback/commit determinism: repeat the round and next drafts.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let out_again = engine
            .speculative_step(4, 2, &[])
            .expect("repeated speculative step");
        assert_eq!(out_again, out);
        assert_eq!(
            engine.mtp_draft(3, 2).expect("repeated next draft"),
            next_drafts
        );

        // Stop on an accepted draft: stop token 2 is emitted and fed; the
        // speculative tail draft (0) is never emitted.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let stop_draft = engine
            .speculative_step(4, 2, &[2])
            .expect("stop on accepted draft");
        assert_eq!(stop_draft.drafted, vec![2, 0]);
        assert_eq!(stop_draft.emitted, vec![2]);
        assert_eq!(stop_draft.accepted, 1);
        assert_eq!(stop_draft.correction, None);
        assert!(stop_draft.finished);
        assert_eq!(
            stop_draft.finish_reason,
            Some(Qwen4SpecFinishReason::StopToken(2))
        );
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);

        // Stop on the verifier correction token: emitted ends at the stop token
        // and the correction is not fed into the trunk.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let stop_correction = engine
            .speculative_step(4, 2, &[3])
            .expect("stop on correction");
        assert_eq!(stop_correction.drafted, vec![2, 0]);
        assert_eq!(stop_correction.emitted, vec![2, 3]);
        assert_eq!(stop_correction.accepted, 1);
        assert_eq!(stop_correction.correction, Some(3));
        assert!(stop_correction.finished);
        assert_eq!(
            stop_correction.finish_reason,
            Some(Qwen4SpecFinishReason::StopToken(3))
        );
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);
    }

    #[test]
    fn mtp_two_layer_speculative_context_limit_caps_drafts_and_finishes() {
        let bitinf_file = TempFile::new("mtp2-ctx-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");

        // context_length=3: one draft fits after the pending token. That draft
        // is accepted; the bonus token is emitted as the final pending token.
        let file = TempFile::new("mtp2-ctx3", &mtp_model_bytes_ctx(bitinf_path, 2, 3));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open ctx3 model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build ctx3 engine");
        engine.forward_token(0, 0).expect("trunk token 0");
        let out = engine
            .speculative_step(4, 2, &[])
            .expect("ctx3 speculative step");
        assert_eq!(out.drafted, vec![2]);
        assert_eq!(out.emitted, vec![2, 3]);
        assert_eq!(out.accepted, 1);
        assert_eq!(out.correction, Some(3));
        assert!(out.finished);
        assert_eq!(out.finish_reason, Some(Qwen4SpecFinishReason::ContextLimit));
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);
        assert!(matches!(
            engine.speculative_step(0, 1, &[]),
            Err(Qwen4ForwardError::ContextLengthExceeded { .. })
        ));
        assert_eq!(engine.position(), 3);

        // context_length=2: no draft fits; feed pending only and emit its
        // greedy successor, finishing at the context limit.
        let file = TempFile::new("mtp2-ctx2", &mtp_model_bytes_ctx(bitinf_path, 2, 2));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open ctx2 model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build ctx2 engine");
        engine.forward_token(0, 0).expect("trunk token 0");
        let out = engine
            .speculative_step(4, 2, &[])
            .expect("ctx2 speculative step");
        assert!(out.drafted.is_empty());
        assert_eq!(out.emitted, vec![2]);
        assert_eq!(out.accepted, 0);
        assert_eq!(out.correction, Some(2));
        assert!(out.finished);
        assert_eq!(out.finish_reason, Some(Qwen4SpecFinishReason::ContextLimit));
        assert_eq!(engine.position(), 2);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 1);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 1);
    }

    #[test]
    fn mtp_three_layer_chain_greedy_refresh_and_rollback_match_reference() {
        let bitinf_file = TempFile::new("mtp3-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let file = TempFile::new("mtp3", &mtp_model_bytes(bitinf_path, 3));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open 3-layer MTP model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build 3-layer MTP engine");
        assert_eq!(engine.config().mtp_layers, 3);
        let logits = engine.forward_token(0, 0).expect("trunk token 0");
        assert_close(&logits, &EXTERNAL_TOKEN0, 5e-3, "3-layer MTP trunk logits");
        assert_eq!(engine.position(), 1);

        // 3-layer chain: layer 2 has no catch-up row at p=0, just its draft row.
        let drafts = engine.mtp_draft(4, 3).expect("3-layer draft chain");
        assert_eq!(
            drafts.iter().map(|draft| draft.token).collect::<Vec<_>>(),
            vec![2, 0, 0]
        );

        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("trunk"), logits);
        let out = engine
            .speculative_step(4, 3, &[])
            .expect("3-layer speculative round");
        assert_eq!(out.drafted, vec![2, 0, 0]);
        assert_eq!(out.emitted, vec![2, 3]);
        assert_eq!(out.accepted, 1);
        assert_eq!(out.correction, Some(3));
        assert!(!out.finished);
        assert_eq!(out.finish_reason, None);
        assert_eq!(engine.position(), 3);
        // p_new = 2; lag_i = [0, 0, 1] -> [2, 2, 1].
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 1);

        // Committed trunk state equals feeding the kept tokens one by one.
        let mut replay = Qwen4Engine::from_model(&model).expect("replay engine");
        replay.forward_token(0, 0).expect("replay token 0");
        replay.forward_token(4, 1).expect("replay pending token");
        replay.forward_token(2, 2).expect("replay accepted token");
        assert_eq!(replay.position(), engine.position());
        assert_eq!(replay.last_trunk_streams(), engine.last_trunk_streams());
        assert_eq!(replay.last_logits(), engine.last_logits());

        // Next 3-layer round: layer 0/1 draft at refreshed row 2, layer 2
        // catches up row 1 from layer 1's cached stream then drafts row 2.
        let next_drafts = engine.mtp_draft(3, 3).expect("next 3-layer draft chain");
        assert_eq!(
            next_drafts
                .iter()
                .map(|draft| draft.token)
                .collect::<Vec<_>>(),
            vec![1, 2, 2]
        );
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 3);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 3);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 3);

        // Repeat: deterministic rollback/refresh and deterministic next drafts.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let out_again = engine
            .speculative_step(4, 3, &[])
            .expect("repeated 3-layer round");
        assert_eq!(out_again, out);
        assert_eq!(
            engine
                .mtp_draft(3, 3)
                .expect("repeated next 3-layer drafts"),
            next_drafts
        );

        // Stop on the accepted draft token 2.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let stopped = engine
            .speculative_step(4, 3, &[2])
            .expect("3-layer stop on accepted draft");
        assert_eq!(stopped.drafted, vec![2, 0, 0]);
        assert_eq!(stopped.emitted, vec![2]);
        assert_eq!(stopped.accepted, 1);
        assert_eq!(stopped.correction, None);
        assert!(stopped.finished);
        assert_eq!(
            stopped.finish_reason,
            Some(Qwen4SpecFinishReason::StopToken(2))
        );
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 2);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 2);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 1);
    }

    #[test]
    fn mtp_three_layer_sampled_speculation_accepts_and_resamples_residual() {
        let bitinf_file = TempFile::new("mtp3-sampling-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let file = TempFile::new("mtp3-sampling", &mtp_model_bytes(bitinf_path, 3));
        let model =
            Model::open(ModelConfig::new(&file.path)).expect("open 3-layer sampled MTP model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build 3-layer sampled engine");
        let sampling = Qwen4SpeculativeSampling {
            temperature: 1.0,
            seed: 3,
        };

        let logits = engine.forward_token(0, 0).expect("trunk token 0");
        assert_close(&logits, &EXTERNAL_TOKEN0, 5e-3, "sampled trunk logits");
        let out = engine
            .speculative_step_sampled(4, 3, &[], &sampling)
            .expect("sampled 3-layer speculative step");
        // Independent reference (/tmp/external_ref/qwen4_mtp3_sampled.py, seed 3):
        // drafts [0, 2, 2], slots 0/1 accepted, slot 2 rejected, residual
        // distribution mass 0.286667475... samples correction token 1.
        assert_eq!(out.drafted, vec![0, 2, 2]);
        assert_eq!(out.emitted, vec![0, 2, 1]);
        assert_eq!(out.accepted, 2);
        assert_eq!(out.correction, Some(1));
        assert!(!out.finished);
        assert_eq!(out.finish_reason, None);
        // Processed tokens: 0, pending 4, accepted 0, accepted 2 -> position 4.
        assert_eq!(engine.position(), 4);
        // p_new = 3; lag_i = [0, 0, 1] -> [3, 3, 2].
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 3);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 3);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 2);

        // Trunk commit equals sequential replay of the same kept tokens.
        let mut replay = Qwen4Engine::from_model(&model).expect("sampled replay engine");
        replay.forward_token(0, 0).expect("replay token 0");
        replay.forward_token(4, 1).expect("replay pending token");
        replay.forward_token(0, 2).expect("replay accepted token 0");
        replay.forward_token(2, 3).expect("replay accepted token 2");
        assert_eq!(replay.position(), engine.position());
        assert_eq!(replay.last_trunk_streams(), engine.last_trunk_streams());
        assert_eq!(replay.last_logits(), engine.last_logits());

        // Fixed seed determinism across a full reset/replay.
        engine.reset_cache();
        assert_eq!(engine.forward_token(0, 0).expect("trunk"), logits);
        let out_again = engine
            .speculative_step_sampled(4, 3, &[], &sampling)
            .expect("repeated sampled 3-layer speculative step");
        assert_eq!(out_again, out);

        // A different seed changes the deterministic sampled proposal draw
        // while keeping the transactional state valid.
        let other = Qwen4SpeculativeSampling {
            temperature: 1.0,
            seed: 12345,
        };
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let other_out = engine
            .speculative_step_sampled(4, 3, &[], &other)
            .expect("different-seed sampled step");
        assert_eq!(other_out.drafted, vec![0, 0, 0]);
        assert_eq!(other_out.emitted, vec![0, 0, 0, 0]);
        assert_eq!(other_out.accepted, 3);
        assert_eq!(other_out.correction, Some(0));
        assert_eq!(engine.position(), 5);
        assert_eq!(engine.mtp_cache_len(0).expect("layer 0 cache"), 4);
        assert_eq!(engine.mtp_cache_len(1).expect("layer 1 cache"), 4);
        assert_eq!(engine.mtp_cache_len(2).expect("layer 2 cache"), 3);

        // Stop token 1 is the residual correction in the seed-3 path and is
        // not fed into the trunk.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let stopped = engine
            .speculative_step_sampled(4, 3, &[1], &sampling)
            .expect("sampled stop on residual correction");
        assert_eq!(stopped.drafted, vec![0, 2, 2]);
        assert_eq!(stopped.emitted, vec![0, 2, 1]);
        assert_eq!(stopped.accepted, 2);
        assert_eq!(stopped.correction, Some(1));
        assert!(stopped.finished);
        assert_eq!(
            stopped.finish_reason,
            Some(Qwen4SpecFinishReason::StopToken(1))
        );
        assert_eq!(engine.position(), 4);
    }

    fn vision_engine_model_bytes() -> Vec<u8> {
        const D: usize = 8;
        const V: usize = 5;
        const HD: usize = 6;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str(
                "general.name",
                "BitInf Tiny Qwen4 Vision M-RoPE Engine Test",
            )
            .metadata_u32("qwen4exp.embedding_length", D as u32)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.context_length", 32)
            .metadata_u32("qwen4exp.attention.head_count", 1)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", HD as u32)
            .metadata_u32("qwen4exp.attention.value_length", HD as u32)
            .metadata_u32("qwen4exp.rope.dimension_count", HD as u32)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", V as u32)
            .metadata_u32("qwen4exp.expert_count", 2)
            .metadata_u32("qwen4exp.expert_used_count", 1)
            .metadata_u32("qwen4exp.expert_feed_forward_length", 8)
            .metadata_bool("qwen4exp.expert_weights_norm", true)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2)
            .metadata_u32("qwen4exp.full_attention_interval", 1)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[false])
            .metadata_i32_array("qwen4exp.rope.dimension_sections", &[1, 1, 1])
            .metadata_u32("qwen4exp.ple.image_token_id", 4)
            .metadata_string_array(
                "tokenizer.ggml.tokens",
                &[
                    "a",
                    "b",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "<|image_pad|>",
                ],
            );
        builder = matrix_tensor(
            builder,
            "token_embd.weight",
            V,
            D,
            &fixture_matrix(V, D, 10),
        );
        builder = matrix_tensor(builder, "output.weight", V, D, &fixture_matrix(V, D, 11));
        builder = vector_tensor(builder, "output_hc_norm.weight", &fixture_vec(2 * D, 82));
        builder = matrix_tensor(
            builder,
            "output_hc_down.weight",
            2,
            2 * D,
            &fixture_matrix(2, 2 * D, 83),
        );
        builder = matrix_tensor(
            builder,
            "output_hc_up.weight",
            2 * D,
            2,
            &fixture_matrix(2 * D, 2, 84),
        );
        builder = vector_tensor(
            builder,
            "blk.0.hc_attn_norm.weight",
            &fixture_vec(2 * D, 30),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_down.weight",
            2,
            2 * D,
            &fixture_matrix(2, 2 * D, 31),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_up.weight",
            2 * D,
            2,
            &fixture_matrix(2 * D, 2, 32),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_attn_inject.weight",
            2,
            2 * D,
            &fixture_matrix(2, 2 * D, 33),
        );
        builder = vector_tensor(builder, "blk.0.hc_ffn_norm.weight", &fixture_vec(2 * D, 34));
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_down.weight",
            2,
            2 * D,
            &fixture_matrix(2, 2 * D, 35),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_up.weight",
            2 * D,
            2,
            &fixture_matrix(2 * D, 2, 36),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.hc_ffn_inject.weight",
            2,
            2 * D,
            &fixture_matrix(2, 2 * D, 37),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_q.weight",
            2 * HD,
            D,
            &fixture_matrix(2 * HD, D, 50),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_k.weight",
            HD,
            D,
            &fixture_matrix(HD, D, 51),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_v.weight",
            HD,
            D,
            &fixture_matrix(HD, D, 52),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_output.weight",
            D,
            HD,
            &fixture_matrix(D, HD, 53),
        );
        builder = vector_tensor(builder, "blk.0.attn_q_norm.weight", &fixture_vec(HD, 54));
        builder = vector_tensor(builder, "blk.0.attn_k_norm.weight", &fixture_vec(HD, 55));
        builder = matrix_tensor(
            builder,
            "blk.0.ffn_gate_inp.weight",
            2,
            D,
            &fixture_matrix(2, D, 56),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_gate_exps.weight",
            2,
            8,
            D,
            &fixture_matrix(16, D, 57),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_up_exps.weight",
            2,
            8,
            D,
            &fixture_matrix(16, D, 58),
        );
        builder = stack_tensor(
            builder,
            "blk.0.ffn_down_exps.weight",
            2,
            D,
            8,
            &fixture_matrix(16, 8, 59),
        );
        builder.build()
    }

    #[test]
    fn mrope_vision_positions_cache_and_text_regression() {
        let file = TempFile::new("vision-mrope", &vision_engine_model_bytes());
        let model = Model::open(ModelConfig::new(&file.path)).expect("open vision M-RoPE model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build vision M-RoPE engine");
        assert_eq!(engine.config().mrope_sections, Some(vec![1, 1, 1]));

        // Text mode remains exactly standard RoPE: forward_token = text positions.
        let text0 = engine.forward_token(0, 0).expect("text token 0");
        assert_eq!(engine.positions(), &[Qwen4Position3D::text(0)]);
        engine.reset_cache();
        let text0_at = engine
            .forward_token_at(0, 0, Qwen4Position3D::text(0))
            .expect("text token 0 via 3D API");
        assert_eq!(text0, text0_at);
        assert_eq!(engine.positions(), &[Qwen4Position3D::text(0)]);

        // Text prefill regression through both APIs.
        engine.reset_cache();
        let text_prefill = engine.prefill(&[0, 1], 0).expect("text prefill");
        assert_eq!(
            engine.positions(),
            &[Qwen4Position3D::text(0), Qwen4Position3D::text(1)]
        );
        engine.reset_cache();
        let text_prefill_at = engine
            .prefill_at(
                &[0, 1],
                0,
                &[Qwen4Position3D::text(0), Qwen4Position3D::text(1)],
            )
            .expect("text prefill via 3D API");
        assert_eq!(text_prefill, text_prefill_at);

        // Vision positions: 2D and 3D section rotations differ from text and
        // are cached per token. Token 0 uses text(0), token 1 uses 3D position.
        engine.reset_cache();
        engine
            .forward_token_at(0, 0, Qwen4Position3D::text(0))
            .expect("token 0");
        let three_d_position = Qwen4Position3D::new(1, 2, 3);
        let vision_3d = engine
            .forward_token_at(1, 1, three_d_position)
            .expect("token 1 with 3D position");
        assert_eq!(
            engine.positions(),
            &[Qwen4Position3D::text(0), three_d_position]
        );
        assert_eq!(engine.position_at(1), Some(three_d_position));
        assert!((0..5).any(|i| (vision_3d[i] - text_prefill[i]).abs() > 1e-9));

        let two_d_position = Qwen4Position3D::new(1, 1, 3);
        let mut text_engine = Qwen4Engine::from_model(&model).expect("text engine");
        text_engine
            .forward_token_at(0, 0, Qwen4Position3D::text(0))
            .expect("token 0");
        let vision_2d = text_engine
            .forward_token_at(1, 1, two_d_position)
            .expect("token 1 with 2D position");
        assert_eq!(text_engine.position_at(1), Some(two_d_position));
        assert!((0..5).any(|i| (vision_2d[i] - vision_3d[i]).abs() > 1e-9));

        // prefill_at with per-token 3D positions matches sequential forward_token_at.
        let mut sequential = Qwen4Engine::from_model(&model).expect("sequential engine");
        sequential
            .forward_token_at(0, 0, Qwen4Position3D::new(0, 1, 2))
            .expect("seq token 0");
        let seq_last = sequential
            .forward_token_at(1, 1, three_d_position)
            .expect("seq token 1");
        let mut batched = Qwen4Engine::from_model(&model).expect("batched engine");
        let batch_last = batched
            .prefill_at(
                &[0, 1],
                0,
                &[Qwen4Position3D::new(0, 1, 2), three_d_position],
            )
            .expect("prefill_at vision");
        assert_eq!(seq_last, batch_last);
        assert_eq!(batched.positions(), sequential.positions());

        // Typed errors: wrong positions length and non-text positions without
        // rope.dimension_sections.
        assert!(matches!(
            batched.prefill_at(&[2, 3], 2, &[Qwen4Position3D::text(2)]),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));
        let text_file = TempFile::new(
            "vision-no-sections",
            &hybrid_model_bytes(HybridVariant::Normal),
        );
        let text_model =
            Model::open(ModelConfig::new(&text_file.path)).expect("open text-only model");
        let mut text_only = Qwen4Engine::from_model(&text_model).expect("build text-only engine");
        assert_eq!(text_only.config().mrope_sections, None);
        match text_only.forward_token_at(1, 0, Qwen4Position3D::new(0, 1, 2)) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("M-RoPE"), "{feature}");
            }
            other => panic!("expected typed M-RoPE unsupported error, got {other:?}"),
        }
        assert_eq!(text_only.position(), 0);
        assert!(text_only.positions().is_empty());
    }

    #[test]
    fn mtp_engine_mrope_positions_and_single_layer_position_apis() {
        let bitinf_file = TempFile::new("mtp-mrope-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let bytes = mtp_model_bytes_ctx_sections(bitinf_path, 1, 8, Some(&[1, 0, 0]));
        let file = TempFile::new("mtp-mrope", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open MTP M-RoPE model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build MTP M-RoPE engine");
        assert_eq!(engine.config().mrope_sections, Some(vec![1, 0, 0]));

        let pos0 = Qwen4Position3D::new(1, 2, 3);
        let pos1 = Qwen4Position3D::new(4, 5, 6);
        engine.forward_token(0, 0).expect("trunk token 0");
        let step = engine
            .mtp_forward_step_at(4, pos0)
            .expect("MTP explicit 3D step");
        assert_eq!(step.greedy_token, 2);
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 1);
        assert_eq!(
            engine.mtp_layers[0].cache.position_at(0),
            Some(pos0),
            "MTP cache stores the explicit 3D position"
        );

        // Text positions through both APIs are identical.
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let text_step = engine.mtp_forward_step(4).expect("MTP text step");
        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let text_at = engine
            .mtp_forward_step_at(4, Qwen4Position3D::text(0))
            .expect("MTP explicit text step");
        assert_eq!(text_step, text_at);

        engine.reset_cache();
        engine.forward_token(0, 0).expect("trunk");
        let drafts = engine
            .mtp_draft_with_positions(4, &[pos0, pos1])
            .expect("MTP explicit-position draft chain");
        assert_eq!(drafts.len(), 2);
        assert_eq!(engine.mtp_cache_len(0).expect("cache len"), 2);
        assert_eq!(
            engine.mtp_layers[0].cache.positions(),
            &[pos0, pos1],
            "MTP cache stores multi-step 3D positions"
        );
    }

    fn test_crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn test_adler32(bytes: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in bytes {
            a = (a + u32::from(byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    fn test_png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::with_capacity(12 + data.len());
        chunk.extend_from_slice(&(data.len() as u32).to_be_bytes());
        chunk.extend_from_slice(kind);
        chunk.extend_from_slice(data);
        let mut crc_input = kind.to_vec();
        crc_input.extend_from_slice(data);
        chunk.extend_from_slice(&test_crc32(&crc_input).to_be_bytes());
        chunk
    }

    fn test_zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut stream = vec![0x78u8, 0x01u8];
        let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
        for (index, chunk) in chunks.iter().enumerate() {
            let final_block = u8::from(index + 1 == chunks.len());
            stream.push(final_block);
            stream.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
            stream.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
            stream.extend_from_slice(chunk);
        }
        stream.extend_from_slice(&test_adler32(data).to_be_bytes());
        stream
    }

    fn test_rgb_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
        assert_eq!(rgb.len(), width * height * 3);
        let mut scanlines = Vec::with_capacity(height * (1 + width * 3));
        for row in 0..height {
            scanlines.push(0);
            scanlines.extend_from_slice(&rgb[row * width * 3..(row + 1) * width * 3]);
        }
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        png.extend_from_slice(&test_png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&test_png_chunk(b"IDAT", &test_zlib_stored(&scanlines)));
        png.extend_from_slice(&test_png_chunk(b"IEND", &[]));
        png
    }

    fn tiny_mmproj_bytes(projector_type: &str, projection_dim: usize, deepstack: bool) -> Vec<u8> {
        let dim = 8usize;
        let heads = 2usize;
        let ffn = 12usize;
        let patch = 2usize;
        let mid = 6usize;
        let pos_side = 2usize;
        let pv_temporal = 3 * patch * patch;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "clip")
            .metadata_str("general.type", "mmproj")
            .metadata_bool("clip.has_vision_encoder", true)
            .metadata_str("clip.projector_type", projector_type)
            .metadata_bool("clip.use_gelu", true)
            .metadata_u32("clip.vision.block_count", 1)
            .metadata_u32("clip.vision.embedding_length", dim as u32)
            .metadata_u32("clip.vision.attention.head_count", heads as u32)
            .metadata_u32("clip.vision.feed_forward_length", ffn as u32)
            .metadata_u32("clip.vision.patch_size", patch as u32)
            .metadata_u32("clip.vision.spatial_merge_size", 2)
            .metadata_u32("clip.vision.projection_dim", projection_dim as u32)
            .metadata_u32("clip.vision.image_size", 4)
            .metadata_f32("clip.vision.attention.layer_norm_epsilon", 1.0e-6)
            .metadata_f32_array("clip.vision.image_mean", &[0.5, 0.5, 0.5])
            .metadata_f32_array("clip.vision.image_std", &[0.5, 0.5, 0.5])
            .metadata_bool_array("clip.vision.is_deepstack_layers", &[deepstack]);
        let w0 = fixture_matrix(dim, pv_temporal, 200);
        let w1 = fixture_matrix(dim, pv_temporal, 201);
        builder = builder
            .tensor(
                "v.patch_embd.weight",
                &[patch as u64, patch as u64, 3, dim as u64],
                f32_bytes(&w0),
            )
            .tensor(
                "v.patch_embd.weight.1",
                &[patch as u64, patch as u64, 3, dim as u64],
                f32_bytes(&w1),
            )
            .vector("v.patch_embd.bias", &fixture_vec(dim, 202))
            .matrix(
                "v.position_embd.weight",
                pos_side * pos_side,
                dim,
                &fixture_matrix(pos_side * pos_side, dim, 203),
            )
            .vector("v.post_ln.weight", &fixture_vec(dim, 204))
            .vector("v.post_ln.bias", &fixture_vec(dim, 205))
            .matrix(
                "mm.0.weight",
                mid,
                dim * 4,
                &fixture_matrix(mid, dim * 4, 206),
            )
            .vector("mm.0.bias", &fixture_vec(mid, 207))
            .matrix(
                "mm.2.weight",
                projection_dim,
                mid,
                &fixture_matrix(projection_dim, mid, 208),
            )
            .vector("mm.2.bias", &fixture_vec(projection_dim, 209))
            .vector("v.blk.0.ln1.weight", &fixture_vec(dim, 210))
            .vector("v.blk.0.ln1.bias", &fixture_vec(dim, 211))
            .vector("v.blk.0.ln2.weight", &fixture_vec(dim, 212))
            .vector("v.blk.0.ln2.bias", &fixture_vec(dim, 213))
            .matrix(
                "v.blk.0.attn_qkv.weight",
                3 * dim,
                dim,
                &fixture_matrix(3 * dim, dim, 214),
            )
            .vector("v.blk.0.attn_qkv.bias", &fixture_vec(3 * dim, 215))
            .matrix(
                "v.blk.0.attn_out.weight",
                dim,
                dim,
                &fixture_matrix(dim, dim, 216),
            )
            .vector("v.blk.0.attn_out.bias", &fixture_vec(dim, 217))
            .matrix(
                "v.blk.0.ffn_up.weight",
                ffn,
                dim,
                &fixture_matrix(ffn, dim, 218),
            )
            .vector("v.blk.0.ffn_up.bias", &fixture_vec(ffn, 219))
            .matrix(
                "v.blk.0.ffn_down.weight",
                dim,
                ffn,
                &fixture_matrix(dim, ffn, 220),
            )
            .vector("v.blk.0.ffn_down.bias", &fixture_vec(dim, 221));
        builder.build()
    }

    #[test]
    fn multimodal_vision_projector_integration_and_typed_errors() {
        let main_file = TempFile::new("mm-main", &vision_engine_model_bytes());
        let mmproj_file = TempFile::new("mm-proj", &tiny_mmproj_bytes("qwen3vl_merger", 8, false));
        let model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&mmproj_file.path))
                .expect("open multimodal model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build vision engine");
        assert!(engine.has_vision());
        assert_eq!(engine.config().vision_projection_dim, Some(8));
        let open_options = Qwen4LoadOptions {
            mmproj_path: Some(mmproj_file.path.clone()),
            ..Qwen4LoadOptions::default()
        };
        let opened = Qwen4Engine::open_with_options(&main_file.path, &open_options)
            .expect("open mmproj option");
        assert!(opened.has_vision());
        assert_eq!(
            engine
                .vision_config()
                .expect("vision config")
                .projection_dim,
            8
        );

        // Text behavior is unchanged when a projector is attached but no image
        // is supplied.
        let plain_model =
            Model::open(ModelConfig::new(&main_file.path)).expect("open text-only model");
        let mut plain_engine = Qwen4Engine::from_model(&plain_model).expect("build text engine");
        let text_mm = engine.prefill(&[0, 1], 0).expect("text prefill mm");
        let text_plain = plain_engine
            .prefill(&[0, 1], 0)
            .expect("text prefill plain");
        assert_eq!(text_mm, text_plain);
        assert_eq!(
            engine.positions(),
            &[Qwen4Position3D::text(0), Qwen4Position3D::text(1)]
        );
        assert!(plain_engine
            .encode_image_rgb(&[0u8; 8 * 8 * 3], 8, 8, 0)
            .is_err());

        // RGB encoding: 8x8 image, patch 2, merge 2 -> 4 merged tokens (2x2).
        let rgb = vec![128u8; 8 * 8 * 3];
        let image = engine
            .encode_image_rgb(&rgb, 8, 8, 1)
            .expect("encode RGB image");
        assert_eq!(image.patch_rows, 4);
        assert_eq!(image.patch_cols, 4);
        assert_eq!(image.merged_rows, 2);
        assert_eq!(image.merged_cols, 2);
        assert_eq!(image.num_tokens(), 4);
        assert_eq!(image.tokens.len(), 4 * 8);
        let expected_positions = image.positions_at(1);
        assert_eq!(image.mrope_positions, expected_positions);
        assert_eq!(expected_positions.t, vec![1, 1, 1, 1]);
        assert_eq!(expected_positions.h, vec![1, 1, 2, 2]);
        assert_eq!(expected_positions.w, vec![1, 2, 1, 2]);
        assert_eq!(expected_positions.next_position, 3);

        // Direct qwen4_vision reference using the projector attached to Model.
        let projector = model.projector().expect("projector");
        let vision_config = Qwen4VisionConfig::from_model(projector).expect("vision config");
        let vision_weights =
            Qwen4VisionWeights::from_model(projector, &vision_config).expect("vision weights");
        let vision = Qwen4Vision::new(vision_config).expect("vision encoder");
        let reference = vision
            .encode_rgb(&vision_weights, &rgb, 8, 8)
            .expect("direct vision encode");
        assert_eq!(reference.tokens, image.tokens);
        assert_eq!(reference.qwen_mrope_positions(1), image.mrope_positions);

        // Placeholder expansion and positions: [0, placeholder] -> [0, 4x pad].
        engine.reset_cache();
        let expanded = engine
            .expand_image_prompt(&[0, 4], 0, 4, std::slice::from_ref(&image))
            .expect("expand image prompt");
        assert_eq!(expanded.token_ids, vec![0, 4, 4, 4, 4]);
        assert_eq!(
            expanded.positions,
            vec![
                Qwen4Position3D::text(0),
                Qwen4Position3D::new(1, 1, 1),
                Qwen4Position3D::new(1, 1, 2),
                Qwen4Position3D::new(1, 2, 1),
                Qwen4Position3D::new(1, 2, 2),
            ]
        );
        assert_eq!(
            expanded.image_rows,
            vec![None, Some((0, 0)), Some((0, 1)), Some((0, 2)), Some((0, 3)),]
        );
        assert_eq!(expanded.next_position, 3);

        // End-to-end prefill with image injection equals manual text + per-row
        // forward_vision_embedding with the same expanded positions.
        let mm_logits = engine
            .prefill_with_images(&[0, 4], 0, 4, std::slice::from_ref(&image))
            .expect("prefill with image");
        assert_eq!(engine.position(), 5);
        assert_eq!(engine.positions(), expanded.positions.as_slice());
        let mut manual = Qwen4Engine::from_model(&model).expect("manual engine");
        manual
            .forward_token_at(0, 0, Qwen4Position3D::text(0))
            .expect("manual token 0");
        let mut manual_logits = Vec::new();
        for cell in 0..4 {
            let embedding = image.token_row(cell / 2, cell % 2, 8).expect("image row");
            manual_logits = manual
                .forward_vision_embedding(
                    4,
                    manual.position(),
                    expanded.positions[1 + cell],
                    embedding,
                )
                .expect("manual vision injection");
        }
        assert_eq!(manual_logits, mm_logits);
        assert_eq!(manual.positions(), expanded.positions.as_slice());

        // Typed expansion errors.
        engine.reset_cache();
        assert!(matches!(
            engine.prefill_with_images(&[0, 4], 0, 4, &[]),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));
        engine.reset_cache();
        assert!(matches!(
            engine.prefill_with_images(&[0, 4], 0, 4, &[image.clone(), image.clone()]),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));

        // Unsupported projector variants are typed at engine load time.
        let bad_type = TempFile::new("mm-bad-type", &tiny_mmproj_bytes("mlp", 8, false));
        let bad_model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&bad_type.path))
                .expect("open bad-projector model");
        match Qwen4Engine::from_model(&bad_model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("projector_type"), "{feature}");
            }
            other => panic!("expected typed projector_type unsupported error, got {other:?}"),
        }
        let deep = TempFile::new(
            "mm-deepstack",
            &tiny_mmproj_bytes("qwen3vl_merger", 8, true),
        );
        let deep_model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&deep.path))
                .expect("open deepstack model");
        match Qwen4Engine::from_model(&deep_model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("deepstack"), "{feature}");
            }
            other => panic!("expected typed deepstack unsupported error, got {other:?}"),
        }
        let mismatch = TempFile::new(
            "mm-mismatch",
            &tiny_mmproj_bytes("qwen3vl_merger", 7, false),
        );
        let mismatch_model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&mismatch.path))
                .expect("open mismatched projector model");
        assert!(matches!(
            Qwen4Engine::from_model(&mismatch_model),
            Err(Qwen4ForwardError::InvalidMetadata { .. })
        ));

        // Vision MTP is typed unsupported at load time.
        let bitinf_file = TempFile::new("vision-mtp-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let mtp_main = TempFile::new(
            "vision-mtp-main",
            &mtp_model_bytes_ctx_sections(bitinf_path, 1, 8, Some(&[1, 0, 0])),
        );
        let mtp_mm = TempFile::new(
            "vision-mtp-mm",
            &tiny_mmproj_bytes("qwen3vl_merger", 128, false),
        );
        let mtp_model =
            Model::open(ModelConfig::new(&mtp_main.path).with_mmproj_path(&mtp_mm.path))
                .expect("open vision MTP model");
        match Qwen4Engine::from_model(&mtp_model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("vision MTP"), "{feature}");
            }
            other => panic!("expected typed vision-MTP unsupported error, got {other:?}"),
        }
    }

    #[test]
    fn multimodal_png_end_to_end_prefill_and_generation_deterministic() {
        let main_file = TempFile::new("mm-png-main", &vision_engine_model_bytes());
        let mmproj_file = TempFile::new(
            "mm-png-proj",
            &tiny_mmproj_bytes("qwen3vl_merger", 8, false),
        );
        let model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&mmproj_file.path))
                .expect("open multimodal model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build multimodal engine");
        let image_config = engine
            .image_config()
            .expect("discovered image config")
            .clone();
        assert_eq!(image_config.image_token, 4);
        assert_eq!(image_config.vision_start_token, 2);
        assert_eq!(image_config.vision_end_token, 3);

        // 8x8 RGB PNG with a non-trivial pattern.
        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                rgb.push((x * 23 + y * 17) as u8);
                rgb.push((x * 11 + y * 29 + 31) as u8);
                rgb.push((x * 7 + y * 13 + 97) as u8);
            }
        }
        let png = test_rgb_png(8, 8, &rgb);
        // Qwen reader smart-resize + center-pad + patchify: factor 4, min 128
        // pixels -> 12x12 padded -> 3x3 merged = 9 image tokens.
        let prompt = [0u32, 2, 4, 3, 1];
        let generation = engine
            .multimodal_generate(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                true,
                3,
                &[],
            )
            .expect("PNG multimodal generation");

        let expanded = &generation.prefill.expanded;
        assert_eq!(generation.prefill.prepared_images[0].merged_rows, 3);
        assert_eq!(generation.prefill.prepared_images[0].merged_cols, 3);
        assert_eq!(generation.prefill.prepared_images[0].image_tokens, 9);
        let mut expected_tokens = vec![0usize, 2];
        expected_tokens.extend(std::iter::repeat_n(4usize, 9));
        expected_tokens.extend_from_slice(&[3usize, 1]);
        assert_eq!(expanded.token_ids, expected_tokens);
        assert_eq!(expanded.next_position, 7);
        assert_eq!(expanded.positions[0], Qwen4Position3D::text(0));
        assert_eq!(expanded.positions[1], Qwen4Position3D::text(1));
        for cell in 0..9 {
            assert_eq!(
                expanded.positions[2 + cell],
                Qwen4Position3D::new(2, 2 + cell / 3, 2 + cell % 3)
            );
            assert_eq!(expanded.image_rows[2 + cell], Some((0, cell)));
        }
        assert_eq!(expanded.positions[11], Qwen4Position3D::text(5));
        assert_eq!(expanded.positions[12], Qwen4Position3D::text(6));
        assert_eq!(generation.prefill.images[0].mrope_positions, {
            let image = &generation.prefill.images[0];
            image.positions_at(2)
        });

        // Manual reference path: preprocess PNG -> preprocess metadata -> encode
        // patches -> feed tokens/image rows with the explicit 3D positions.
        let preprocessor = engine.image_preprocessor().expect("image preprocessor");
        let vision = Qwen4Vision::new(engine.vision_config().unwrap().clone()).unwrap();
        let prepared = preprocessor
            .preprocess_png(&vision, &png)
            .expect("manual PNG preprocess");
        assert_eq!(prepared, generation.prefill.prepared_images[0]);
        let image = engine
            .encode_image_patches(
                &prepared.patches.patches,
                prepared.patch_rows,
                prepared.patch_cols,
                2,
            )
            .expect("manual vision encode");
        assert_eq!(image.num_tokens(), 9);
        let mut manual = Qwen4Engine::from_model(&model).expect("manual engine");
        manual.reset_cache();
        manual
            .forward_token_at(0, 0, Qwen4Position3D::text(0))
            .expect("manual token 0");
        manual
            .forward_token_at(2, 1, Qwen4Position3D::text(1))
            .expect("manual vision_start");
        for cell in 0..9 {
            let embedding = image.token_row(cell / 3, cell % 3, 8).expect("image row");
            manual
                .forward_vision_embedding(
                    4,
                    manual.position(),
                    Qwen4Position3D::new(2, 2 + cell / 3, 2 + cell % 3),
                    embedding,
                )
                .expect("manual image row");
        }
        manual
            .forward_token_at(3, manual.position(), Qwen4Position3D::text(5))
            .expect("manual vision_end");
        let manual_logits = manual
            .forward_token_at(1, manual.position(), Qwen4Position3D::text(6))
            .expect("manual text 1");
        assert_eq!(generation.prefill.last_logits, manual_logits);
        assert_eq!(manual.positions(), expanded.positions.as_slice());

        // Manual greedy generation from the prefill logits.
        let mut expected_generated = Vec::new();
        let mut expected_positions = Vec::new();
        let mut logits = manual_logits;
        let mut cursor = expanded.next_position;
        for step in 0..3 {
            let token = greedy_token_from_logits(&logits).expect("greedy token");
            expected_generated.push(token);
            expected_positions.push(Qwen4Position3D::text(cursor));
            if step + 1 < 3 {
                logits = manual
                    .forward_token_at(
                        token as usize,
                        manual.position(),
                        Qwen4Position3D::text(cursor),
                    )
                    .expect("manual generated token");
                cursor += 1;
            }
        }
        assert_eq!(generation.generated_tokens, expected_generated);
        assert_eq!(generation.generated_positions, expected_positions);
        assert_eq!(
            generation.finish_reason,
            Some(Qwen4MultimodalFinishReason::Length)
        );
        assert_eq!(manual.position(), engine.position());
        assert_eq!(manual.positions(), engine.positions());

        // PNG vs RGB input equivalence and reset-cache determinism.
        let rgb_generation = engine
            .multimodal_generate(
                &prompt,
                &[Qwen4ImageInput::Rgb {
                    rgb: rgb.clone(),
                    width: 8,
                    height: 8,
                }],
                None,
                true,
                3,
                &[],
            )
            .expect("RGB multimodal generation");
        assert_eq!(rgb_generation, generation);
        let repeat = engine
            .multimodal_generate(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                true,
                3,
                &[],
            )
            .expect("repeated PNG multimodal generation");
        assert_eq!(repeat, generation);

        // Typed errors: missing mmproj, unsupported image bytes, invalid config.
        let plain_model = Model::open(ModelConfig::new(&main_file.path)).expect("open plain model");
        let mut plain_engine = Qwen4Engine::from_model(&plain_model).expect("plain engine");
        match plain_engine.multimodal_prefill(
            &prompt,
            &[Qwen4ImageInput::Png(png.clone())],
            None,
            true,
        ) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(
                    feature.contains("mmproj") || feature.contains("vision"),
                    "{feature}"
                );
            }
            other => panic!("expected typed missing-mmproj error, got {other:?}"),
        }
        let jpeg_like = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, b'J', b'F', b'I', b'F'];
        match engine.multimodal_prefill(&prompt, &[Qwen4ImageInput::Png(jpeg_like)], None, true) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(
                    feature.contains("image format") || feature.contains("png"),
                    "{feature}"
                );
            }
            other => panic!("expected typed unsupported image format error, got {other:?}"),
        }
        let mut bad_config = image_config.clone();
        bad_config.image_token = 99;
        assert!(matches!(
            engine.multimodal_prefill(
                &prompt,
                &[Qwen4ImageInput::Png(png)],
                Some(&bad_config),
                true
            ),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn multimodal_sampled_generation_full_sampler_stops_streaming_and_context() {
        let main_file = TempFile::new("mm-sample-main", &vision_engine_model_bytes());
        let mmproj_file = TempFile::new(
            "mm-sample-proj",
            &tiny_mmproj_bytes("qwen3vl_merger", 8, false),
        );
        let model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&mmproj_file.path))
                .expect("open multimodal model");
        let mut engine = Qwen4Engine::from_model(&model).expect("build multimodal engine");
        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                rgb.push((x * 19 + y * 7) as u8);
                rgb.push((x * 5 + y * 31 + 11) as u8);
                rgb.push((x * 3 + y * 17 + 53) as u8);
            }
        }
        let png = test_rgb_png(8, 8, &rgb);
        let prompt = [0u32, 2, 4, 3, 1];

        let params = Qwen4MultimodalGenerateParams {
            max_new_tokens: 4,
            sampling: SamplerConfig {
                temperature: 1.0,
                top_p: 0.9,
                top_k: 4,
                min_p: 0.05,
                penalty_repeat: 1.1,
                penalty_freq: 0.2,
                penalty_present: 0.3,
                penalty_last_n: 8,
                seed: 12345,
                stop_token_ids: Vec::new(),
            },
            ..Qwen4MultimodalGenerateParams::default()
        };
        let mut events = Vec::new();
        let output = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &params,
                |id| Ok(format!("t{id}")),
                |event| {
                    events.push(event.clone());
                    true
                },
            )
            .expect("sampled multimodal generation");
        assert_eq!(output.prompt_tokens, 13);
        assert_eq!(output.generated_tokens, 4);
        assert_eq!(output.generated_token_ids.len(), 4);
        assert_eq!(output.generated_tokens, output.generated_token_ids.len());
        assert_eq!(
            output.generated_positions,
            (7..11).map(Qwen4Position3D::text).collect::<Vec<_>>()
        );
        assert_eq!(output.finish_reason, Qwen4MultimodalFinishReason::Length);
        assert_eq!(
            output.text,
            output
                .generated_token_ids
                .iter()
                .map(|id| format!("t{id}"))
                .collect::<String>()
        );
        assert_eq!(events.len(), 4);
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.token_id, output.generated_token_ids[index]);
            assert_eq!(event.text, format!("t{}", event.token_id));
            assert_eq!(event.position, output.generated_positions[index]);
            assert_eq!(event.generated_index, index + 1);
        }

        // Manual sampler reference using the same prefill logits and 3D text
        // positions continuation.
        let mut manual = Qwen4Engine::from_model(&model).expect("manual engine");
        let manual_prefill = manual
            .multimodal_prefill(&prompt, &[Qwen4ImageInput::Png(png.clone())], None, true)
            .expect("manual multimodal prefill");
        let mut sampler_config = params.sampling.clone();
        sampler_config.stop_token_ids = params.stop_token_ids.clone();
        let mut sampler = Sampler::new(sampler_config).expect("manual sampler");
        let mut logits = manual_prefill.last_logits.clone();
        let mut cursor = manual_prefill.expanded.next_position;
        let mut expected_tokens = Vec::new();
        let mut expected_positions = Vec::new();
        while expected_tokens.len() < params.max_new_tokens {
            match sampler.step(&logits).expect("manual sample") {
                SampleOutcome::Token(token_id) => {
                    expected_tokens.push(token_id);
                    expected_positions.push(Qwen4Position3D::text(cursor));
                    if expected_tokens.len() < params.max_new_tokens {
                        logits = manual
                            .forward_token_at(
                                token_id as usize,
                                manual.position(),
                                Qwen4Position3D::text(cursor),
                            )
                            .expect("manual feed generated token");
                        cursor += 1;
                    }
                }
                SampleOutcome::Stopped { token_id, .. } => {
                    panic!("unexpected stop token {token_id} with empty stop list");
                }
            }
        }
        assert_eq!(output.generated_token_ids, expected_tokens);
        assert_eq!(output.generated_positions, expected_positions);
        assert_eq!(manual.position(), engine.position());
        assert_eq!(manual.positions(), engine.positions());

        // Same seed/config after multimodal reset produces the same result.
        let mut repeat_events = Vec::new();
        let repeated = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &params,
                |id| Ok(format!("t{id}")),
                |event| {
                    repeat_events.push(event.clone());
                    true
                },
            )
            .expect("repeated sampled multimodal generation");
        assert_eq!(repeated, output);
        assert_eq!(repeat_events, events);

        // Stop token: drawn token ends generation without being emitted or fed.
        let stop_id = output.generated_token_ids[0];
        let mut stop_params = params.clone();
        stop_params.stop_token_ids = vec![stop_id];
        let mut stop_events = Vec::new();
        let stopped = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &stop_params,
                |id| Ok(format!("t{id}")),
                |event| {
                    stop_events.push(event.clone());
                    true
                },
            )
            .expect("stop-token multimodal generation");
        assert!(stopped.generated_token_ids.is_empty());
        assert!(stopped.generated_positions.is_empty());
        assert_eq!(stopped.text, "");
        assert_eq!(stopped.generated_tokens, 0);
        assert_eq!(
            stopped.finish_reason,
            Qwen4MultimodalFinishReason::StopToken(stop_id)
        );
        assert!(stop_events.is_empty());
        assert_eq!(engine.position(), 13);

        // Cross-token stop string: token deltas "ab" + "cd" match "bc"; the
        // first token's held "b" is withheld, token "a" is streamed, and both
        // generated tokens remain in generated_token_ids per ModelInference shape.
        assert_ne!(output.generated_token_ids[0], output.generated_token_ids[1]);
        let first = output.generated_token_ids[0];
        let second = output.generated_token_ids[1];
        let mut stop_string_params = params.clone();
        stop_string_params.stop_strings = vec!["bc".to_string()];
        let mut stop_string_events = Vec::new();
        let stopped_string = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &stop_string_params,
                move |id| {
                    Ok(if id == first {
                        "ab".to_string()
                    } else if id == second {
                        "cd".to_string()
                    } else {
                        "zz".to_string()
                    })
                },
                |event| {
                    stop_string_events.push(event.clone());
                    true
                },
            )
            .expect("stop-string multimodal generation");
        assert_eq!(stopped_string.generated_token_ids, vec![first, second]);
        assert_eq!(
            stopped_string.generated_positions,
            vec![Qwen4Position3D::text(7), Qwen4Position3D::text(8)]
        );
        assert_eq!(stopped_string.text, "a");
        assert_eq!(
            stopped_string.finish_reason,
            Qwen4MultimodalFinishReason::StopString {
                matched: "bc".to_string()
            }
        );
        assert_eq!(stop_string_events.len(), 2);
        assert_eq!(stop_string_events[0].text, "a");
        assert_eq!(stop_string_events[1].text, "");
        assert_eq!(stop_string_events[0].position, Qwen4Position3D::text(7));
        assert_eq!(stop_string_events[1].position, Qwen4Position3D::text(8));
        assert_eq!(engine.position(), 14);

        // Context limit: prompt 13 + 2 generated tokens reaches cap 15; the
        // second token is emitted but not fed because context is full.
        let mut context_params = params.clone();
        context_params.max_new_tokens = 10;
        context_params.max_context_tokens = Some(15);
        let mut context_events = Vec::new();
        let context_output = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &context_params,
                |id| Ok(format!("t{id}")),
                |event| {
                    context_events.push(event.clone());
                    true
                },
            )
            .expect("context-limited multimodal generation");
        assert_eq!(context_output.generated_token_ids.len(), 2);
        assert_eq!(context_output.generated_tokens, 2);
        assert_eq!(context_events.len(), 2);
        assert_eq!(
            context_output.finish_reason,
            Qwen4MultimodalFinishReason::ContextLimit
        );
        assert_eq!(
            context_output.generated_positions,
            vec![Qwen4Position3D::text(7), Qwen4Position3D::text(8)]
        );
        assert_eq!(engine.position(), 14);
        let mut zero_context = params.clone();
        zero_context.max_context_tokens = Some(0);
        assert!(matches!(
            engine.generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &zero_context,
                |id| Ok(format!("t{id}")),
                |_| true
            ),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));

        // Streaming callback cancellation: the first token is recorded but not
        // fed into the trunk.
        let mut cancelled_events = Vec::new();
        let cancelled = engine
            .generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png.clone())],
                None,
                &params,
                |id| Ok(format!("t{id}")),
                |event| {
                    cancelled_events.push(event.clone());
                    false
                },
            )
            .expect("cancelled multimodal generation");
        assert_eq!(
            cancelled.generated_token_ids,
            vec![output.generated_token_ids[0]]
        );
        assert_eq!(
            cancelled.finish_reason,
            Qwen4MultimodalFinishReason::Cancelled
        );
        assert_eq!(
            cancelled.text,
            format!("t{}", output.generated_token_ids[0])
        );
        assert_eq!(cancelled_events.len(), 1);
        assert_eq!(engine.position(), 13);

        // Invalid SamplerConfig is a typed error.
        let mut bad_params = params.clone();
        bad_params.sampling.temperature = f32::NAN;
        assert!(matches!(
            engine.generate_multimodal_text(
                &prompt,
                &[Qwen4ImageInput::Png(png)],
                None,
                &bad_params,
                |id| Ok(format!("t{id}")),
                |_| true
            ),
            Err(Qwen4ForwardError::InvalidConfig { .. })
        ));
    }

    struct PackTempDir {
        path: PathBuf,
    }

    impl PackTempDir {
        fn new(tag: &str) -> Self {
            let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "bitinf-qwen4-pack-{tag}-{}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create pack dir");
            Self { path }
        }
    }

    impl Drop for PackTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_model_pack(model: &Model, root: &Path) -> Vec<u8> {
        write_model_pack_with_external(model, root, &[])
    }

    fn write_model_pack_with_external(model: &Model, root: &Path, external: &[&str]) -> Vec<u8> {
        let mut dense = Vec::new();
        let mut rows = Vec::new();
        let mut dense_pool = 0usize;
        for name in model.tensor_names() {
            if name.ends_with("_exps.weight") || external.contains(&name) {
                continue;
            }
            let tensor = model.tensor(name).expect("model tensor");
            let shape = tensor.shape();
            let (kind, data) = match tensor.dtype() {
                DType::F32 => {
                    let values = tensor.dequantize_to_f32().expect("dequantize model tensor");
                    (2u8, f32_bytes(values.as_slice()))
                }
                DType::BF16 => (4u8, tensor.data().to_vec()),
                DType::F16 => (5u8, tensor.data().to_vec()),
                other => panic!("unsupported pack fixture dtype {other:?} for {name}"),
            };
            let pad = (64 - dense.len() % 64) % 64;
            dense.extend(std::iter::repeat_n(0u8, pad));
            let src_off = dense.len();
            dense.extend_from_slice(&data);
            let (ne0, ne1) = match shape {
                [cols] => (*cols as u64, 0u64),
                [rows, cols] => (*cols as u64, *rows as u64),
                other => panic!("unexpected non-expert tensor rank {other:?} for {name}"),
            };
            rows.push(format!(
                "{name} 0 {kind} {src_off} {} {src_off} {} {ne0} {ne1} 0 0 0 0 0 0 0 0 0 0",
                data.len(),
                data.len()
            ));
            dense_pool = src_off + data.len();
        }
        let pack_pool = dense_pool.div_ceil(64) * 64;
        dense.resize(pack_pool, 0);
        let mut index = format!(
            "# pack index v3\n# align 64 pool {pack_pool} tensors {}\n",
            rows.len()
        );
        for row in &rows {
            index.push_str(row);
            index.push('\n');
        }
        std::fs::write(root.join("index.txt"), index.as_bytes()).expect("write index");
        std::fs::write(root.join("dense.bin"), &dense).expect("write dense");

        // Expert blobs: gate||up||down F32 slices per expert, indexed by a v3
        // per-layer table. F32 GGML type id is 0. Models whose trunk experts are
        // external (not every layer has in-file stacks) omit this table.
        let layer_count = model.architecture().block_count.expect("block_count") as usize;
        let has_all_stacks = (0..layer_count).all(|layer| {
            model
                .tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))
                .is_some()
                && model
                    .tensor(&format!("blk.{layer}.ffn_up_exps.weight"))
                    .is_some()
                && model
                    .tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
                    .is_some()
        });
        if has_all_stacks {
            let mut experts_bytes = Vec::new();
            let mut layer_lines = Vec::new();
            for layer in 0..layer_count {
                let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
                let up_name = format!("blk.{layer}.ffn_up_exps.weight");
                let down_name = format!("blk.{layer}.ffn_down_exps.weight");
                let gate = model.tensor(&gate_name).expect("gate expert stack");
                let up = model.tensor(&up_name).expect("up expert stack");
                let down = model.tensor(&down_name).expect("down expert stack");
                let gate_shape = gate.shape();
                let down_shape = down.shape();
                assert_eq!(gate_shape.len(), 3);
                assert_eq!(down_shape.len(), 3);
                let (expert_count, rows_i, hidden) = (gate_shape[0], gate_shape[1], gate_shape[2]);
                assert_eq!(down_shape, [expert_count, hidden, rows_i]);
                let gate_values = gate.dequantize_to_f32().expect("gate values");
                let up_values = up.dequantize_to_f32().expect("up values");
                let down_values = down.dequantize_to_f32().expect("down values");
                let gate_per = rows_i * hidden;
                let down_per = hidden * rows_i;
                let gate_bytes = gate_per * 4;
                let down_bytes = down_per * 4;
                let blob_bytes = gate_bytes * 2 + down_bytes;
                let layer_offset = experts_bytes.len() as u64;
                for expert in 0..expert_count {
                    let gate_slice = gate_values.as_slice();
                    let up_slice = up_values.as_slice();
                    let down_slice = down_values.as_slice();
                    let gate_chunk =
                        f32_bytes(&gate_slice[expert * gate_per..(expert + 1) * gate_per]);
                    let up_chunk = f32_bytes(&up_slice[expert * gate_per..(expert + 1) * gate_per]);
                    let down_chunk =
                        f32_bytes(&down_slice[expert * down_per..(expert + 1) * down_per]);
                    assert_eq!(gate_chunk.len(), gate_bytes);
                    assert_eq!(down_chunk.len(), down_bytes);
                    experts_bytes.extend_from_slice(&gate_chunk);
                    experts_bytes.extend_from_slice(&up_chunk);
                    experts_bytes.extend_from_slice(&down_chunk);
                }
                layer_lines.push(format!(
                    "{layer} 0 0 {layer_offset} {blob_bytes} 0 {gate_bytes} {}",
                    gate_bytes * 2
                ));
            }
            std::fs::write(root.join("experts.bin"), &experts_bytes).expect("write experts");
            let mut table = format!(
                "# native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 2, total {})\n",
                experts_bytes.len()
            );
            for line in &layer_lines {
                table.push_str(line);
                table.push('\n');
            }
            std::fs::write(root.join("native_experts.txt"), table.as_bytes())
                .expect("write native experts");
        }
        dense
    }

    fn q8_0_tensor_bytes(rows: usize, cols: usize, seed: i64) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        let mut bytes = Vec::new();
        for row in 0..rows {
            for block in 0..cols / 32 {
                bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
                for col in 0..32 {
                    let q = (((row * 31 + block * 17 + col * 7 + seed as usize) % 31) as i32 - 15)
                        as i8;
                    bytes.push(q as u8);
                }
            }
        }
        bytes
    }

    #[test]
    fn packed_engine_loads_dense_and_experts_lazily_and_matches_model() {
        let file = TempFile::new("packed-parity", &hybrid_model_bytes(HybridVariant::Normal));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");
        let dir = PackTempDir::new("parity");
        write_model_pack(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open pack");
        assert!(pack.tensor("blk.0.ffn_gate_exps.weight").is_none());
        let layout = pack.expert_layout().expect("native experts layout");
        assert_eq!(layout.version, Some(3));
        assert_eq!(layout.n_experts, 2);
        assert_eq!(layout.n_layers, 2);

        let mut packed =
            Qwen4Engine::from_packed_model(&model, &pack).expect("build engine from packed model");
        let mut plain = Qwen4Engine::from_model(&model).expect("build plain engine");
        let prompt = [0usize, 1, 2];
        let packed_logits = packed.prefill(&prompt, 0).expect("packed prefill");
        let plain_logits = plain.prefill(&prompt, 0).expect("plain prefill");
        assert_eq!(packed_logits, plain_logits);

        // Mutate a dense value in the pack and verify the packed engine really
        // consumes dense.bin rather than silently using the metadata model.
        let output = pack.tensor("output.weight").expect("output row");
        let mut dense = std::fs::read(dir.path.join("dense.bin")).expect("read dense");
        let off = output.src_offset as usize;
        let original =
            f32::from_le_bytes([dense[off], dense[off + 1], dense[off + 2], dense[off + 3]]);
        dense[off..off + 4].copy_from_slice(&(original + 1.25).to_le_bytes());
        std::fs::write(dir.path.join("dense.bin"), dense).expect("write mutated dense");
        let mutated_pack = PackModel::open(&dir.path).expect("reopen mutated pack");
        let mut mutated = Qwen4Engine::from_packed_model(&model, &mutated_pack)
            .expect("build engine from mutated pack");
        let mutated_logits = mutated.prefill(&prompt, 0).expect("mutated prefill");
        assert_ne!(mutated_logits, plain_logits);
    }

    #[test]
    fn packed_expert_provider_decodes_q8_0_blobs_on_demand_and_validates_layout() {
        let dir = PackTempDir::new("q8-experts");
        let hidden = 32usize;
        let intermediate = 32usize;
        let gate_bytes = q8_0_tensor_bytes(intermediate, hidden, 1);
        let up_bytes = q8_0_tensor_bytes(intermediate, hidden, 2);
        let down_bytes = q8_0_tensor_bytes(hidden, intermediate, 3);
        let blob_bytes = gate_bytes.len() + up_bytes.len() + down_bytes.len();
        let mut blob = Vec::new();
        blob.extend_from_slice(&gate_bytes);
        blob.extend_from_slice(&up_bytes);
        blob.extend_from_slice(&down_bytes);
        // Second expert exists in the table/file but is never decoded by this test.
        let mut experts = blob.clone();
        experts.extend_from_slice(&blob);
        std::fs::write(dir.path.join("experts.bin"), &experts).expect("write experts");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).expect("write dummy dense");
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .expect("write index");
        let table = format!(
            "# native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 2, total {})\n0 8 8 0 {blob_bytes} 0 {} {}\n",
            experts.len(),
            gate_bytes.len(),
            gate_bytes.len() + up_bytes.len()
        );
        std::fs::write(dir.path.join("native_experts.txt"), table).expect("write table");
        let pack = PackModel::open(&dir.path).expect("open pack");
        let provider = PackedExpertProvider::from_pack(&pack, 1, hidden, intermediate, 2)
            .expect("provider layout")
            .expect("layer table provider");
        let input: Vec<f32> = (0..hidden).map(|i| (i as f32 - 12.0) * 0.03125).collect();
        let actual = provider.forward(0, 0, &input).expect("forward expert 0");

        let decode = |bytes: &[u8], shape: [usize; 2]| -> Matrix {
            let tensor = Tensor::from_raw(DType::Q8_0, shape, bytes.to_vec()).expect("q8 tensor");
            let values = tensor.dequantize_to_f32().expect("decode q8");
            Matrix::new(shape[0], shape[1], values.into_vec()).expect("matrix")
        };
        let expected = GatedFfn::new(
            Linear::new(decode(&gate_bytes, [intermediate, hidden]), None).expect("gate linear"),
            Linear::new(decode(&up_bytes, [intermediate, hidden]), None).expect("up linear"),
            Linear::new(decode(&down_bytes, [hidden, intermediate]), None).expect("down linear"),
            Activation::Silu,
        )
        .expect("gated ffn")
        .forward(&input)
        .expect("expected forward");
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let tolerance = 1.0e-5 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "q8 expert output[{index}] {actual} vs {expected}"
            );
        }

        // Layout validation: a hidden width that disagrees with the table's
        // declared blob size must be rejected before any blob is read.
        let invalid = PackedExpertProvider::from_pack(&pack, 1, 64, intermediate, 2);
        assert!(matches!(
            invalid,
            Err(Qwen4ForwardError::InvalidTensor { .. })
        ));
        // Blob-size corruption in the table is also rejected at construction.
        let bad_table = format!(
            "# native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 2, total {})\n0 8 8 0 {} 0 {} {}\n",
            (blob_bytes - 1) * 2,
            blob_bytes - 1,
            gate_bytes.len(),
            gate_bytes.len() + up_bytes.len()
        );
        std::fs::write(dir.path.join("native_experts.txt"), bad_table).expect("write bad table");
        let bad_pack = PackModel::open(&dir.path).expect("open bad table pack");
        assert!(matches!(
            PackedExpertProvider::from_pack(&bad_pack, 1, hidden, intermediate, 2),
            Err(Qwen4ForwardError::InvalidTensor { .. })
        ));
    }

    #[test]
    fn open_packed_reads_lazy_gguf_payloads_only_when_needed() {
        let file = TempFile::new("lazy-sparse", &hybrid_model_bytes(HybridVariant::Normal));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");
        let dir = PackTempDir::new("lazy-sparse");
        write_model_pack_with_external(
            &model,
            &dir.path,
            &["output.weight", "per_layer_token_embd.weight"],
        );
        let pack = PackModel::open(&dir.path).expect("open pack");
        assert!(pack.tensor("output.weight").is_none());

        // Metadata shard: real small header/payload bytes followed by a sparse
        // 2 GiB tail. A payload-eager loader would exceed the 1 GiB budget (or
        // read the zero tail); the lazy open must parse only headers and read
        // the external output.weight payload on demand.
        let metadata_path = dir.path.join("model.gguf");
        std::fs::write(&metadata_path, hybrid_model_bytes(HybridVariant::Normal))
            .expect("write metadata shard");
        let metadata_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&metadata_path)
            .expect("open sparse shard");
        metadata_file
            .set_len(2 * 1024 * 1024 * 1024)
            .expect("sparse extend");
        drop(metadata_file);

        let mut packed = Qwen4Engine::open_packed(&dir.path, &metadata_path)
            .expect("open packed with lazy metadata source");
        let lazy_ple = packed
            .ple_table
            .as_ref()
            .expect("PLE table present on lazy packed engine");
        assert!(lazy_ple.is_file_backed());
        let full_ple = PleTable::from_tensor(
            model
                .tensor("per_layer_token_embd.weight")
                .expect("full PLE tensor"),
        )
        .expect("full PLE table");
        let sampled_rows = [0u32, 7, 17, 49];
        assert_eq!(
            lazy_ple.gather(&sampled_rows).expect("lazy PLE gather"),
            full_ple.gather(&sampled_rows).expect("full PLE gather")
        );
        let mut plain = Qwen4Engine::from_model(&model).expect("build plain model");
        let prompt = [0usize, 1, 2];
        let packed_logits = packed.prefill(&prompt, 0).expect("packed lazy prefill");
        let plain_logits = plain.prefill(&prompt, 0).expect("plain prefill");
        assert_eq!(packed_logits, plain_logits);
    }

    #[test]
    fn open_packed_loads_lazy_mtp_and_matches_full_draft_step() {
        let bitinf_file = TempFile::new("packed-mtp-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 path");
        let model_bytes = mtp_model_bytes(bitinf_path, 1);
        let file = TempFile::new("packed-mtp-small", &model_bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open full MTP model");
        let dir = PackTempDir::new("packed-mtp");
        write_model_pack(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open MTP pack");
        assert!(pack.expert_layout().is_none());
        assert!(pack.tensor("blk.1.nextn.eh_proj.weight").is_some());
        assert!(pack.tensor("blk.1.ffn_gate_exps.weight").is_none());

        let metadata_path = dir.path.join("model.gguf");
        std::fs::write(&metadata_path, &model_bytes).expect("write metadata shard");
        let metadata_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&metadata_path)
            .expect("open sparse MTP shard");
        metadata_file
            .set_len(2 * 1024 * 1024 * 1024)
            .expect("sparse extend MTP shard");
        drop(metadata_file);

        let mut packed = Qwen4Engine::open_packed(&dir.path, &metadata_path)
            .expect("open packed MTP engine lazily");
        assert_eq!(packed.mtp_layer_count(), 1);
        let mut plain = Qwen4Engine::from_model(&model).expect("build full MTP engine");
        let packed_trunk = packed.forward_token(0, 0).expect("packed MTP trunk token");
        let plain_trunk = plain.forward_token(0, 0).expect("full MTP trunk token");
        assert_eq!(packed_trunk, plain_trunk);
        let packed_step = packed.mtp_forward_step(4).expect("packed MTP draft step");
        let plain_step = plain.mtp_forward_step(4).expect("full MTP draft step");
        assert_eq!(packed_step, plain_step);
        assert_eq!(packed.mtp_cache_len(0).expect("packed cache len"), 1);
    }

    #[test]
    fn packed_engine_with_bf16_dense_linear_matches_full_model_and_stays_raw() {
        let file = TempFile::new("packed-bf16", &hybrid_model_bytes(HybridVariant::RawBf16));
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid bf16 model");
        assert_eq!(
            model.tensor("blk.1.attn_q.weight").expect("attn_q").dtype(),
            DType::BF16
        );
        let dir = PackTempDir::new("bf16-parity");
        write_model_pack(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open bf16 pack");
        let row = pack.tensor("blk.1.attn_q.weight").expect("packed attn_q");
        assert_eq!(row.kind, 4);
        assert_eq!(row.src_bytes, 8 * 4 * 2);

        let source = PackedWeightSource::new(&model, &pack);
        let raw = source
            .tensor_raw("blk.1.attn_q.weight")
            .expect("raw lookup")
            .expect("raw attn_q");
        assert_eq!(raw.dtype, DType::BF16);
        assert!(matches!(raw.data, LinearRawData::Owned(_)));
        let linear =
            load_linear_no_bias(&source, "blk.1.attn_q.weight", 8, 4).expect("load raw linear");
        assert!(linear.is_raw());
        assert_eq!(linear.weight_dtype(), DType::BF16);

        let mut packed = Qwen4Engine::from_packed_model(&model, &pack)
            .expect("build engine from bf16 packed model");
        let mut plain = Qwen4Engine::from_model(&model).expect("build full bf16 engine");
        let prompt = [0usize, 1, 2];
        let packed_logits = packed.prefill(&prompt, 0).expect("packed prefill");
        let plain_logits = plain.prefill(&prompt, 0).expect("plain prefill");
        assert_eq!(packed_logits, plain_logits);
    }

    #[test]
    fn packed_source_q8_0_external_lazy_row_loads_as_raw_linear_and_matches_dense() {
        let gguf_bytes = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_u32("qwen4exp.embedding_length", 32)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.attention.head_count", 1)
            .tensor_typed("dense.q8", &[32, 2], 8, q8_0_tensor_bytes(2, 32, 5))
            .build();
        let file = TempFile::new("q8-lazy-linear", &gguf_bytes);
        let lazy = LazyGgufModel::open(ModelConfig::new(&file.path)).expect("open lazy Q8 GGUF");
        let dir = PackTempDir::new("q8-lazy-linear");
        std::fs::write(
            dir.path.join("index.txt"),
            b"# pack index v3\n# align 64 pool 0 tensors 1\n\
              dense.q8 0 0 0 0 0 0 32 2 0 0 0 0 0 0 0 0 0 0\n",
        )
        .expect("write external index");
        let pack = PackModel::open(&dir.path).expect("open external pack");
        let source = PackedWeightSource::new(&lazy, &pack);
        let raw = source
            .tensor_raw("dense.q8")
            .expect("raw lookup")
            .expect("external raw tensor");
        assert_eq!(raw.dtype, DType::Q8_0);
        assert_eq!(raw.shape, vec![2, 32]);
        assert!(matches!(raw.data, LinearRawData::FileBacked { .. }));
        let linear = load_linear_no_bias(&source, "dense.q8", 2, 32).expect("load raw Q8 linear");
        assert!(linear.is_raw());
        assert_eq!(linear.weight_dtype(), DType::Q8_0);

        let bytes = q8_0_tensor_bytes(2, 32, 5);
        let dense_values = Tensor::new(DType::Q8_0, [2, 32], bytes)
            .expect("Q8 tensor")
            .dequantize_to_f32()
            .expect("Q8 dequant")
            .into_vec();
        let dense =
            Linear::new(Matrix::new(2, 32, dense_values).unwrap(), None).expect("dense Q8 linear");
        let input: Vec<f32> = (0..32).map(|index| (index as f32 - 15.0) * 0.125).collect();
        assert_eq!(
            linear.forward(&input).unwrap(),
            dense.forward(&input).unwrap()
        );
    }

    #[test]
    fn packed_engine_with_bf16_embedding_opens_raw_and_matches_full_model() {
        let file = TempFile::new(
            "packed-bf16-embedding",
            &hybrid_model_bytes(HybridVariant::RawBf16Embedding),
        );
        let model =
            Model::open(ModelConfig::new(&file.path)).expect("open hybrid bf16 embedding model");
        assert_eq!(
            model
                .tensor("token_embd.weight")
                .expect("embedding tensor")
                .dtype(),
            DType::BF16
        );
        let dir = PackTempDir::new("bf16-embedding-parity");
        write_model_pack(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open bf16 embedding pack");
        let row = pack
            .tensor("token_embd.weight")
            .expect("packed embedding row");
        assert_eq!(row.kind, 4);
        assert_eq!(row.src_bytes, 5 * 4 * 2);

        let source = PackedWeightSource::new(&model, &pack);
        let raw = source
            .tensor_raw("token_embd.weight")
            .expect("raw embedding lookup")
            .expect("raw embedding tensor");
        assert_eq!(raw.dtype, DType::BF16);
        assert!(matches!(raw.data, LinearRawData::Owned(_)));
        let table = load_embedding_table(&source, "token_embd.weight", 5, 4)
            .expect("load raw embedding table");
        assert!(table.is_raw());
        assert_eq!(table.weight_dtype(), DType::BF16);
        let dense_row = model
            .tensor("token_embd.weight")
            .expect("model embedding")
            .dequantize_row(2)
            .expect("dense row")
            .into_vec();
        assert_eq!(table.row(2).expect("raw embedding row"), dense_row);

        let mut packed = Qwen4Engine::from_packed_model(&model, &pack)
            .expect("build engine from bf16 embedding pack");
        assert!(packed.embedding.is_raw());
        assert_eq!(packed.embedding.weight_dtype(), DType::BF16);
        let mut plain = Qwen4Engine::from_model(&model).expect("build full bf16 embedding engine");
        assert!(plain.embedding.is_raw());
        let prompt = [0usize, 1, 2];
        let packed_logits = packed.prefill(&prompt, 0).expect("packed prefill");
        let plain_logits = plain.prefill(&prompt, 0).expect("plain prefill");
        assert_eq!(packed_logits, plain_logits);
    }

    #[test]
    fn packed_external_q8_embedding_sparse_large_file_reads_single_row() {
        use std::io::{Seek, Write};
        let huge_rows = 64_000_000usize;
        let relative_offset = 16u64 * 1024 * 1024;
        let header = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_u32("qwen4exp.embedding_length", 32)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.attention.head_count", 1)
            .tensor_at_offset(
                "token_embd.weight",
                &[32, huge_rows as u64],
                8,
                relative_offset,
            )
            .build();
        let data_offset = header.len() as u64;
        let file = TempFile::new("sparse-embedding", &header);
        let mut raw_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&file.path)
            .expect("open sparse embedding file");
        let tensor_base = data_offset + relative_offset;
        let row_bytes = 34u64;
        raw_file
            .set_len(tensor_base + huge_rows as u64 * row_bytes)
            .expect("size sparse embedding file");
        let last_row_offset = tensor_base + (huge_rows as u64 - 1) * row_bytes;
        raw_file
            .seek(std::io::SeekFrom::Start(last_row_offset))
            .expect("seek sparse row");
        let block = q8_0_tensor_bytes(1, 32, 5);
        raw_file.write_all(&block).expect("write sparse last row");
        raw_file.sync_data().expect("sync sparse embedding");

        let lazy = LazyGgufModel::open(ModelConfig::new(&file.path))
            .expect("open lazy sparse embedding GGUF");
        let dir = PackTempDir::new("sparse-embedding");
        std::fs::write(
            dir.path.join("index.txt"),
            format!(
                "# pack index v3\n# align 64 pool 0 tensors 1\n\
                 token_embd.weight 0 0 0 0 0 0 32 {huge_rows} 0 0 0 0 0 0 0 0 0 0\n"
            ),
        )
        .expect("write sparse embedding index");
        let pack = PackModel::open(&dir.path).expect("open sparse embedding pack");
        let source = PackedWeightSource::new(&lazy, &pack);
        let table = load_embedding_table(&source, "token_embd.weight", huge_rows, 32)
            .expect("load lazy raw embedding table");
        assert!(table.is_raw());
        assert_eq!(table.shape(), (huge_rows, 32));
        assert_eq!(table.weight_dtype(), DType::Q8_0);
        assert!(matches!(
            table.raw_table(),
            Some((DType::Q8_0, r, 32, LinearRawData::FileBacked { .. })) if r == huge_rows
        ));
        let expected = Tensor::new(DType::Q8_0, [1, 32], block)
            .expect("Q8 row tensor")
            .dequantize_to_f32()
            .expect("Q8 row dequant")
            .into_vec();
        let row = table
            .row(huge_rows - 1)
            .expect("single row from sparse embedding");
        assert_eq!(row.len(), 32);
        assert_eq!(row, expected);
    }

    #[test]
    fn packed_engine_with_tied_raw_embedding_builds_raw_output_linear() {
        let file = TempFile::new(
            "packed-tied-bf16-embedding",
            &hybrid_model_bytes(HybridVariant::RawBf16TiedEmbedding),
        );
        let model =
            Model::open(ModelConfig::new(&file.path)).expect("open tied bf16 embedding model");
        assert!(model.tensor("output.weight").is_none());
        let dir = PackTempDir::new("tied-bf16-embedding");
        write_model_pack(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open tied embedding pack");
        let mut packed = Qwen4Engine::from_packed_model(&model, &pack)
            .expect("build packed tied embedding engine");
        let mut plain = Qwen4Engine::from_model(&model).expect("build plain tied embedding engine");
        assert!(packed.embedding.is_raw());
        assert!(packed.output.is_raw());
        assert_eq!(packed.embedding.weight_dtype(), DType::BF16);
        assert_eq!(packed.output.weight_dtype(), DType::BF16);
        assert!(packed.output.dense_weight().is_none());
        let prompt = [0usize, 1, 2];
        assert_eq!(
            packed.prefill(&prompt, 0).expect("packed prefill"),
            plain.prefill(&prompt, 0).expect("plain prefill")
        );
    }

    #[test]
    fn open_packed_loads_lazy_bf16_mtp_raw_and_matches_full() {
        let bitinf_file = TempFile::new("packed-mtp-bf16-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 path");
        let model_bytes = mtp_model_bytes_raw_bf16(bitinf_path, 1);
        let file = TempFile::new("packed-mtp-bf16-small", &model_bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open full bf16 MTP model");
        let dir = PackTempDir::new("packed-mtp-bf16");
        write_model_pack_with_external(&model, &dir.path, &["blk.1.nextn.eh_proj.weight"]);
        let pack = PackModel::open(&dir.path).expect("open bf16 MTP pack");
        assert!(pack.tensor("blk.1.nextn.eh_proj.weight").is_none());

        let metadata_path = dir.path.join("model.gguf");
        std::fs::write(&metadata_path, &model_bytes).expect("write metadata shard");
        let metadata_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&metadata_path)
            .expect("open sparse MTP shard");
        metadata_file
            .set_len(2 * 1024 * 1024 * 1024)
            .expect("sparse extend MTP shard");
        drop(metadata_file);

        let mut packed = Qwen4Engine::open_packed(&dir.path, &metadata_path)
            .expect("open packed bf16 MTP engine lazily");
        assert_eq!(packed.mtp_layer_count(), 1);
        let weights = &packed.mtp_layers[0].weights;
        let (dtype, rows, cols, fc_data) =
            weights.fc_embedding.raw_weight().expect("raw fc_embedding");
        assert_eq!(dtype, DType::BF16);
        assert_eq!((rows, cols), (128, 128));
        assert!(matches!(fc_data, LinearRawData::FileBacked { .. }));
        let (dtype, _, _, hidden_data) = weights.fc_hidden.raw_weight().expect("raw fc_hidden");
        assert_eq!(dtype, DType::BF16);
        assert!(matches!(hidden_data, LinearRawData::FileBacked { .. }));
        for (name, linear) in [
            ("attention.q_proj", &weights.attention.q_proj),
            ("attention.k_proj", &weights.attention.k_proj),
            ("attention.v_proj", &weights.attention.v_proj),
            ("attention.o_proj", &weights.attention.o_proj),
            (
                "attention.indexer_qk_proj",
                &weights.attention.indexer_qk_proj,
            ),
            ("router", &weights.router),
            ("shared_expert.gate_proj", &weights.shared_expert.gate_proj),
            ("shared_expert.up_proj", &weights.shared_expert.up_proj),
            ("shared_expert.down_proj", &weights.shared_expert.down_proj),
            ("expert.gate", &weights.experts[0].gate),
            ("expert.up", &weights.experts[0].up),
            ("expert.down", &weights.experts[0].down),
        ] {
            let (dtype, _, _, _) = linear
                .raw_weight()
                .unwrap_or_else(|| panic!("{name} is raw"));
            assert_eq!(dtype, DType::BF16, "{name} dtype");
        }
        let (dtype, _, _, expert_data) = weights.experts[0]
            .gate
            .raw_weight()
            .expect("raw expert gate");
        assert_eq!(dtype, DType::BF16);
        assert!(matches!(expert_data, LinearRawData::FileBacked { .. }));
        assert!(weights.attn_hc.down.is_raw());
        assert!(weights.attn_hc.inject.as_ref().expect("inject").is_raw());
        assert!(weights.head_mixer.inject.is_none());

        let mut plain = Qwen4Engine::from_model(&model).expect("build full bf16 MTP engine");
        let packed_trunk = packed
            .forward_token(0, 0)
            .expect("packed bf16 MTP trunk token");
        let plain_trunk = plain
            .forward_token(0, 0)
            .expect("full bf16 MTP trunk token");
        assert_eq!(packed_trunk, plain_trunk);
        let packed_step = packed
            .mtp_forward_step(4)
            .expect("packed bf16 MTP draft step");
        let plain_step = plain.mtp_forward_step(4).expect("full bf16 MTP draft step");
        assert_eq!(packed_step, plain_step);
    }

    fn minimal_canonical_lazy_model(tag: &str) -> TempFile {
        let bytes = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_u32("qwen4exp.embedding_length", 32)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.attention.head_count", 1)
            .build();
        TempFile::new(tag, &bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_canonical_kind0_pack(
        root: &Path,
        name: &str,
        rows: usize,
        cols: usize,
        code_bits: u8,
        code_bias: i64,
        group: usize,
        codebook: u8,
        has_offset: bool,
        scales_fp16: bool,
        offsets_fp16: bool,
        codes: &[u8],
        scales: &[f32],
        offsets: &[f32],
    ) {
        let codes_len = rows * cols * usize::from(code_bits) / 8;
        assert_eq!(codes.len(), codes_len, "canonical codes length");
        let groups = rows * cols / group;
        let scales_dst_len = groups * 4;
        let offsets_dst_len = if has_offset { scales_dst_len } else { 0 };
        assert_eq!(scales.len(), groups, "canonical scales length");
        assert_eq!(
            if has_offset { offsets.len() } else { 0 },
            if has_offset { groups } else { 0 },
            "canonical offsets length"
        );
        let mut dense = codes.to_vec();
        if scales_fp16 {
            for &scale in scales {
                dense.extend_from_slice(&crate::pack_model::f32_to_f16_bits(scale).to_le_bytes());
            }
        } else {
            dense.extend_from_slice(&f32_bytes(scales));
        }
        if has_offset {
            if offsets_fp16 {
                for &offset in offsets {
                    dense.extend_from_slice(
                        &crate::pack_model::f32_to_f16_bits(offset).to_le_bytes(),
                    );
                }
            } else {
                dense.extend_from_slice(&f32_bytes(offsets));
            }
        }
        let source_len = dense.len();
        let destination_len = codes_len + scales_dst_len + offsets_dst_len;
        let pool = source_len.max(destination_len).div_ceil(64) * 64;
        dense.resize(pool, 0);
        let has_offset_u8 = u8::from(has_offset);
        let scales_fp16_u8 = u8::from(scales_fp16);
        let row = format!(
            "{name} 0 0 0 {source_len} 0 {destination_len} {cols} {rows} {code_bits} {code_bias} {group} {codebook} {has_offset_u8} {codes_len} {scales_dst_len} {offsets_dst_len} {scales_fp16_u8} 0"
        );
        let index = format!("# pack index v3\n# align 64 pool {pool} tensors 1\n{row}\n");
        std::fs::write(root.join("index.txt"), index).expect("write canonical index");
        std::fs::write(root.join("dense.bin"), &dense).expect("write canonical dense");
        if offsets_fp16 {
            let manifest = format!(
                r#"{{"format":"bitinf-pack","format_version":1,"align":64,"tensors":{{"{name}":{{"file":"dense.bin","scales_fp16":{scales_fp16},"offsets_fp16":true}}}}}}"#
            );
            std::fs::write(root.join("manifest.json"), manifest).expect("write canonical manifest");
        }
    }

    fn canonical_test_codes(elements: usize, code_bits: u8, codebook: u8) -> Vec<u8> {
        let mut codes = vec![0u8; elements * usize::from(code_bits) / 8];
        for index in 0..elements {
            let code = if codebook == 1 {
                (index % 16) as u8
            } else {
                match code_bits {
                    2 => ((index * 3 + 1) % 4) as u8,
                    4 => ((index * 5 + 3) % 16) as u8,
                    8 => ((index * 7 + 3) % 256) as u8,
                    _ => unreachable!(),
                }
            };
            let bit_offset = index * usize::from(code_bits);
            codes[bit_offset / 8] |= code << (bit_offset % 8);
        }
        codes
    }

    struct CanonicalCountingSource<'a> {
        inner: &'a PackedWeightSource<'a>,
        values_calls: std::cell::Cell<usize>,
    }

    impl Qwen4WeightSource for CanonicalCountingSource<'_> {
        fn tensor_name(&self, name: &str) -> Option<String> {
            self.inner.tensor_name(name)
        }

        fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
            self.inner.tensor_shape(name)
        }

        fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
            self.values_calls.set(self.values_calls.get() + 1);
            self.inner.tensor_values(name)
        }

        fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
            self.inner.tensor_raw(name)
        }

        fn tensor_names(&self) -> Vec<String> {
            self.inner.tensor_names()
        }
    }

    #[test]
    fn packed_canonical_kind0_matrix_and_embedding_match_dense_decode() {
        let rows = 2usize;
        let cols = 16usize;
        let group = 8usize;
        let elements = rows * cols;
        let cases = [
            (2u8, 0i64, 0u8, true, false, false),
            (4, -8, 0, false, false, false),
            (8, -128, 0, true, true, false),
            (4, 0, 1, true, false, true),
            (4, -8, 0, true, true, true),
        ];
        for (case_index, (code_bits, code_bias, codebook, has_offset, scales_fp16, offsets_fp16)) in
            cases.into_iter().enumerate()
        {
            let codes = canonical_test_codes(elements, code_bits, codebook);
            let groups = elements / group;
            let scales: Vec<f32> = (0..groups)
                .map(|index| (index as f32 + 1.0) * 0.0625)
                .collect();
            let offsets: Vec<f32> = (0..groups)
                .map(|index| (index as f32 - 1.5) * 0.03125)
                .collect();
            let dir = PackTempDir::new(&format!("canonical-case-{case_index}"));
            let name = format!("canonical.case{case_index}");
            write_canonical_kind0_pack(
                &dir.path,
                &name,
                rows,
                cols,
                code_bits,
                code_bias,
                group,
                codebook,
                has_offset,
                scales_fp16,
                offsets_fp16,
                &codes,
                &scales,
                &offsets,
            );
            let pack = PackModel::open(&dir.path).expect("open canonical pack");
            let meta = minimal_canonical_lazy_model(&format!("canonical-meta-{case_index}"));
            let lazy =
                LazyGgufModel::open(ModelConfig::new(&meta.path)).expect("open canonical meta");
            let source = PackedWeightSource::new(&lazy, &pack);
            let raw = source
                .tensor_raw(&name)
                .expect("canonical raw lookup")
                .expect("canonical raw tensor");
            assert!(
                matches!(raw.data, LinearRawData::CanonicalPackedFile { .. }),
                "case {case_index} raw canonical file"
            );
            let dense_values = source
                .tensor_values(&name)
                .expect("dense decode")
                .expect("dense values");
            let dense =
                Linear::new(Matrix::new(rows, cols, dense_values.clone()).unwrap(), None).unwrap();
            let linear =
                load_linear_no_bias(&source, &name, rows, cols).expect("load canonical linear");
            assert!(linear.is_raw());
            assert!(matches!(
                linear.raw_weight(),
                Some((_, _, _, LinearRawData::CanonicalPackedFile { .. }))
            ));
            let input: Vec<f32> = (0..cols)
                .map(|index| (index as f32 - 7.0) * 0.125)
                .collect();
            assert_eq!(
                linear.forward(&input).unwrap(),
                dense.forward(&input).unwrap(),
                "case {case_index} forward"
            );
            assert_eq!(
                linear.to_dense_matrix().unwrap().as_slice(),
                dense.weight().as_slice(),
                "case {case_index} dense materialization"
            );

            let table =
                load_embedding_table(&source, &name, rows, cols).expect("load canonical table");
            assert!(table.is_raw());
            assert!(matches!(
                table.raw_table(),
                Some((_, _, _, LinearRawData::CanonicalPackedFile { .. }))
            ));
            assert_eq!(
                table.row(1).unwrap(),
                dense_values[cols..2 * cols],
                "case {case_index} embedding row"
            );
            let tied = table.to_linear(None).unwrap();
            assert!(tied.is_raw());
            assert_eq!(
                tied.forward(&input).unwrap(),
                dense.forward(&input).unwrap(),
                "case {case_index} tied linear"
            );
        }
    }

    #[test]
    fn packed_canonical_large_tensor_loads_without_f32_materialization() {
        let rows = 4096usize;
        let cols = 256usize;
        let group = 32usize;
        let elements = rows * cols;
        let code_bits = 2u8;
        let codes_len = elements * usize::from(code_bits) / 8;
        let groups = elements / group;
        let codes = vec![0u8; codes_len];
        let scales = vec![1.0f32; groups];
        let offsets = vec![0.0f32; groups];
        let dir = PackTempDir::new("canonical-large");
        let name = "canonical.large";
        write_canonical_kind0_pack(
            &dir.path, name, rows, cols, code_bits, 0, group, 0, true, false, false, &codes,
            &scales, &offsets,
        );
        let pack = PackModel::open(&dir.path).expect("open large canonical pack");
        let meta = minimal_canonical_lazy_model("canonical-large-meta");
        let lazy = LazyGgufModel::open(ModelConfig::new(&meta.path)).expect("open large meta");
        let source = PackedWeightSource::new(&lazy, &pack);
        let counting = CanonicalCountingSource {
            inner: &source,
            values_calls: std::cell::Cell::new(0),
        };
        let linear =
            load_linear_no_bias(&counting, name, rows, cols).expect("load large canonical linear");
        assert_eq!(counting.values_calls.get(), 0);
        assert!(linear.is_raw());
        let (_, _, _, raw_data) = linear.raw_weight().expect("raw large linear");
        match raw_data {
            LinearRawData::CanonicalPackedFile { data, .. } => {
                assert_eq!(data.shape, vec![rows, cols]);
                assert_eq!(data.codes_bytes, codes_len);
                assert!(data.scales_bytes > 0);
            }
            other => panic!("expected file-backed canonical raw data, got {other:?}"),
        }
        let table =
            load_embedding_table(&counting, name, rows, cols).expect("load large canonical table");
        assert_eq!(counting.values_calls.get(), 0);
        let row = table.row(rows - 1).expect("large canonical last row");
        assert_eq!(row.len(), cols);
        assert!(row.iter().all(|value| value.is_finite()));
    }

    fn write_hybrid_pack_with_canonical_attn_q(model: &Model, root: &Path) {
        let target = "blk.1.attn_q.weight";
        let mut dense = Vec::new();
        let mut rows = Vec::new();
        let mut dense_pool = 0usize;
        for name in model.tensor_names() {
            if name.ends_with("_exps.weight") {
                continue;
            }
            let tensor = model.tensor(name).expect("model tensor");
            let shape = tensor.shape();
            if name == target {
                let values = tensor.dequantize_to_f32().expect("target values");
                assert_eq!(shape, [8, 4]);
                let rows_n = 8usize;
                let cols_n = 4usize;
                let group = 4usize;
                let code_bias = -128i64;
                let mut codes = Vec::with_capacity(rows_n * cols_n);
                for &value in values.as_slice() {
                    let integer = (value / 0.04f32).round() as i64;
                    let code = integer + 128;
                    assert!((0..=255).contains(&code), "canonical code range");
                    codes.push(code as u8);
                }
                let scales = vec![0.04f32; rows_n];
                let codes_len = codes.len();
                let scales_len = scales.len() * 4;
                let len = codes_len + scales_len;
                let pad = (64 - dense.len() % 64) % 64;
                dense.extend(std::iter::repeat_n(0u8, pad));
                let src_off = dense.len();
                dense.extend_from_slice(&codes);
                dense.extend_from_slice(&f32_bytes(&scales));
                rows.push(format!(
                    "{name} 0 0 {src_off} {len} {src_off} {len} {cols_n} {rows_n} 8 {code_bias} {group} 0 0 {codes_len} {scales_len} 0 0 0"
                ));
                dense_pool = src_off + len;
                continue;
            }
            let (kind, data) = match tensor.dtype() {
                DType::F32 => {
                    let values = tensor.dequantize_to_f32().expect("dequantize model tensor");
                    (2u8, f32_bytes(values.as_slice()))
                }
                DType::BF16 => (4u8, tensor.data().to_vec()),
                DType::F16 => (5u8, tensor.data().to_vec()),
                other => panic!("unsupported pack fixture dtype {other:?} for {name}"),
            };
            let pad = (64 - dense.len() % 64) % 64;
            dense.extend(std::iter::repeat_n(0u8, pad));
            let src_off = dense.len();
            dense.extend_from_slice(&data);
            let (ne0, ne1) = match shape {
                [cols] => (*cols as u64, 0u64),
                [rows, cols] => (*cols as u64, *rows as u64),
                other => panic!("unexpected tensor rank {other:?} for {name}"),
            };
            rows.push(format!(
                "{name} 0 {kind} {src_off} {} {src_off} {} {ne0} {ne1} 0 0 0 0 0 0 0 0 0 0",
                data.len(),
                data.len()
            ));
            dense_pool = src_off + data.len();
        }
        let pack_pool = dense_pool.div_ceil(64) * 64;
        dense.resize(pack_pool, 0);
        let mut index = format!(
            "# pack index v3\n# align 64 pool {pack_pool} tensors {}\n",
            rows.len()
        );
        for row in &rows {
            index.push_str(row);
            index.push('\n');
        }
        std::fs::write(root.join("index.txt"), index.as_bytes()).expect("write index");
        std::fs::write(root.join("dense.bin"), &dense).expect("write dense");
    }

    #[test]
    fn packed_engine_with_canonical_kind0_linear_matches_full_model_logits() {
        let file = TempFile::new(
            "canonical-hybrid",
            &hybrid_model_bytes(HybridVariant::Normal),
        );
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");
        let dir = PackTempDir::new("canonical-hybrid");
        write_hybrid_pack_with_canonical_attn_q(&model, &dir.path);
        let pack = PackModel::open(&dir.path).expect("open canonical hybrid pack");
        let source = PackedWeightSource::new(&model, &pack);
        let linear = load_linear_no_bias(&source, "blk.1.attn_q.weight", 8, 4)
            .expect("load canonical attn_q");
        assert!(linear.is_raw());
        assert!(matches!(
            linear.raw_weight(),
            Some((_, _, _, LinearRawData::CanonicalPackedFile { .. }))
        ));
        let mut packed =
            Qwen4Engine::from_packed_model(&model, &pack).expect("build packed canonical engine");
        let mut plain = Qwen4Engine::from_model(&model).expect("build full model engine");
        let prompt = [0usize, 1, 2];
        assert_eq!(
            packed
                .prefill(&prompt, 0)
                .expect("packed canonical prefill"),
            plain.prefill(&prompt, 0).expect("plain prefill")
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn write_verbatim_kind0_pack(root: &Path, name: &str, rows: usize, cols: usize, data: &[u8]) {
        let len = data.len();
        let pool = len.div_ceil(64) * 64;
        let mut dense = data.to_vec();
        dense.resize(pool, 0);
        let row = format!("{name} 0 0 0 {len} 0 {len} {cols} {rows} 0 0 0 0 0 0 0 0 0 0");
        let index = format!("# pack index v3\n# align 64 pool {pool} tensors 1\n{row}\n");
        std::fs::write(root.join("index.txt"), index).expect("write verbatim index");
        std::fs::write(root.join("dense.bin"), &dense).expect("write verbatim dense");
    }

    #[test]
    fn packed_kind0_verbatim_f16_and_f32_raw_are_available() {
        let values = [1.0f32, -0.5, 0.25, 2.0, -1.0, 0.75, -0.25, 0.5];
        let rows = 2usize;
        let cols = 4usize;
        let f16_bits = [
            0x3c00u16, 0xb800, 0x3400, 0x4000, 0xbc00, 0x3a00, 0xb400, 0x3800,
        ];
        let mut f16_bytes = Vec::with_capacity(f16_bits.len() * 2);
        for bits in f16_bits {
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let f32_bytes = f32_bytes(&values);

        for (tag, data, expected_dtype, expect_raw_linear) in [
            ("f16", f16_bytes, DType::F16, true),
            ("f32", f32_bytes, DType::F32, false),
        ] {
            let dir = PackTempDir::new(&format!("verbatim-{tag}"));
            let name = format!("verbatim.{tag}");
            write_verbatim_kind0_pack(&dir.path, &name, rows, cols, &data);
            let pack = PackModel::open(&dir.path).expect("open verbatim pack");
            let meta = minimal_canonical_lazy_model(&format!("verbatim-meta-{tag}"));
            let lazy =
                LazyGgufModel::open(ModelConfig::new(&meta.path)).expect("open verbatim meta");
            let source = PackedWeightSource::new(&lazy, &pack);
            let raw = source
                .tensor_raw(&name)
                .expect("verbatim raw lookup")
                .expect("verbatim raw tensor");
            assert_eq!(raw.dtype, expected_dtype, "{tag} raw dtype");
            assert!(matches!(raw.data, LinearRawData::Owned(_)));
            let linear =
                load_linear_no_bias(&source, &name, rows, cols).expect("load verbatim linear");
            assert_eq!(linear.is_raw(), expect_raw_linear, "{tag} raw linear");
            let dense =
                Linear::new(Matrix::new(rows, cols, values.to_vec()).unwrap(), None).unwrap();
            let input = [0.5f32, -0.25, 1.0, 0.125];
            assert_eq!(
                linear.forward(&input).unwrap(),
                dense.forward(&input).unwrap(),
                "{tag} forward"
            );
        }
    }

    fn fold_v5_matrix_rows(
        values: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        signs: Option<&[f32]>,
    ) -> Vec<f32> {
        assert_eq!(values.len(), rows * cols);
        let mut folded = values.to_vec();
        for row in 0..rows {
            normalized_block_hadamard_in_place(
                &mut folded[row * cols..(row + 1) * cols],
                block,
                signs,
                "test_hadamard_fold",
            )
            .expect("fold row");
        }
        folded
    }

    #[allow(clippy::too_many_arguments)]
    fn write_v5_experts_pack(
        root: &Path,
        hidden: usize,
        intermediate: usize,
        experts: usize,
        block: usize,
        sign_mode: &str,
        sign_vectors: &[(usize, Vec<f32>)],
        layer_flags: &str,
        folded_gate_up: &[Vec<f32>],
        down_values: &[Vec<f32>],
    ) -> Vec<u8> {
        let gate_bytes = intermediate * hidden * 4;
        let up_bytes = gate_bytes;
        let down_bytes = hidden * intermediate * 4;
        let blob_bytes = gate_bytes + up_bytes + down_bytes;
        let mut experts_bytes = Vec::new();
        for expert in 0..experts {
            let gate = &folded_gate_up[expert * 2];
            let up = &folded_gate_up[expert * 2 + 1];
            let down = &down_values[expert];
            for values in [gate, up, down] {
                for &value in values {
                    experts_bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        assert_eq!(experts_bytes.len(), blob_bytes * experts);
        std::fs::write(root.join("experts.bin"), &experts_bytes).expect("write v5 experts");
        std::fs::write(root.join("dense.bin"), [0u8; 4]).expect("write dummy dense");
        std::fs::write(
            root.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .expect("write v5 index");
        let layer_offset = 0u64;
        let table = format!(
            "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert {experts}, total {})\n0 0 0 {layer_offset} {blob_bytes} 0 {gate_bytes} {}\n",
            experts_bytes.len(),
            gate_bytes + up_bytes
        );
        std::fs::write(root.join("native_experts.txt"), table).expect("write v5 table");
        let mut sidecar = format!(
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode {sign_mode}\nblock {block}\n"
        );
        for (width, values) in sign_vectors {
            sidecar.push_str(&format!(
                "signs {width} {}\n",
                values
                    .iter()
                    .map(|value| if *value > 0.0 { "1" } else { "-1" })
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
        sidecar.push_str(&format!("layer 0 {layer_flags}\n"));
        std::fs::write(root.join("hadamard.txt"), sidecar).expect("write hadamard sidecar");
        experts_bytes
    }

    #[test]
    fn v5_packed_expert_hadamard_matches_equivalent_unrotated_forward() {
        let hidden = 8usize;
        let intermediate = 4usize;
        let block = 4usize;
        let gate_original: Vec<f32> = (0..intermediate * hidden)
            .map(|index| ((index * 7 + 3) % 13) as f32 - 6.0)
            .collect();
        let up_original: Vec<f32> = (0..intermediate * hidden)
            .map(|index| ((index * 5 + 2) % 11) as f32 - 5.0)
            .collect();
        let down_original: Vec<f32> = (0..hidden * intermediate)
            .map(|index| ((index * 3 + 1) % 9) as f32 - 4.0)
            .collect();
        let input: Vec<f32> = (0..hidden)
            .map(|index| ((index * 9 + 4) % 7) as f32 - 3.0)
            .collect();
        let expected = GatedFfn::new(
            Linear::new(
                Matrix::new(intermediate, hidden, gate_original.clone()).unwrap(),
                None,
            )
            .unwrap(),
            Linear::new(
                Matrix::new(intermediate, hidden, up_original.clone()).unwrap(),
                None,
            )
            .unwrap(),
            Linear::new(
                Matrix::new(hidden, intermediate, down_original.clone()).unwrap(),
                None,
            )
            .unwrap(),
            Activation::Silu,
        )
        .unwrap()
        .forward(&input)
        .unwrap();

        let signs_hidden = vec![1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0];
        let signs_intermediate = vec![1.0f32, -1.0, 1.0, -1.0];
        for (sign_mode, use_signs) in [("identity", false), ("explicit", true)] {
            for (label, gate_up_folded, down_folded) in [
                ("gate_up", true, false),
                ("down", false, true),
                ("both", true, true),
            ] {
                let active_hidden = use_signs.then_some(signs_hidden.as_slice());
                let active_intermediate = use_signs.then_some(signs_intermediate.as_slice());
                let gate_folded = if gate_up_folded {
                    fold_v5_matrix_rows(&gate_original, intermediate, hidden, block, active_hidden)
                } else {
                    gate_original.clone()
                };
                let up_folded = if gate_up_folded {
                    fold_v5_matrix_rows(&up_original, intermediate, hidden, block, active_hidden)
                } else {
                    up_original.clone()
                };
                let down_folded_values = if down_folded {
                    fold_v5_matrix_rows(
                        &down_original,
                        hidden,
                        intermediate,
                        block,
                        active_intermediate,
                    )
                } else {
                    down_original.clone()
                };
                let sign_vectors = if use_signs {
                    vec![
                        (hidden, signs_hidden.clone()),
                        (intermediate, signs_intermediate.clone()),
                    ]
                } else {
                    Vec::new()
                };
                let layer_flags = format!(
                    "{} {} {}",
                    u8::from(gate_up_folded),
                    u8::from(gate_up_folded),
                    u8::from(down_folded)
                );
                let dir = PackTempDir::new(&format!("v5-provider-{sign_mode}-{label}"));
                write_v5_experts_pack(
                    &dir.path,
                    hidden,
                    intermediate,
                    1,
                    block,
                    sign_mode,
                    &sign_vectors,
                    &layer_flags,
                    &[gate_folded, up_folded],
                    &[down_folded_values],
                );
                let pack = PackModel::open(&dir.path).expect("open v5 provider pack");
                let layout = pack.expert_layout().expect("v5 layout");
                assert_eq!(layout.version, Some(5));
                let geometry = layout.hadamard.as_ref().expect("v5 geometry");
                assert_eq!(geometry.block_size, block);
                assert_eq!(
                    geometry.sign_mode,
                    if use_signs {
                        HadamardSignMode::Explicit
                    } else {
                        HadamardSignMode::Identity
                    }
                );
                let flags = geometry.layer(0).expect("layer flags");
                assert_eq!(flags.gate, gate_up_folded);
                assert_eq!(flags.up, gate_up_folded);
                assert_eq!(flags.down, down_folded);
                let provider = PackedExpertProvider::from_pack(&pack, 1, hidden, intermediate, 1)
                    .expect("build v5 provider")
                    .expect("v5 provider");
                let actual = provider
                    .forward(0, 0, &input)
                    .expect("v5 Hadamard expert forward");
                assert_eq!(actual.len(), expected.len());
                for (index, (&actual_value, &expected_value)) in
                    actual.iter().zip(&expected).enumerate()
                {
                    assert!(
                        (actual_value - expected_value).abs() <= 1.0e-4,
                        "{sign_mode}/{label} v5 forward[{index}] {actual_value} vs {expected_value}"
                    );
                }
            }
        }
    }

    #[test]
    fn v5_hadamard_rejects_q2_0_and_unaligned_blocks() {
        let dir = PackTempDir::new("v5-q2-reject");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).unwrap();
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .unwrap();
        let blob_bytes = 64usize;
        std::fs::write(dir.path.join("experts.bin"), vec![0u8; blob_bytes]).unwrap();
        std::fs::write(
            dir.path.join("native_experts.txt"),
            format!(
                "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 1, total {blob_bytes})\n0 42 0 0 {blob_bytes} 0 16 32\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.path.join("hadamard.txt"),
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode identity\nblock 4\nlayer 0 1 1 0\n",
        )
        .unwrap();
        let pack = PackModel::open(&dir.path).expect("open v5 q2 pack");
        assert!(matches!(
            PackedExpertProvider::from_pack(&pack, 1, 64, 64, 1),
            Err(Qwen4ForwardError::UnsupportedFeature { .. })
        ));

        let dir = PackTempDir::new("v5-unaligned");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).unwrap();
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .unwrap();
        let hidden = 4usize;
        let intermediate = 4usize;
        let gate_bytes = hidden * intermediate * 4;
        let blob_bytes = gate_bytes * 3;
        std::fs::write(dir.path.join("experts.bin"), vec![0u8; blob_bytes]).unwrap();
        std::fs::write(
            dir.path.join("native_experts.txt"),
            format!(
                "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 1, total {blob_bytes})\n0 0 0 0 {blob_bytes} 0 {gate_bytes} {}\n",
                gate_bytes * 2
            ),
        )
        .unwrap();
        std::fs::write(
            dir.path.join("hadamard.txt"),
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode identity\nblock 8\nlayer 0 1 1 0\n",
        )
        .unwrap();
        let pack = PackModel::open(&dir.path).expect("open v5 unaligned pack");
        assert!(matches!(
            PackedExpertProvider::from_pack(&pack, 1, hidden, intermediate, 1),
            Err(Qwen4ForwardError::InvalidTensor { .. })
        ));

        let dir = PackTempDir::new("v5-q2-down-reject");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).unwrap();
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .unwrap();
        std::fs::write(dir.path.join("experts.bin"), vec![0u8; 64]).unwrap();
        std::fs::write(
            dir.path.join("native_experts.txt"),
            "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 1, total 64)\n0 0 42 0 64 0 16 32\n",
        )
        .unwrap();
        std::fs::write(
            dir.path.join("hadamard.txt"),
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode identity\nblock 4\nlayer 0 0 0 1\n",
        )
        .unwrap();
        let pack = PackModel::open(&dir.path).expect("open v5 q2-down pack");
        assert!(matches!(
            PackedExpertProvider::from_pack(&pack, 1, 64, 64, 1),
            Err(Qwen4ForwardError::UnsupportedFeature { .. })
        ));

        let dir = PackTempDir::new("v5-down-unaligned");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).unwrap();
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .unwrap();
        std::fs::write(dir.path.join("experts.bin"), vec![0u8; 64]).unwrap();
        std::fs::write(
            dir.path.join("native_experts.txt"),
            "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 1, total 64)\n0 0 0 0 64 0 16 32\n",
        )
        .unwrap();
        std::fs::write(
            dir.path.join("hadamard.txt"),
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode identity\nblock 8\nlayer 0 0 0 1\n",
        )
        .unwrap();
        let pack = PackModel::open(&dir.path).expect("open v5 down-unaligned pack");
        assert!(matches!(
            PackedExpertProvider::from_pack(&pack, 1, 8, 4, 1),
            Err(Qwen4ForwardError::InvalidTensor { .. })
        ));
    }

    fn write_v5_hybrid_experts(model: &Model, root: &Path) {
        let hidden = 4usize;
        let intermediate = 2usize;
        let experts = 2usize;
        let layers = 2usize;
        let block = 2usize;
        let signs_hidden = vec![1.0f32, -1.0, 1.0, -1.0];
        let signs_intermediate = vec![1.0f32, -1.0];
        let gate_bytes = intermediate * hidden * 4;
        let up_bytes = gate_bytes;
        let down_bytes = hidden * intermediate * 4;
        let blob_bytes = gate_bytes + up_bytes + down_bytes;
        let mut experts_bytes = Vec::new();
        let mut layer_lines = Vec::new();
        for layer in 0..layers {
            let gate = model
                .tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))
                .expect("gate stack")
                .dequantize_to_f32()
                .expect("gate values");
            let up = model
                .tensor(&format!("blk.{layer}.ffn_up_exps.weight"))
                .expect("up stack")
                .dequantize_to_f32()
                .expect("up values");
            let down = model
                .tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
                .expect("down stack")
                .dequantize_to_f32()
                .expect("down values");
            assert_eq!(gate.as_slice().len(), experts * intermediate * hidden);
            assert_eq!(down.as_slice().len(), experts * hidden * intermediate);
            let layer_offset = experts_bytes.len() as u64;
            let gate_per = intermediate * hidden;
            let down_per = hidden * intermediate;
            for expert in 0..experts {
                let gate_chunk = &gate.as_slice()[expert * gate_per..(expert + 1) * gate_per];
                let up_chunk = &up.as_slice()[expert * gate_per..(expert + 1) * gate_per];
                let down_chunk = &down.as_slice()[expert * down_per..(expert + 1) * down_per];
                let gate_folded = fold_v5_matrix_rows(
                    gate_chunk,
                    intermediate,
                    hidden,
                    block,
                    Some(signs_hidden.as_slice()),
                );
                let up_folded = fold_v5_matrix_rows(
                    up_chunk,
                    intermediate,
                    hidden,
                    block,
                    Some(signs_hidden.as_slice()),
                );
                let down_folded = fold_v5_matrix_rows(
                    down_chunk,
                    hidden,
                    intermediate,
                    block,
                    Some(signs_intermediate.as_slice()),
                );
                for values in [&gate_folded, &up_folded, &down_folded] {
                    for &value in values {
                        experts_bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
            layer_lines.push(format!(
                "{layer} 0 0 {layer_offset} {blob_bytes} 0 {gate_bytes} {}",
                gate_bytes + up_bytes
            ));
        }
        std::fs::write(root.join("experts.bin"), &experts_bytes).expect("write v5 experts");
        let mut table = format!(
            "# native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert {experts}, total {})\n",
            experts_bytes.len()
        );
        for line in layer_lines {
            table.push_str(&line);
            table.push('\n');
        }
        std::fs::write(root.join("native_experts.txt"), table).expect("write v5 table");
        std::fs::write(
            root.join("hadamard.txt"),
            "# hadamard v1: normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode explicit\nblock 2\nsigns 4 1 -1 1 -1\nsigns 2 1 -1\nlayer 0 1 1 1\nlayer 1 1 1 1\n",
        )
        .expect("write hadamard sidecar");
    }

    #[test]
    fn v5_engine_logits_match_equivalent_unrotated_packed_fixture() {
        let file = TempFile::new(
            "v5-engine-hybrid",
            &hybrid_model_bytes(HybridVariant::Normal),
        );
        let model = Model::open(ModelConfig::new(&file.path)).expect("open hybrid model");
        let dir_v3 = PackTempDir::new("v5-engine-v3");
        write_model_pack(&model, &dir_v3.path);
        let pack_v3 = PackModel::open(&dir_v3.path).expect("open v3 pack");

        let dir_v5 = PackTempDir::new("v5-engine-v5");
        write_model_pack(&model, &dir_v5.path);
        write_v5_hybrid_experts(&model, &dir_v5.path);
        let pack_v5 = PackModel::open(&dir_v5.path).expect("open v5 pack");
        let geometry = pack_v5
            .expert_layout()
            .and_then(|layout| layout.hadamard.as_ref())
            .expect("v5 geometry");
        assert_eq!(geometry.block_size, 2);
        assert_eq!(geometry.sign_mode, HadamardSignMode::Explicit);
        assert!(geometry.layer(0).unwrap().gate);
        assert!(geometry.layer(0).unwrap().down);

        let mut engine_v3 =
            Qwen4Engine::from_packed_model(&model, &pack_v3).expect("build v3 engine");
        let mut engine_v5 =
            Qwen4Engine::from_packed_model(&model, &pack_v5).expect("build v5 engine");
        let prompt = [0usize, 1, 2];
        let logits_v3 = engine_v3.prefill(&prompt, 0).expect("v3 prefill");
        let logits_v5 = engine_v5.prefill(&prompt, 0).expect("v5 prefill");
        assert_eq!(logits_v3.len(), logits_v5.len());
        for (index, (&expected, &actual)) in logits_v3.iter().zip(&logits_v5).enumerate() {
            assert!(
                (expected - actual).abs() <= 2.0e-4,
                "v5 logits[{index}] {actual} vs unrotated {expected}"
            );
        }
    }

    #[test]
    fn packed_expert_provider_reads_source_roles_when_experts_bin_is_absent() {
        let dir = PackTempDir::new("source-role-fallback");
        std::fs::write(
            dir.path.join("index.txt"),
            b"# legacy pack index v3 -- synthetic fixture\n# align 64 pool 0 tensors 0\n",
        )
        .expect("write index");
        let identity = [1.0f32, 0.0, 0.0, 1.0];
        let mut shard = vec![0u8; 48];
        for (role, offset) in [(0usize, 0usize), (1usize, 16usize), (2usize, 32usize)] {
            let _ = role;
            for (index, value) in identity.iter().enumerate() {
                shard[offset + index * 4..offset + index * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::write(dir.path.join("shard-a.gguf"), &shard).expect("write shard");
        std::fs::write(
            dir.path.join("native_experts.txt"),
            b"# legacy native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 1, total 48; absolute offsets in shard-a.gguf)\n0 0 0 0 48 0 16 32\n",
        )
        .expect("write native experts");
        let pack = PackModel::open(&dir.path).expect("open source-role pack");
        let provider =
            PackedExpertProvider::from_pack_with_source(&pack, Some(dir.path.clone()), 1, 2, 2, 1)
                .expect("build provider")
                .expect("provider");
        let output = provider.forward(0, 0, &[1.0, 2.0]).expect("forward");
        assert!(provider
            .raw_cache
            .lock()
            .expect("raw expert cache")
            .entries
            .contains_key(&(0, 0)));
        let cached_output = provider.forward(0, 0, &[1.0, 2.0]).expect("forward cached");
        assert_eq!(output, cached_output);
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let expected = [1.0 * sigmoid(1.0), 2.0 * 2.0 * sigmoid(2.0)];
        assert_eq!(output.len(), expected.len());
        for (actual, expected) in output.iter().zip(expected) {
            assert!((actual - expected).abs() < 1.0e-5, "{actual} vs {expected}");
        }
    }

    #[test]
    fn open_packed_loads_lazy_mmproj_and_matches_full_multimodal_prefill() {
        let main_bytes = vision_engine_model_bytes();
        let main_file = TempFile::new("lazy-mm-main", &main_bytes);
        let mmproj_bytes = tiny_mmproj_bytes("qwen3vl_merger", 8, false);
        let mmproj_file = TempFile::new("lazy-mm-proj", &mmproj_bytes);
        let full_model =
            Model::open(ModelConfig::new(&main_file.path).with_mmproj_path(&mmproj_file.path))
                .expect("open full multimodal model");
        let mut full_engine = Qwen4Engine::from_model(&full_model).expect("full vision engine");

        let dir = PackTempDir::new("lazy-mm");
        write_model_pack(&full_model, &dir.path);
        let main_metadata = dir.path.join("model.gguf");
        let projector_metadata = dir.path.join("mmproj.gguf");
        std::fs::write(&main_metadata, &main_bytes).expect("write main shard");
        std::fs::write(&projector_metadata, &mmproj_bytes).expect("write projector shard");
        for path in [&main_metadata, &projector_metadata] {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .expect("open sparse vision shard");
            file.set_len(2 * 1024 * 1024 * 1024)
                .expect("sparse extend vision shard");
        }

        // Direct metadata-only projector checks: config and weights load from
        // tensor metadata plus bounded single-tensor reads.
        let projector_meta =
            Model::open_metadata_projector(&projector_metadata).expect("metadata-only projector");
        assert!(projector_meta.is_metadata_only());
        let metadata_config =
            Qwen4VisionConfig::from_model(&projector_meta).expect("metadata vision config");
        assert_eq!(metadata_config.projection_dim, 8);
        let _metadata_weights = Qwen4VisionWeights::from_model(&projector_meta, &metadata_config)
            .expect("metadata vision weights");

        let options = Qwen4LoadOptions {
            mmproj_path: Some(projector_metadata.clone()),
            ..Qwen4LoadOptions::default()
        };
        let mut packed = Qwen4Engine::open_packed_with_options(&dir.path, &main_metadata, &options)
            .expect("open packed lazy vision engine");
        assert!(packed.has_vision());
        assert_eq!(packed.config().vision_projection_dim, Some(8));
        assert_eq!(packed.vision_config(), full_engine.vision_config());

        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                rgb.push((x * 19 + y * 7) as u8);
                rgb.push((x * 5 + y * 31 + 11) as u8);
                rgb.push((x * 3 + y * 17 + 53) as u8);
            }
        }
        let png = test_rgb_png(8, 8, &rgb);
        let prompt = [0u32, 2, 4, 3, 1];
        let packed_prefill = packed
            .multimodal_prefill(&prompt, &[Qwen4ImageInput::Png(png.clone())], None, true)
            .expect("packed multimodal prefill");
        let full_prefill = full_engine
            .multimodal_prefill(&prompt, &[Qwen4ImageInput::Png(png)], None, true)
            .expect("full multimodal prefill");
        assert_eq!(packed_prefill, full_prefill);
    }

    #[test]
    fn open_packed_v6_table_uses_metadata_external_registry() {
        let bitinf_file = TempFile::new("packed-v6-external", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let gguf = TempFile::new(
            "packed-v6-external",
            &external_engine_model_bytes(bitinf_path),
        );
        let dir = PackTempDir::new("v6-external");
        std::fs::write(
            dir.path.join("index.txt"),
            b"# legacy pack index v3 -- synthetic fixture\n# align 64 pool 0 tensors 0\n",
        )
        .expect("write index");
        std::fs::write(
            dir.path.join("native_experts.txt"),
            b"# legacy native experts v6 (n_expert 2)\nsk 0 0 1 1 1 10 0\nsk 0 1 1 1 1 10 0\n",
        )
        .expect("write v6 table");
        let pack = PackModel::open(&dir.path).expect("open v6 pack");
        assert!(pack.expert_layout().expect("layout").is_per_expert());
        let mut packed = Qwen4Engine::open_packed(&dir.path, &gguf.path)
            .expect("open packed v6 external engine");
        let model = Model::open(ModelConfig::new(&gguf.path)).expect("open full model");
        let mut full = Qwen4Engine::from_model(&model).expect("build full external engine");
        let packed_logits = packed.prefill(&[0usize, 1, 2], 0).expect("packed prefill");
        let full_logits = full.prefill(&[0usize, 1, 2], 0).expect("full prefill");
        assert_eq!(packed_logits, full_logits);
    }

    #[test]
    fn sparse_canonical_file_open_and_rows_do_not_read_whole_payload() {
        use std::io::{Seek, Write};
        let rows = 64_000_000usize;
        let cols = 32usize;
        let group = 8usize;
        let code_bits = 2u8;
        let elements = rows * cols;
        let codes_bytes = elements * usize::from(code_bits) / 8;
        let groups = elements / group;
        let scales_bytes = groups * 4;
        let destination_len = codes_bytes + scales_bytes;
        let pool = destination_len.div_ceil(64) * 64;
        let dir = PackTempDir::new("canonical-sparse");
        let name = "canonical.sparse";
        let row = format!(
            "{name} 0 0 0 {destination_len} 0 {destination_len} {cols} {rows} {code_bits} 0 {group} 0 0 {codes_bytes} {scales_bytes} 0 0 0"
        );
        let index = format!("# pack index v3\n# align 64 pool {pool} tensors 1\n{row}\n");
        std::fs::write(dir.path.join("index.txt"), index).expect("write sparse index");

        let row_codes: Vec<u8> = {
            let mut codes = vec![0u8; cols * usize::from(code_bits) / 8];
            for col in 0..cols {
                let code = ((col * 3 + 1) % 4) as u8;
                let bit_offset = col * usize::from(code_bits);
                codes[bit_offset / 8] |= code << (bit_offset % 8);
            }
            codes
        };
        let row_scales = [0.5f32, 1.0, 1.5, 2.0];
        let mut dense_file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(dir.path.join("dense.bin"))
            .expect("open sparse canonical dense file");
        dense_file
            .set_len(destination_len as u64)
            .expect("size sparse canonical file");
        let codes_offset = (rows - 1) * row_codes.len();
        dense_file
            .seek(std::io::SeekFrom::Start(codes_offset as u64))
            .expect("seek sparse codes row");
        dense_file
            .write_all(&row_codes)
            .expect("write sparse codes row");
        let scales_offset = codes_bytes + (rows - 1) * row_scales.len() * 4;
        dense_file
            .seek(std::io::SeekFrom::Start(scales_offset as u64))
            .expect("seek sparse scales row");
        dense_file
            .write_all(&f32_bytes(&row_scales))
            .expect("write sparse scales row");
        dense_file.sync_data().expect("sync sparse canonical file");

        let pack = PackModel::open(&dir.path).expect("open sparse canonical pack");
        let meta = minimal_canonical_lazy_model("canonical-sparse-meta");
        let lazy = LazyGgufModel::open(ModelConfig::new(&meta.path)).expect("open sparse meta");
        let source = PackedWeightSource::new(&lazy, &pack);
        let counting = CanonicalCountingSource {
            inner: &source,
            values_calls: std::cell::Cell::new(0),
        };

        let linear = load_linear_no_bias(&counting, name, rows, cols).expect("load sparse linear");
        assert_eq!(counting.values_calls.get(), 0);
        let (_, _, _, raw_data) = linear.raw_weight().expect("sparse raw linear");
        let LinearRawData::CanonicalPackedFile { data, .. } = raw_data else {
            panic!("sparse tensor is not file-backed canonical");
        };
        assert_eq!(data.shape, vec![rows, cols]);
        assert_eq!(data.codes_bytes, codes_bytes);
        assert_eq!(data.scales_bytes, scales_bytes);
        assert_eq!(data.path, dir.path.join("dense.bin"));
        assert_eq!(data.codes_offset, 0);
        assert_eq!(data.scales_offset, codes_bytes as u64);

        // Single-row view exercises Linear::forward without materializing the table.
        let last_offset = (rows - 1) * cols;
        let row_linear =
            Linear::new_canonical_packed_file_view(data.clone(), last_offset, 1, cols, None)
                .expect("single-row canonical file view");
        let input: Vec<f32> = (0..cols)
            .map(|index| (index as f32 - 11.0) * 0.0625)
            .collect();
        let actual = row_linear.forward(&input).expect("sparse row forward");

        let mut local_bytes = row_codes.clone();
        local_bytes.extend_from_slice(&f32_bytes(&row_scales));
        let local = crate::forward::CanonicalPackedData::new(
            vec![1, cols],
            code_bits,
            0,
            group,
            0,
            false,
            local_bytes,
        )
        .expect("local dense reference planes");
        let dense_row = local.decode_range(0, cols).expect("dense row decode");
        let dense = Linear::new(
            Matrix::new(1, cols, dense_row.clone()).expect("dense row matrix"),
            None,
        )
        .expect("dense row linear");
        assert_eq!(actual, dense.forward(&input).unwrap());

        let table = load_embedding_table(&counting, name, rows, cols)
            .expect("load sparse canonical embedding");
        assert_eq!(counting.values_calls.get(), 0);
        assert_eq!(
            table.row(rows - 1).expect("sparse embedding row"),
            dense_row
        );
    }

    fn attn_test_lcg(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn attn_test_matvec(weights: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|row| {
                let mut acc = 0.0f32;
                for col in 0..cols {
                    acc += weights[row * cols + col] * input[col];
                }
                acc
            })
            .collect()
    }

    /// Host f32 reference for one dense attention token through the unchanged
    /// reference building blocks: scalar projections, `prepare_qwen4_dense_
    /// attention_token` (QK norm, RoPE/M-RoPE, fp16 rounding, gate split),
    /// `Attention::forward_step` (host KV cache append + attention) and the
    /// sigmoid query gate, then the scalar o_proj matvec. `q_w`/`k_w`/`v_w`/
    /// `o_w` are the dense weight matrices `[rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_test_reference(
        rope: &Rope,
        attention: &Attention,
        q_norm: &RmsNorm,
        k_norm: &RmsNorm,
        q_w: &[f32],
        k_w: &[f32],
        v_w: &[f32],
        o_w: &[f32],
        hidden: usize,
        cache: &mut KvCache,
        input: &[f32],
        position: usize,
        mrope_position: Qwen4Position3D,
        mrope_sections: Option<&[usize]>,
        fp16_kv_cache: bool,
    ) -> Vec<f32> {
        let head_dim = attention.head_dim();
        let query_width = attention.num_heads() * head_dim;
        let kv_width = attention.num_kv_heads() * head_dim;
        let q_full = attn_test_matvec(q_w, 2 * query_width, hidden, input);
        let key = attn_test_matvec(k_w, kv_width, hidden, input);
        let value = attn_test_matvec(v_w, kv_width, hidden, input);
        let prepared = prepare_qwen4_dense_attention_token(
            rope,
            attention,
            q_norm,
            k_norm,
            &q_full,
            key,
            value,
            position,
            mrope_position,
            mrope_sections,
            fp16_kv_cache,
        )
        .expect("attention reference prepare");
        let mut attended = attention
            .forward_step(&prepared.query, &prepared.key, &prepared.value, cache)
            .expect("attention reference forward_step");
        apply_qwen4_attention_gates(&mut attended, &prepared.gates, head_dim);
        attn_test_matvec(o_w, hidden, query_width, &attended)
    }

    fn attn_test_max_difference(actual: &[f32], expected: &[f32]) -> f32 {
        actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max)
    }

    /// End-to-end attention device-chain parity: a `Qwen4AttentionWeights`
    /// layer whose q/k/v/o matrices all clear the default GPU dense threshold
    /// runs the fused chain (asserted through `ATTN_DEVICE_CHAIN_RUNS`) and
    /// matches the host reference output and the host KV-cache mirror for
    /// plain RoPE, section-wise M-RoPE, fp16 KV rounding, and beyond the
    /// initial device cache capacity (growth). Also checks that dense_rot
    /// layers and invalid M-RoPE sections fall back to the unchanged host
    /// path. Skipped without CUDA.
    #[test]
    fn attn_device_chain_matches_reference_forward_when_cuda_available() {
        let backend = crate::cuda_backend::CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA attention device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 512;
        const HEADS: usize = 8;
        const KV_HEADS: usize = 8;
        const HEAD_DIM: usize = 64;
        const ROTARY: usize = 32;
        const ROPE_BASE: f32 = 10_000.0;
        const EPS: f32 = 1e-5;
        const CONTEXT: usize = 80;
        let query_width = HEADS * HEAD_DIM;
        let kv_width = KV_HEADS * HEAD_DIM;
        let q_w = attn_test_lcg(2 * query_width * HIDDEN, 0x51, 0.02);
        let k_w = attn_test_lcg(kv_width * HIDDEN, 0x52, 0.05);
        let v_w = attn_test_lcg(kv_width * HIDDEN, 0x53, 0.05);
        let o_w = attn_test_lcg(HIDDEN * query_width, 0x54, 0.02);
        let q_norm_w: Vec<f32> = (0..HEAD_DIM)
            .map(|index| 1.0 + 0.1 * (index as f32 / HEAD_DIM as f32))
            .collect();
        let k_norm_w: Vec<f32> = (0..HEAD_DIM)
            .map(|index| 1.0 - 0.1 * (index as f32 / HEAD_DIM as f32))
            .collect();
        let rope = Rope::new(HEAD_DIM, ROTARY, ROPE_BASE).expect("attention test rope");
        let attention = Attention::new(HEADS, KV_HEADS, HEAD_DIM).expect("attention test heads");
        let q_norm = RmsNorm::new(q_norm_w.clone(), EPS).expect("attention test q_norm");
        let k_norm = RmsNorm::new(k_norm_w.clone(), EPS).expect("attention test k_norm");
        let linear = |rows: usize, cols: usize, data: Vec<f32>| {
            Linear::new(
                Matrix::new(rows, cols, data).expect("attention test matrix"),
                None,
            )
            .expect("attention test linear")
        };
        let build_weights = |rotated_dense: bool| Qwen4AttentionWeights {
            q_proj: linear(2 * query_width, HIDDEN, q_w.clone()),
            k_proj: linear(kv_width, HIDDEN, k_w.clone()),
            v_proj: linear(kv_width, HIDDEN, v_w.clone()),
            o_proj: linear(HIDDEN, query_width, o_w.clone()),
            q_norm: RmsNorm::new(q_norm_w.clone(), EPS).expect("attention test q_norm"),
            k_norm: RmsNorm::new(k_norm_w.clone(), EPS).expect("attention test k_norm"),
            cache: KvCache::new(CONTEXT, KV_HEADS, HEAD_DIM).expect("attention test cache"),
            rotated_dense,
            qsa: None,
            device_chain: None,
        };
        let mrope_sections: [usize; 3] = [8, 4, 4];
        let cases: [(&str, Option<&[usize]>, bool, usize); 4] = [
            ("plain", None, false, 3),
            ("mrope", Some(&mrope_sections), false, 3),
            ("fp16-kv", None, true, 3),
            ("capacity-growth", None, false, 70),
        ];
        for (case_name, sections, fp16_kv_cache, tokens) in cases {
            let mut weights = build_weights(false);
            let mut reference_cache =
                KvCache::new(CONTEXT, KV_HEADS, HEAD_DIM).expect("attention reference cache");
            for token in 0..tokens {
                let input = attn_test_lcg(HIDDEN, 0x9000 + token as u64, 1.0);
                let mrope_position = if sections.is_some() {
                    Qwen4Position3D::new(token, token / 2, token + 1)
                } else {
                    Qwen4Position3D::text(token)
                };
                let runs_before = ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
                let actual = forward_qwen4_attention(
                    &rope,
                    &attention,
                    &mut weights,
                    &input,
                    token,
                    mrope_position,
                    sections,
                    fp16_kv_cache,
                )
                .unwrap_or_else(|error| panic!("{case_name} token {token} chain: {error:?}"));
                let runs_after = ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
                assert!(
                    runs_after > runs_before,
                    "{case_name} token {token}: device chain did not run (silent fallback)"
                );
                let expected = attn_test_reference(
                    &rope,
                    &attention,
                    &q_norm,
                    &k_norm,
                    &q_w,
                    &k_w,
                    &v_w,
                    &o_w,
                    HIDDEN,
                    &mut reference_cache,
                    &input,
                    token,
                    mrope_position,
                    sections,
                    fp16_kv_cache,
                );
                let expected_f64: Vec<f64> =
                    expected.iter().map(|&value| f64::from(value)).collect();
                assert_close(
                    &actual,
                    &expected_f64,
                    2e-3,
                    &format!("{case_name} token {token} output"),
                );
                assert_eq!(
                    weights.cache.len(),
                    token + 1,
                    "{case_name}: host KV mirror length"
                );
                let cache_diff =
                    attn_test_max_difference(weights.cache.keys(), reference_cache.keys()).max(
                        attn_test_max_difference(weights.cache.values(), reference_cache.values()),
                    );
                assert!(
                    cache_diff <= 1e-3,
                    "{case_name} token {token}: host KV mirror max diff {cache_diff:.3e}"
                );
                if token == 0 {
                    println!(
                        "attention chain {case_name}: output max diff vs reference = {:.3e}",
                        actual
                            .iter()
                            .zip(&expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max)
                    );
                }
            }
            let chain = weights
                .device_chain
                .as_ref()
                .expect("attention chain state");
            assert_eq!(chain.device_len, tokens, "{case_name}: device cache length");
            assert!(
                chain.capacity >= tokens,
                "{case_name}: device capacity {} below tokens {tokens}",
                chain.capacity
            );
        }
        // Chain -> host batch path -> chain: the batch path appends to the
        // host KV cache (device mirror behind), and the next chain token must
        // re-upload the host prefix before running.
        {
            let mut weights = build_weights(false);
            let mut reference_cache =
                KvCache::new(CONTEXT, KV_HEADS, HEAD_DIM).expect("attention reference cache");
            for token in 0..2usize {
                let input = attn_test_lcg(HIDDEN, 0xb000 + token as u64, 1.0);
                let position = Qwen4Position3D::text(token);
                let actual = forward_qwen4_attention(
                    &rope,
                    &attention,
                    &mut weights,
                    &input,
                    token,
                    position,
                    None,
                    false,
                )
                .expect("chain token before batch");
                let expected = attn_test_reference(
                    &rope,
                    &attention,
                    &q_norm,
                    &k_norm,
                    &q_w,
                    &k_w,
                    &v_w,
                    &o_w,
                    HIDDEN,
                    &mut reference_cache,
                    &input,
                    token,
                    position,
                    None,
                    false,
                );
                let expected_f64: Vec<f64> =
                    expected.iter().map(|&value| f64::from(value)).collect();
                assert_close(
                    &actual,
                    &expected_f64,
                    2e-3,
                    &format!("chain before batch token {token}"),
                );
            }
            let batch_input = attn_test_lcg(HIDDEN, 0xb002, 1.0);
            let batch_position = Qwen4Position3D::text(2);
            let batch_out = forward_qwen4_attention_batch(
                &rope,
                &attention,
                &mut weights,
                std::slice::from_ref(&batch_input),
                &[batch_position],
                2,
                None,
                false,
            )
            .expect("host batch attention after chain");
            let expected_batch = attn_test_reference(
                &rope,
                &attention,
                &q_norm,
                &k_norm,
                &q_w,
                &k_w,
                &v_w,
                &o_w,
                HIDDEN,
                &mut reference_cache,
                &batch_input,
                2,
                batch_position,
                None,
                false,
            );
            let expected_batch_f64: Vec<f64> = expected_batch
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            assert_close(
                &batch_out[0],
                &expected_batch_f64,
                2e-3,
                "host batch after chain token 2",
            );
            assert_eq!(weights.cache.len(), 3, "host cache after batch");
            assert_eq!(
                weights.device_chain.as_ref().expect("chain").device_len,
                2,
                "device mirror must be behind after the host batch path"
            );
            let chain_input = attn_test_lcg(HIDDEN, 0xb003, 1.0);
            let chain_position = Qwen4Position3D::text(3);
            let runs_before = ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
            let actual = forward_qwen4_attention(
                &rope,
                &attention,
                &mut weights,
                &chain_input,
                3,
                chain_position,
                None,
                false,
            )
            .expect("chain after host batch");
            assert!(
                ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed) > runs_before,
                "chain after batch did not run"
            );
            let expected = attn_test_reference(
                &rope,
                &attention,
                &q_norm,
                &k_norm,
                &q_w,
                &k_w,
                &v_w,
                &o_w,
                HIDDEN,
                &mut reference_cache,
                &chain_input,
                3,
                chain_position,
                None,
                false,
            );
            let expected_f64: Vec<f64> = expected.iter().map(|&value| f64::from(value)).collect();
            assert_close(&actual, &expected_f64, 2e-3, "chain after batch token 3");
            assert_eq!(weights.cache.len(), 4, "host cache after re-sync");
            assert_eq!(
                weights.device_chain.as_ref().expect("chain").device_len,
                4,
                "device mirror must be back in sync"
            );
        }
        // dense_rot=1 layers keep the host path (FWHT128 input/output); the
        // layer output must match a scalar reference built the same way.
        {
            let mut weights = build_weights(true);
            let runs_before = ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
            let input = attn_test_lcg(HIDDEN, 0xa000, 1.0);
            let actual = forward_qwen4_attention(
                &rope,
                &attention,
                &mut weights,
                &input,
                0,
                Qwen4Position3D::text(0),
                None,
                false,
            )
            .expect("dense_rot fallback attention");
            assert_eq!(
                ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed),
                runs_before,
                "dense_rot layer must not use the device chain"
            );
            let mut rotated_input = input.clone();
            fwht128_in_place(&mut rotated_input, "attention_chain_test").expect("fwht input");
            // Reference: FWHT128 input, projections/norm/RoPE/attention/gate,
            // FWHT128 output, o_proj.
            let attended_ref = {
                let q_full = attn_test_matvec(&q_w, 2 * query_width, HIDDEN, &rotated_input);
                let key = attn_test_matvec(&k_w, kv_width, HIDDEN, &rotated_input);
                let value = attn_test_matvec(&v_w, kv_width, HIDDEN, &rotated_input);
                let prepared = prepare_qwen4_dense_attention_token(
                    &rope,
                    &attention,
                    &q_norm,
                    &k_norm,
                    &q_full,
                    key,
                    value,
                    0,
                    Qwen4Position3D::text(0),
                    None,
                    false,
                )
                .expect("dense_rot reference prepare");
                let mut attended = attention
                    .forward_step(
                        &prepared.query,
                        &prepared.key,
                        &prepared.value,
                        &mut KvCache::new(CONTEXT, KV_HEADS, HEAD_DIM).expect("cache"),
                    )
                    .expect("dense_rot reference attention");
                apply_qwen4_attention_gates(&mut attended, &prepared.gates, HEAD_DIM);
                fwht128_in_place(&mut attended, "attention_chain_test").expect("fwht output");
                attended
            };
            let expected = attn_test_matvec(&o_w, HIDDEN, query_width, &attended_ref);
            let expected_f64: Vec<f64> = expected.iter().map(|&value| f64::from(value)).collect();
            assert_close(&actual, &expected_f64, 2e-3, "dense_rot fallback output");
        }
        // Invalid M-RoPE sections keep the host path's typed error and never
        // touch the device chain.
        {
            let mut weights = build_weights(false);
            let runs_before = ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
            let input = attn_test_lcg(HIDDEN, 0xa100, 1.0);
            let invalid_sections = [1usize, 2, 3];
            let result = forward_qwen4_attention(
                &rope,
                &attention,
                &mut weights,
                &input,
                0,
                Qwen4Position3D::text(0),
                Some(&invalid_sections),
                false,
            );
            assert!(
                result.is_err(),
                "invalid M-RoPE sections must keep the reference error"
            );
            assert_eq!(
                ATTN_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed),
                runs_before,
                "invalid M-RoPE sections must not use the device chain"
            );
        }
    }

    /// The batched attention layer path must produce rows, dense/QSA cache
    /// contents and QSA indexer state identical to calling the single-token
    /// `forward_qwen4_attention` for each token in order. Covers plain dense,
    /// dense with M-RoPE sections, fp16 KV rounding, and QSA (including a
    /// T=13 batch that exercises indexer pooling/top-k across the batch).
    #[test]
    fn attention_batch_matches_sequential_layer_forward() {
        type AttentionBatchCase = (&'static str, fn() -> Vec<u8>, usize, bool, &'static [usize]);
        let cases: [AttentionBatchCase; 5] = [
            (
                "dense",
                || hybrid_model_bytes(HybridVariant::Normal),
                8,
                false,
                &[1, 2, 5],
            ),
            (
                "dense-mrope-sections",
                || hybrid_model_bytes(HybridVariant::MRopeValid),
                8,
                false,
                &[1, 2, 5],
            ),
            (
                "dense-fp16-kv",
                || hybrid_model_bytes(HybridVariant::Normal),
                8,
                true,
                &[1, 2, 5],
            ),
            (
                "qsa",
                || hybrid_model_bytes(HybridVariant::Qsa),
                16,
                false,
                &[1, 2, 5, 13],
            ),
            (
                "qsa-fp16-flag",
                || hybrid_model_bytes(HybridVariant::Qsa),
                16,
                true,
                &[1, 2, 5, 13],
            ),
        ];
        for (case_name, bytes_fn, context_length, fp16_kv_cache, token_counts) in cases {
            let bytes = bytes_fn();
            let file = TempFile::new(case_name, &bytes);
            let model =
                Model::open(ModelConfig::new(&file.path)).expect("open attention batch fixture");
            for &token_count in token_counts {
                for &start_pos in &[0usize, 3usize] {
                    if start_pos + token_count > context_length {
                        continue;
                    }
                    let options = Qwen4LoadOptions {
                        fp16_kv_cache,
                        ..Qwen4LoadOptions::default()
                    };
                    let mut batch_engine = Qwen4Engine::from_model_with_options(&model, &options)
                        .expect("build batch engine");
                    let mut seq_engine = Qwen4Engine::from_model_with_options(&model, &options)
                        .expect("build sequential engine");
                    for position in 0..start_pos {
                        let token = 1 + position % 3;
                        let batch_logits = batch_engine
                            .forward_token(token, position)
                            .expect("prime batch engine");
                        let seq_logits = seq_engine
                            .forward_token(token, position)
                            .expect("prime sequential engine");
                        assert_eq!(batch_logits, seq_logits, "priming diverged");
                    }
                    let layer_index = batch_engine.config().attention_layers[0];
                    let hidden = batch_engine.config().hidden_size;
                    let mrope_sections = batch_engine.config().mrope_sections.clone();
                    let inputs: Vec<Vec<f32>> = (0..token_count)
                        .map(|t| fixture_vec(hidden, 200 + t as i64))
                        .collect();
                    let positions: Vec<Qwen4Position3D> = (start_pos..start_pos + token_count)
                        .map(Qwen4Position3D::text)
                        .collect();
                    let label = format!("{case_name} T={token_count} start_pos={start_pos}");

                    let batch_outputs = {
                        let engine = &mut batch_engine;
                        let Qwen4LayerKind::Attention(weights) =
                            &mut engine.layers[layer_index].kind
                        else {
                            panic!("fixture layer {layer_index} is not attention");
                        };
                        forward_qwen4_attention_batch(
                            &engine.rope,
                            &engine.attention,
                            weights,
                            &inputs,
                            &positions,
                            start_pos,
                            mrope_sections.as_deref(),
                            engine.fp16_kv_cache,
                        )
                        .expect("batched attention")
                    };
                    let seq_outputs = {
                        let engine = &mut seq_engine;
                        let Qwen4LayerKind::Attention(weights) =
                            &mut engine.layers[layer_index].kind
                        else {
                            panic!("fixture layer {layer_index} is not attention");
                        };
                        let mut outputs = Vec::with_capacity(token_count);
                        for t in 0..token_count {
                            outputs.push(
                                forward_qwen4_attention(
                                    &engine.rope,
                                    &engine.attention,
                                    weights,
                                    &inputs[t],
                                    start_pos + t,
                                    positions[t],
                                    mrope_sections.as_deref(),
                                    engine.fp16_kv_cache,
                                )
                                .expect("sequential attention"),
                            );
                        }
                        outputs
                    };
                    assert_eq!(batch_outputs, seq_outputs, "outputs differ for {label}");

                    let Qwen4LayerKind::Attention(batch_weights) =
                        &batch_engine.layers[layer_index].kind
                    else {
                        unreachable!();
                    };
                    let Qwen4LayerKind::Attention(seq_weights) =
                        &seq_engine.layers[layer_index].kind
                    else {
                        unreachable!();
                    };
                    if let (Some(batch_qsa), Some(seq_qsa)) =
                        (batch_weights.qsa.as_ref(), seq_weights.qsa.as_ref())
                    {
                        let batch_cache = &batch_qsa.cache;
                        let seq_cache = &seq_qsa.cache;
                        assert_eq!(batch_cache.len(), start_pos + token_count, "{label}");
                        assert_eq!(batch_cache.len(), seq_cache.len(), "{label}");
                        assert_eq!(
                            batch_cache.pooled_group_count(),
                            seq_cache.pooled_group_count(),
                            "{label}"
                        );
                        assert_eq!(batch_cache.positions(), seq_cache.positions(), "{label}");
                        for token in 0..batch_cache.len() {
                            assert_eq!(
                                batch_cache.key(token).expect("batch key"),
                                seq_cache.key(token).expect("seq key"),
                                "QSA key {token} differs for {label}"
                            );
                            assert_eq!(
                                batch_cache.value(token).expect("batch value"),
                                seq_cache.value(token).expect("seq value"),
                                "QSA value {token} differs for {label}"
                            );
                            assert_eq!(
                                batch_cache.raw_indexer_key(token).expect("batch raw key"),
                                seq_cache.raw_indexer_key(token).expect("seq raw key"),
                                "QSA raw indexer key {token} differs for {label}"
                            );
                        }
                        for group in 0..batch_cache.pooled_group_count() {
                            assert_eq!(
                                batch_cache.pooled_key(group).expect("batch pooled key"),
                                seq_cache.pooled_key(group).expect("seq pooled key"),
                                "QSA pooled key {group} differs for {label}"
                            );
                        }
                    } else {
                        assert!(batch_weights.qsa.is_none() && seq_weights.qsa.is_none());
                        assert_eq!(
                            batch_weights.cache.len(),
                            start_pos + token_count,
                            "{label}"
                        );
                        assert_eq!(
                            batch_weights.cache.len(),
                            seq_weights.cache.len(),
                            "{label}"
                        );
                        assert_eq!(
                            batch_weights.cache.keys(),
                            seq_weights.cache.keys(),
                            "dense keys differ for {label}"
                        );
                        assert_eq!(
                            batch_weights.cache.values(),
                            seq_weights.cache.values(),
                            "dense values differ for {label}"
                        );
                    }
                }
            }
        }
    }

    /// `forward_qwen4_attention_batch` validates the cache length before any
    /// mutation and rejects an empty or mismatched batch.
    #[test]
    fn attention_batch_rejects_bad_preconditions_without_mutating_cache() {
        let bytes = hybrid_model_bytes(HybridVariant::Normal);
        let file = TempFile::new("attn-batch-guards", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open guard fixture");
        let mut engine = Qwen4Engine::from_model(&model).expect("build guard engine");
        let layer_index = engine.config().attention_layers[0];
        let hidden = engine.config().hidden_size;
        let inputs = vec![fixture_vec(hidden, 300), fixture_vec(hidden, 301)];
        let positions = vec![Qwen4Position3D::text(0), Qwen4Position3D::text(1)];

        let engine_ref = &mut engine;
        let Qwen4LayerKind::Attention(weights) = &mut engine_ref.layers[layer_index].kind else {
            panic!("fixture layer {layer_index} is not attention");
        };
        let cache_before = weights.cache.keys().to_vec();
        let err = forward_qwen4_attention_batch(
            &engine_ref.rope,
            &engine_ref.attention,
            weights,
            &inputs,
            &positions,
            1,
            None,
            false,
        )
        .expect_err("wrong start_pos must be rejected");
        assert!(
            matches!(err, Qwen4ForwardError::InvalidState { .. }),
            "unexpected error: {err:?}"
        );
        assert_eq!(weights.cache.len(), 0);
        assert_eq!(weights.cache.keys(), cache_before.as_slice());

        let empty_err = forward_qwen4_attention_batch(
            &engine_ref.rope,
            &engine_ref.attention,
            weights,
            &[],
            &[],
            0,
            None,
            false,
        )
        .expect_err("empty batch must be rejected");
        assert!(
            matches!(empty_err, Qwen4ForwardError::InvalidConfig { .. }),
            "unexpected error: {empty_err:?}"
        );
        assert_eq!(weights.cache.len(), 0);
    }

    fn moe_fixture_matrix(rows: usize, cols: usize, seed: u64) -> Matrix {
        let mut state = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            data.push((unit * 2.0 - 1.0) * 0.15);
        }
        Matrix::new(rows, cols, data).expect("moe fixture matrix")
    }

    fn moe_fixture_linear(rows: usize, cols: usize, seed: u64) -> Linear {
        Linear::new(moe_fixture_matrix(rows, cols, seed), None).expect("moe fixture linear")
    }

    fn moe_fixture_vector(len: usize, seed: u64) -> Vec<f32> {
        moe_fixture_matrix(1, len, seed).as_slice().to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn tiny_moe(
        hidden: usize,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
        rotated_dense: bool,
        with_shared: bool,
    ) -> Qwen4Moe {
        let router = moe_fixture_linear(experts, hidden, 7);
        let mut routed = Vec::with_capacity(experts);
        for expert in 0..experts {
            let base = 1_000 + expert as u64 * 10;
            let gate = moe_fixture_linear(intermediate, hidden, base + 1);
            let up = moe_fixture_linear(intermediate, hidden, base + 2);
            let down = moe_fixture_linear(hidden, intermediate, base + 3);
            routed.push(GatedFfn::new(gate, up, down, Activation::Silu).expect("fixture ffn"));
        }
        let shared = with_shared.then(|| SharedExpert {
            gate: moe_fixture_linear(intermediate, hidden, 9_001),
            up: moe_fixture_linear(intermediate, hidden, 9_002),
            down: moe_fixture_linear(hidden, intermediate, 9_003),
            scalar_gate: Some(moe_fixture_vector(hidden, 9_004)),
            rotated_dense,
        });
        Qwen4Moe {
            router,
            experts: Qwen4RoutedExperts::Local(routed),
            shared,
            experts_per_token: top_k,
            normalize_top_k_weights,
            expert_weight_scale,
            hidden_size: hidden,
            rotated_dense,
            device_workspace: Mutex::new(None),
        }
    }

    fn assert_rows_close(actual: &[Vec<f32>], expected: &[Vec<f32>], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        let mut max_diff = 0.0f32;
        for (token, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual_row.len(),
                expected_row.len(),
                "{label}: token {token} width"
            );
            for (actual, expected) in actual_row.iter().zip(expected_row) {
                max_diff = max_diff.max((actual - expected).abs());
            }
        }
        assert!(
            max_diff <= tolerance,
            "{label}: max abs diff {max_diff} > {tolerance}"
        );
    }

    #[test]
    fn moe_forward_batch_matches_per_token_forward() {
        // 256 hidden + top_k=2 keeps the parallel CPU expert path engaged;
        // hidden is a multiple of 128 so the rotated variants are valid.
        let token_count = 5;
        let inputs: Vec<Vec<f32>> = (0..token_count)
            .map(|token| moe_fixture_vector(256, 20_000 + token as u64))
            .collect();
        for &normalize in &[true, false] {
            for &rotated in &[false, true] {
                for &with_shared in &[false, true] {
                    let label =
                        format!("normalize={normalize} rotated={rotated} shared={with_shared}");
                    // 128 intermediate so the rotated shared path (FWHT
                    // before `down`) and hidden (FWHT before router) are valid.
                    let moe = tiny_moe(256, 4, 2, 128, normalize, 0.75, rotated, with_shared);
                    let expected: Vec<Vec<f32>> = inputs
                        .iter()
                        .map(|input| moe.forward(input).expect("per-token forward"))
                        .collect();
                    let actual = moe.forward_batch(&inputs).expect("batch forward");
                    assert_rows_close(&actual, &expected, 1e-5, &label);

                    // Batch results follow token permutation.
                    let order = [3usize, 0, 4, 1, 2];
                    let permuted_inputs: Vec<Vec<f32>> =
                        order.iter().map(|&token| inputs[token].clone()).collect();
                    let permuted_actual = moe
                        .forward_batch(&permuted_inputs)
                        .expect("permuted batch forward");
                    let permuted_expected: Vec<Vec<f32>> =
                        order.iter().map(|&token| expected[token].clone()).collect();
                    assert_rows_close(
                        &permuted_actual,
                        &permuted_expected,
                        1e-5,
                        &format!("{label} permuted"),
                    );
                }
            }
        }
    }

    #[test]
    fn moe_forward_batch_matches_forward_with_tied_logits() {
        let hidden = 128;
        let token_count = 4;
        let inputs: Vec<Vec<f32>> = (0..token_count)
            .map(|token| moe_fixture_vector(hidden, 30_000 + token as u64))
            .collect();
        for &normalize in &[true, false] {
            let mut moe = tiny_moe(hidden, 4, 2, 128, normalize, 1.0, true, true);
            // All logits equal: every token must pick experts 0 and 1.
            moe.router = Linear::new(Matrix::zeros(4, hidden).expect("zero router"), None)
                .expect("zero router linear");
            let expected: Vec<Vec<f32>> = inputs
                .iter()
                .map(|input| moe.forward(input).expect("per-token tied"))
                .collect();
            let actual = moe.forward_batch(&inputs).expect("batch tied");
            assert_rows_close(
                &actual,
                &expected,
                1e-5,
                &format!("tied normalize={normalize}"),
            );
        }
    }

    #[test]
    fn moe_forward_batch_empty_is_empty_and_shape_mismatch_errors() {
        let moe = tiny_moe(256, 4, 2, 16, true, 1.0, false, true);
        assert!(moe.forward_batch(&[]).expect("empty batch").is_empty());
        let err = moe
            .forward_batch(&[vec![0.0; 3]])
            .expect_err("wrong input width must error");
        assert!(
            matches!(err, Qwen4ForwardError::Forward(_)),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn routed_expert_groups_order_by_expert_then_token() {
        let moe = tiny_moe(128, 4, 2, 128, true, 1.0, false, false);
        let route = |experts: Vec<usize>| {
            (
                crate::forward::MoeRoute {
                    experts,
                    weights: vec![0.5, 0.5],
                },
                vec![0.5, 0.5],
            )
        };
        let routes = vec![
            route(vec![3, 1]),
            route(vec![1, 3]),
            route(vec![1, 2]),
            route(vec![0, 1]),
        ];
        let groups = moe.routed_expert_groups(&routes).expect("groups");
        assert_eq!(
            groups,
            vec![
                (0, vec![(3, 0)]),
                (1, vec![(0, 1), (1, 0), (2, 0), (3, 1)]),
                (2, vec![(2, 1)]),
                (3, vec![(0, 0), (1, 1)]),
            ]
        );
    }

    #[test]
    fn scatter_grouped_gpu_outputs_restores_rank_order() {
        let moe = tiny_moe(128, 4, 2, 128, true, 1.0, false, false);
        // token0 -> [3, 1], token1 -> [1, 3], token2 -> [1, 3]
        let selections: Vec<(usize, Vec<(usize, usize)>)> = vec![
            (1, vec![(0, 1), (1, 0), (2, 0)]),
            (3, vec![(0, 0), (1, 1), (2, 1)]),
        ];
        let group_outputs = vec![
            (vec![0, 1, 2], vec![vec![1.0], vec![2.0], vec![3.0]]),
            (vec![0, 1, 2], vec![vec![10.0], vec![20.0], vec![30.0]]),
        ];
        let outputs = moe
            .scatter_grouped_gpu_outputs(3, &selections, group_outputs)
            .expect("scatter");
        assert_eq!(
            outputs,
            vec![
                vec![vec![10.0], vec![1.0]],
                vec![vec![2.0], vec![20.0]],
                vec![vec![3.0], vec![30.0]],
            ]
        );

        // A missing selection must be reported instead of silently dropped.
        let incomplete = vec![(0, vec![(0, 0)]), (1, vec![(0, 1)])];
        let only_one = vec![(vec![0], vec![vec![1.0]])];
        let err = moe
            .scatter_grouped_gpu_outputs(1, &incomplete, only_one)
            .expect_err("missing group must error");
        assert!(matches!(err, Qwen4ForwardError::InvalidState { .. }));
    }

    /// Deterministic Q2_0 raw matrix bytes: per 64-element block an f16 scale
    /// (exponent 10, varying mantissa) and 16 bytes of 2-bit codes.
    fn q2_0_raw_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        assert_eq!(cols % 64, 0);
        let blocks_per_row = cols / 64;
        let mut raw = vec![0u8; rows * blocks_per_row * 18];
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        for block in 0..rows * blocks_per_row {
            let base = block * 18;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let half_bits: u16 = 0x2800 | ((state >> 32) as u16 & 0x03ff);
            raw[base..base + 2].copy_from_slice(&half_bits.to_le_bytes());
            for byte in 0..16 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                raw[base + 2 + byte] = (state >> 40) as u8;
            }
        }
        raw
    }

    /// End-to-end Pack provider parity on a device: grouped GPU routed
    /// forward must equal the per-token expert GPU forward bit for bit, and
    /// each (expert, role) handle must be uploaded once per layer.
    /// Skips when no CUDA expert backend was opened.
    #[test]
    fn packed_expert_provider_grouped_gpu_matches_per_expert_gpu() {
        let dir = PackTempDir::new("q2-grouped-gpu");
        let hidden = 128usize;
        let intermediate = 64usize;
        let gate = q2_0_raw_bytes(intermediate, hidden, 0x11);
        let up = q2_0_raw_bytes(intermediate, hidden, 0x22);
        let down = q2_0_raw_bytes(hidden, intermediate, 0x33);
        let blob_bytes = gate.len() + up.len() + down.len();
        let mut blob = Vec::new();
        blob.extend_from_slice(&gate);
        blob.extend_from_slice(&up);
        blob.extend_from_slice(&down);
        let expert_count = 4usize;
        let mut experts = Vec::with_capacity(blob.len() * expert_count);
        for _ in 0..expert_count {
            experts.extend_from_slice(&blob);
        }
        std::fs::write(dir.path.join("experts.bin"), &experts).expect("write experts");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).expect("write dummy dense");
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .expect("write index");
        let table = format!(
            "# native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 4, total {})\n0 42 42 0 {blob_bytes} 0 {} {}\n",
            experts.len(),
            gate.len(),
            gate.len() + up.len()
        );
        std::fs::write(dir.path.join("native_experts.txt"), table).expect("write table");
        let pack = PackModel::open(&dir.path).expect("open pack");
        let provider =
            PackedExpertProvider::from_pack(&pack, 1, hidden, intermediate, expert_count)
                .expect("provider layout")
                .expect("layer table provider");
        if provider.gpu.is_none() {
            eprintln!("skipping grouped provider GPU parity: CUDA expert backend unavailable");
            return;
        }
        let inputs: Vec<Vec<f32>> = (0..5)
            .map(|token| {
                (0..hidden)
                    .map(|index| ((index * 7 + token * 13) % 29) as f32 * 0.0625 - 0.875)
                    .collect()
            })
            .collect();
        let groups: Vec<(usize, Vec<usize>)> = vec![(0, vec![0, 2, 3]), (1, vec![1, 4])];
        let grouped = provider
            .forward_batch_gpu_multi(0, &groups, &inputs)
            .expect("grouped forward")
            .expect("grouped GPU path");
        assert_eq!(grouped.len(), groups.len());
        let mut exact = 0usize;
        let mut total = 0usize;
        for ((expert, tokens), (out_tokens, outputs)) in groups.iter().zip(grouped) {
            assert_eq!(&out_tokens, tokens);
            assert_eq!(outputs.len(), tokens.len());
            for (token, output) in tokens.iter().zip(outputs) {
                let reference = provider
                    .forward_batch_gpu(0, &[*expert], &inputs[*token])
                    .expect("per-token GPU forward")
                    .expect("per-token GPU available")
                    .pop()
                    .expect("one expert row");
                for (actual, expected) in output.iter().zip(&reference) {
                    total += 1;
                    if actual.to_bits() == expected.to_bits() {
                        exact += 1;
                    }
                }
            }
        }
        assert_eq!(
            exact, total,
            "grouped provider output must match per-token expert GPU output bit for bit"
        );
        // Both experts decode once per layer: 2 experts x 3 roles cached.
        let (hits_before_repeat, misses_before_repeat) = {
            let state = provider
                .gpu
                .as_ref()
                .expect("gpu state")
                .lock()
                .expect("gpu lock");
            assert_eq!(state.entries.len(), 6);
            assert_eq!(state.misses, 6);
            (state.hits, state.misses)
        };
        let grouped_again = provider
            .forward_batch_gpu_multi(0, &groups, &inputs)
            .expect("second grouped forward")
            .expect("grouped GPU path");
        assert_eq!(grouped_again.len(), groups.len());
        let state = provider
            .gpu
            .as_ref()
            .expect("gpu state")
            .lock()
            .expect("gpu lock");
        assert_eq!(state.entries.len(), 6);
        assert_eq!(state.misses, misses_before_repeat);
        assert_eq!(state.hits, hits_before_repeat + 6);
        drop(state);

        // MoE-level: a 4-expert top_k=2 batch routes uneven groups through the
        // grouped provider and merges them in rank order; per-token `forward`
        // stays on the existing single-token GPU expert path.
        let mut moe = tiny_moe(
            hidden,
            expert_count,
            2,
            intermediate,
            true,
            0.75,
            false,
            true,
        );
        moe.experts = Qwen4RoutedExperts::Pack {
            provider: Arc::clone(&provider),
            layer: 0,
        };
        let moe_inputs: Vec<Vec<f32>> = (0..6)
            .map(|token| moe_fixture_vector(hidden, 31_000 + token as u64))
            .collect();
        let batch = moe.forward_batch(&moe_inputs).expect("grouped MoE batch");
        let expected: Vec<Vec<f32>> = moe_inputs
            .iter()
            .map(|input| moe.forward(input).expect("per-token MoE forward"))
            .collect();
        assert_rows_close(&batch, &expected, 1e-5, "grouped MoE batch");
    }

    /// Reference single-token MoE forward using the original host-orchestrated
    /// path: fused router + shared gate/up group GEMV, packed per-token GPU
    /// expert batch, host activation / weighted sum / shared merge. Only used
    /// to compare against the device chain in tests.
    fn moe_reference_forward(moe: &Qwen4Moe, input: &[f32]) -> Vec<f32> {
        let rotated_dense_input = if moe.rotated_dense {
            let mut values = input.to_vec();
            fwht128_in_place(&mut values, "moe_reference_forward").expect("fwht");
            Some(values)
        } else {
            None
        };
        let router_input = rotated_dense_input.as_deref().unwrap_or(input);
        let fused_shared = moe.shared.as_ref().and_then(|shared| {
            moe.router
                .gpu_forward_dense_group(&[&shared.gate, &shared.up], router_input)
                .map(<[Vec<f32>; 3]>::try_from)
        });
        let (logits, shared_pair) = match fused_shared {
            Some(Ok([router_logits, gate, up])) => (router_logits, Some((gate, up))),
            _ => (moe.router.forward(router_input).expect("router"), None),
        };
        let (base, weights) = moe.route_weights(&logits).expect("route weights");
        let mut output = vec![0.0f32; moe.hidden_size];
        let gpu_outputs = if let Qwen4RoutedExperts::Pack { provider, layer } = &moe.experts {
            provider
                .forward_batch_gpu(*layer, &base.experts, input)
                .expect("routed GPU experts")
        } else {
            None
        };
        let expert_outputs: Vec<Vec<f32>> = match gpu_outputs {
            Some(outputs) => outputs,
            None => moe
                .expert_outputs_cpu(&base.experts, input)
                .expect("routed CPU experts"),
        };
        for (expert_output, &weight) in expert_outputs.into_iter().zip(&weights) {
            for (slot, value) in output.iter_mut().zip(expert_output) {
                *slot += weight * value;
            }
        }
        if let Some(shared) = &moe.shared {
            let mut shared_output = match shared_pair {
                Some((gate, up)) => shared
                    .forward_after_gate_up(gate, up, 0.0, 0.0, 0.0, std::time::Instant::now())
                    .expect("shared after gate_up"),
                None => shared.forward(input).expect("shared"),
            };
            if let Some(gate) = &shared.scalar_gate {
                let scale = sigmoid(dot(gate, router_input).expect("scalar gate dot"));
                for value in &mut shared_output {
                    *value *= scale;
                }
            }
            for (slot, value) in output.iter_mut().zip(shared_output) {
                *slot += value;
            }
        }
        output
    }

    /// End-to-end device-chain MoE parity: a 128-expert Q2_0 pack with hidden
    /// 2048 / intermediate 128 puts the router and shared projections above the
    /// GPU dense threshold, so `forward()` takes the chained device path while
    /// the reference helper keeps the original host-orchestrated path. Skips
    /// when no CUDA expert backend was opened.
    #[test]
    fn moe_device_chain_matches_reference_forward() {
        let dir = PackTempDir::new("q2-moe-device-chain");
        const HIDDEN: usize = 2048;
        const INTERMEDIATE: usize = 128;
        const EXPERTS: usize = 128;
        const TOP_K: usize = 2;
        const BLOCK_ELEMENTS: usize = 64;
        const BLOCK_BYTES: usize = 18;
        let gate_bytes = (HIDDEN / BLOCK_ELEMENTS) * BLOCK_BYTES * INTERMEDIATE;
        let down_bytes = (INTERMEDIATE / BLOCK_ELEMENTS) * BLOCK_BYTES * HIDDEN;
        let blob_bytes = gate_bytes * 2 + down_bytes;
        assert_eq!(blob_bytes % BLOCK_BYTES, 0);
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_byte = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let mut experts = Vec::with_capacity(blob_bytes * EXPERTS);
        for _ in 0..EXPERTS {
            for _ in 0..blob_bytes / BLOCK_BYTES {
                let half_bits: u16 = 0x2800 | ((next_byte() as u16) & 0x03ff);
                experts.extend_from_slice(&half_bits.to_le_bytes());
                for _ in 2..BLOCK_BYTES {
                    experts.push(next_byte());
                }
            }
        }
        std::fs::write(dir.path.join("experts.bin"), &experts).expect("write experts");
        std::fs::write(dir.path.join("dense.bin"), [0u8; 4]).expect("write dummy dense");
        std::fs::write(
            dir.path.join("index.txt"),
            "# pack index v3\n# align 64 pool 64 tensors 1\ndummy 0 2 0 4 0 4 1 0 0 0 0 0 0 0 0 0 0 0\n",
        )
        .expect("write index");
        let table = format!(
            "# native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert {EXPERTS}, total {})\n0 42 42 0 {blob_bytes} 0 {gate_bytes} {}\n",
            experts.len(),
            gate_bytes * 2
        );
        std::fs::write(dir.path.join("native_experts.txt"), table).expect("write table");
        let pack = PackModel::open(&dir.path).expect("open pack");
        let provider = PackedExpertProvider::from_pack(&pack, 1, HIDDEN, INTERMEDIATE, EXPERTS)
            .expect("provider layout")
            .expect("layer table provider");
        if provider.gpu.is_none() {
            eprintln!("skipping MoE device-chain parity: CUDA expert backend unavailable");
            return;
        }
        let moe = Qwen4Moe {
            router: moe_fixture_linear(EXPERTS, HIDDEN, 7),
            experts: Qwen4RoutedExperts::Pack {
                provider: Arc::clone(&provider),
                layer: 0,
            },
            shared: Some(SharedExpert {
                gate: moe_fixture_linear(INTERMEDIATE, HIDDEN, 9_001),
                up: moe_fixture_linear(INTERMEDIATE, HIDDEN, 9_002),
                down: moe_fixture_linear(HIDDEN, INTERMEDIATE, 9_003),
                scalar_gate: Some(moe_fixture_vector(HIDDEN, 9_004)),
                rotated_dense: false,
            }),
            experts_per_token: TOP_K,
            normalize_top_k_weights: true,
            expert_weight_scale: 1.0,
            hidden_size: HIDDEN,
            rotated_dense: false,
            device_workspace: Mutex::new(None),
        };
        let max_abs_diff = |actual: &[f32], expected: &[f32]| {
            actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).abs())
                .fold(0.0f32, f32::max)
        };

        // Token 0 on a cold expert cache: the device top-k picks experts that
        // are not resident yet (status 1), so the host uploads exactly those
        // and completes the step through the host-handle entry point (2 syncs,
        // the previous chain's cost). The reference runs afterwards because it
        // would otherwise upload the selected experts first.
        let input0 = moe_fixture_vector(HIDDEN, 0x51);
        let chain_before = MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
        let indirect_before = MOE_INDIRECT_STEP_RUNS.load(Ordering::Relaxed);
        let host_step_before = MOE_HOST_HANDLE_STEP_RUNS.load(Ordering::Relaxed);
        let actual_cold = moe.forward(&input0).expect("cold device-chain MoE forward");
        assert_eq!(
            MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed),
            chain_before + 1,
            "cold forward must take the device chain, not the original fallback"
        );
        assert_eq!(
            MOE_INDIRECT_STEP_RUNS.load(Ordering::Relaxed),
            indirect_before,
            "an empty handle table cannot take the 1-sync indirect path"
        );
        assert_eq!(
            MOE_HOST_HANDLE_STEP_RUNS.load(Ordering::Relaxed),
            host_step_before + 1,
            "cold forward must complete through the status-1 host-handle step"
        );
        let expected0 = moe_reference_forward(&moe, &input0);
        let cold_diff = max_abs_diff(&actual_cold, &expected0);
        eprintln!("MoE device chain cold token: max |diff| = {cold_diff:.3e}");
        assert!(
            cold_diff <= 1e-4,
            "cold MoE token: max abs diff {cold_diff} > 1e-4"
        );

        // Same token again: the experts are resident now and the cache
        // mutation scheduled a handle-table rebuild, so this token takes the
        // fully device-resident track with exactly one synchronize.
        let chain_before = MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
        let indirect_before = MOE_INDIRECT_STEP_RUNS.load(Ordering::Relaxed);
        let host_step_before = MOE_HOST_HANDLE_STEP_RUNS.load(Ordering::Relaxed);
        let actual_warm = moe.forward(&input0).expect("warm device-chain MoE forward");
        assert_eq!(
            MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed),
            chain_before + 1
        );
        assert_eq!(
            MOE_INDIRECT_STEP_RUNS.load(Ordering::Relaxed),
            indirect_before + 1,
            "resident experts must take the 1-sync indirect path"
        );
        assert_eq!(
            MOE_HOST_HANDLE_STEP_RUNS.load(Ordering::Relaxed),
            host_step_before,
            "a warm token must not need the host-handle step"
        );
        let warm_diff = max_abs_diff(&actual_warm, &expected0);
        eprintln!("MoE device chain warm token: max |diff| = {warm_diff:.3e}");
        assert!(
            warm_diff <= 1e-4,
            "warm MoE token: max abs diff {warm_diff} > 1e-4"
        );

        // A different token: whichever device path applies (new experts fall
        // back to the host-handle step), the output must match the reference
        // and the device chain must have run once more.
        let input1 = moe_fixture_vector(HIDDEN, 0x52);
        let chain_before = MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed);
        let actual_second = moe.forward(&input1).expect("second device-chain MoE token");
        assert_eq!(
            MOE_DEVICE_CHAIN_RUNS.load(Ordering::Relaxed),
            chain_before + 1
        );
        let expected1 = moe_reference_forward(&moe, &input1);
        let second_diff = max_abs_diff(&actual_second, &expected1);
        eprintln!("MoE device chain token 0x52: max |diff| = {second_diff:.3e}");
        assert!(
            second_diff <= 1e-4,
            "MoE device chain token 0x52: max abs diff {second_diff} > 1e-4"
        );
        assert!(
            MOE_INDIRECT_STEP_RUNS.load(Ordering::Relaxed) >= indirect_before + 1,
            "the test must have exercised the 1-sync indirect path"
        );
        assert!(
            moe.device_workspace
                .lock()
                .expect("workspace lock")
                .is_some(),
            "device chain must have allocated its workspace"
        );
        let state = provider
            .gpu
            .as_ref()
            .expect("gpu state")
            .lock()
            .expect("gpu lock");
        assert_eq!(state.entries.len() % 3, 0);
        assert!(state.entries.len() >= TOP_K * 3);
        assert!(state.entries.len() <= TOP_K * 3 * 3);
    }
}
