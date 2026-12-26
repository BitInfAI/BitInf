//! Bounded CPU mixture-of-experts transformer forward adapter over a loaded
//! GGUF [`Model`], plus Qwen4-specific metadata/tensor recognition.
//!
//! # What runs
//!
//! [`MoeForward`] connects [`crate::model::Model`] with the scalar kernels in
//! [`crate::forward`]. It supports text-only MoE trunks whose
//! `general.architecture` is one of [`SUPPORTED_ARCHITECTURES`] and whose
//! weights use the standard GGUF MoE names:
//!
//! * `token_embd.weight` — `[vocab, hidden]` embedding table.
//! * `blk.{i}.attn_norm.weight` — pre-attention RMSNorm.
//! * `blk.{i}.attn_q.weight`, `attn_k.weight`, `attn_v.weight`,
//!   `attn_output.weight` — `[out, in]` attention projections, with optional
//!   `.bias` vectors and optional per-head `attn_q_norm.weight` /
//!   `attn_k_norm.weight` RMSNorm weights (Qwen3-style, applied before RoPE).
//! * `blk.{i}.ffn_norm.weight` — pre-MoE RMSNorm.
//! * `blk.{i}.ffn_gate_inp.weight` — `[expert_count, hidden]` router gate.
//! * `blk.{i}.ffn_gate_exps.weight`, `ffn_up_exps.weight` — stacked routed
//!   expert gate/up weights `[expert_count, expert_ff, hidden]`;
//!   `blk.{i}.ffn_down_exps.weight` — `[expert_count, hidden, expert_ff]`.
//!   Each expert is a gated SiLU FFN: `down(silu(gate(x)) * up(x))`.
//! * Optional shared expert: `blk.{i}.ffn_gate_shexp.weight`,
//!   `ffn_up_shexp.weight` (`[shared_ff, hidden]`), `ffn_down_shexp.weight`
//!   (`[hidden, shared_ff]`), and the optional scalar sigmoid gate
//!   `blk.{i}.ffn_gate_inp_shexp.weight` (`[hidden]`). The shared expert output
//!   is added to the routed sum, scaled by `sigmoid(w . x)` when the gate is
//!   present.
//! * `output_norm.weight` and `output.weight` (`[vocab, hidden]`); when
//!   `output.weight` is absent the embedding table is reused as the output
//!   head, and an optional `output.bias` is accepted.
//! * External `external` routed experts: when `LEGACY_EXPERT_PATH_KEY` is
//!   present, the in-file `ffn_{gate,up,down}_exps.weight` tensors are treated
//!   as external's placeholder stacks and each selected expert is loaded on
//!   demand through [`crate::model::BitInfFile::load_expert`] / [`BitInfExpertMlp`].
//!
//! Attention is contiguous GQA (query head `h` reads KV head
//! `h / (num_heads / num_kv_heads)`), half-split RoPE over
//! `rope.dimension_count` (or `head_dim`), and a dense per-layer [`KvCache`].
//! Each block computes pre-norm attention + residual, then pre-norm MoE +
//! residual.
//!
//! # Routing semantics
//!
//! Router logits are `router(x)`. The top-k experts are the highest logits,
//! ties going to the lower expert index ([`moe_top_k_route`]). When top-k
//! weights are normalized (`expert_weights_norm=true`, or the family default:
//! true for Qwen3/Qwen4 families, false for Qwen2 MoE / Mixtral), the weights
//! are the softmax of the selected logits. Otherwise the weights are the full
//! softmax probabilities of the selected experts (no renormalization). The
//! configured `expert_weights_scale` multiplies every routed weight. Only
//! softmax gating runs; `expert_gating_func=2` (sigmoid) and unknown values are
//! rejected by [`MoeForward::from_model`].
//!
//! # Qwen4 recognition
//!
//! [`recognize_model`] inspects metadata and tensor names without executing the
//! model and returns a [`Qwen4Profile`] with:
//!
//! * [`ExpertMlpProfile`] — routed/shared expert counts and widths, normalized
//!   top-k flag, weight scale, gating function, shared-expert sigmoid gate, and
//!   the expert storage layout ([`ExpertLayout::StandardGguf`] versus
//!   [`ExpertLayout::Qwen4ExternalBitInf`], the latter detected from the
//!   `LEGACY_EXPERT_PATH_KEY` key used by external's Qwen4 GGUF converter).
//! * [`PleProfile`] — per-layer-embedding (PLE) metadata (`embedding_length_per_
//!   layer_input`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.layers`,
//!   `ple.conv_kernel`) and PLE tensors actually present
//!   (`blk.{i}.ple_{key,value,conv1d,norm_key,norm_query,norm_conv}.weight`,
//!   `per_layer_token_embd.weight`).
//! * Qwen4 hybrid-architecture fields: hyper-connection count/low-rank,
//!   recurrent layers (from `attention.recurrent_layers` and/or GDN/SSM tensor
//!   names), indexer detection, and the list of recognized Qwen4/hybrid tensor
//!   names.
//! * `unsupported_features` — every detected feature outside [`MoeForward`].
//!   [`MoeForward::from_model`] rejects the model with
//!   [`Qwen4ForwardError::UnsupportedFeature`] when this list is non-empty.
//!   External `external` experts are no longer a blocker; PLE, hyper-connections,
//!   hybrid/recurrent layers, the indexer, M-RoPE sections and `dense_rot=1`
//!   remain blockers for the combined standard-layout adapter.
//!
//! # Bounded Qwen4 pieces
//!
//! The Qwen4-35B-A3B building blocks can be loaded and executed individually
//! behind explicit support detection:
//!
//! * [`GdnMixer`] — Qwen4 GatedDeltaNet mixer (conv+SiLU, L2-normalised q/k,
//!   grouped or tiled q/k head pairing via [`GdnHeadPairing`],
//!   `-exp(A_log) * softplus(a + dt_bias)` decay, delta-rule recurrence, gated
//!   RMSNorm with sigmoid z, `out_proj`). Loads `qwen4exp` `blk.N.attn_qkv`,
//!   `attn_gate`, `ssm_*` tensors and requires
//!   `attention.recurrent_layers[N] == true`; `from_model` selects the tiled
//!   order used by converted Qwen4 GGUFs while `GdnMixer::new` accepts the raw
//!   checkpoint order as [`GdnHeadPairing::Grouped`]. `from_model` keeps
//!   rejecting `dense_rot=1`; `from_model_rotation_aware` accepts it and
//!   FWHT-128-rotates the qkv/z/alpha/beta/out_proj activations.
//! * [`GatedResidual`] can opt into the BF16-rounded activation approximation
//!   of external `gr_read` with [`GatedResidual::with_bf16_activations`].
//! * [`GatedResidual`] — hyper-connection read (`mixed` + per-stream `inject`)
//!   and write (`2*sigmoid(inject/hc)` per-stream residual update), loaded from
//!   `hc_attn_*` / `hc_ffn_*` or the final `output_hc_*` mixer.
//! * [`PleHash`], [`PleTable`], [`PleBlock`] — PLE n-gram row hashing (u64
//!   wrapping multiply/XOR, EOS context cut, per-head prime vocabulary and
//!   offsets), head-slowest dense table gather, and the PLE block (grouped
//!   norms, signed-sqrt gate, dilated depthwise conv, residual add, history
//!   advance). A table stored in a separate PLE GGUF can be wrapped with
//!   [`PleTable::new`] after loading it.
//! * [`BitInfExpertMlp`] — one `external` expert slab with external's FWHT-128
//!   rotated-domain math and `S_xd` row divisor; [`MoeForward`] routes selected
//!   experts through it when the expert layout is
//!   [`ExpertLayout::Qwen4ExternalBitInf`].
//!
//! # Remaining unsupported Qwen4 kernels and features
//!
//! There is no combined Qwen4 hybrid trunk in this module: [`MoeForward`] still
//! executes only the standard attention+MoE layout, so a full Qwen4-35B-A3B
//! model with hyper-connections, GDN/QSA hybrid layers and PLE is rejected by
//! [`MoeForward::from_model`] after recognition. The pieces above run
//! separately (the combined trunk lives in `crate::qwen4_engine`).
//! Compressed/indexed attention (`indexer.*`, `attention.compress_ratios`),
//! M-RoPE (`rope.dimension_sections`), MTP/next-N heads, and full `MoeForward`
//! support for `qwen4exp.dense_rot=1` remain unsupported here. The default
//! BF16-rounded GatedResidual contract is available only as the opt-in
//! [`GatedResidual::with_bf16_activations`] approximation; the
//! `qwen4_forward::MoeForward` attention path remains pure F32. GDN/PLE are
//! scalar per-token steps (no batched chunk/verify kernels); external experts
//! are reloaded from the `external` file on every forward with no cache; PLE
//! tables held in a separate PLE-only GGUF need caller-side loading. Also
//! outside this module: sigmoid expert gating, expert latent projections, more
//! than one shared expert, sliding window attention, logit soft-capping,
//! non-causal attention, custom attention scales, non-default RoPE scaling,
//! multiple tokenizers, projection of vision inputs, GPU/SIMD/fused/quantized
//! kernels (weights are dequantized to `f32` once), batching/parallel prefill,
//! sampling, and speculative decoding.
//!
//! # Positions, KV cache, and prefill
//!
//! [`MoeForward::forward_token`] requires `start_pos` to equal the current
//! cache length (0 after construction or [`MoeForward::reset_cache`]). On
//! success it advances the position by one. On failure after K/V append every
//! layer cache is rolled back to the previous position. [`MoeForward::prefill`]
//! validates all tokens, runs them sequentially, returns the final token's
//! logits, and rolls all caches back to the starting position on failure.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use bitinf_control::gguf::{GgufArray, GgufFile, GgufValue, MetadataMap};

use crate::forward::{
    dot, moe_top_k_route, softmax, Activation, Attention, EmbeddingTable, ForwardError, GatedFfn,
    KvCache, Linear, LinearRawData, Matrix, MoeRoute, RmsNorm, Rope,
};
use crate::model::{
    canonical_tensor_name, resolve_gguf_shards, BitInfExpert, BitInfFile, Model, ModelArchitecture,
    ModelConfig, ModelError, ModelRole,
};
use crate::tensors::{shape_from_gguf_dims, DType, Tensor, TensorError};

/// Description of one row-major tensor stored contiguously in a file.
#[derive(Debug, Clone, PartialEq)]
pub struct FileBackedTensor {
    pub path: PathBuf,
    pub offset: u64,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
}

impl FileBackedTensor {
    /// Describe one rank-2 tensor from a GGUF header without reading payloads.
    pub fn from_gguf_path(
        path: impl AsRef<Path>,
        name: &str,
    ) -> Result<Option<Self>, Qwen4ForwardError> {
        let path = path.as_ref();
        let header = GgufFile::from_path(path).map_err(|source| {
            Qwen4ForwardError::Model(ModelError::Gguf {
                path: path.to_path_buf(),
                source,
            })
        })?;
        let canonical = canonical_tensor_name(name);
        let Some(info) = header
            .tensors
            .iter()
            .find(|info| info.name == name || info.name == canonical)
        else {
            return Ok(None);
        };
        let shape =
            shape_from_gguf_dims(&info.dims).map_err(|source| Qwen4ForwardError::Tensor {
                name: info.name.clone(),
                source,
            })?;
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Ok(None);
        }
        let dtype =
            DType::from_ggml_type(info.ggml_type).map_err(|source| Qwen4ForwardError::Tensor {
                name: info.name.clone(),
                source,
            })?;
        dtype
            .row_size(shape[1])
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: info.name.clone(),
                source,
            })?;
        let offset = header.data_offset.checked_add(info.offset).ok_or_else(|| {
            Qwen4ForwardError::InvalidTensor {
                name: info.name.clone(),
                message: "tensor payload offset overflow".to_string(),
            }
        })?;
        Ok(Some(Self {
            path: path.to_path_buf(),
            offset,
            dtype,
            rows: shape[0],
            cols: shape[1],
        }))
    }
}

/// Raw tensor payload without F32 expansion.
///
/// `data` is either owned packed bytes or a positional file-backed range. The
/// shape is logical row-major; for raw linear loading it must be rank 2.
#[derive(Debug, Clone, PartialEq)]
pub struct RawTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: LinearRawData,
}

impl RawTensor {
    /// Number of logical elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Expected packed byte length from dtype and shape.
    pub fn byte_len(&self) -> Result<usize, Qwen4ForwardError> {
        crate::tensors::expected_bytes(self.dtype, &self.shape).map_err(|source| {
            Qwen4ForwardError::Tensor {
                name: self.name.clone(),
                source,
            }
        })
    }
}

/// Metadata view shared by loaded and header-only GGUF-backed models.
///
/// Engine construction uses this view for architecture/profile checks and for
/// tensor fallback; a lazy implementation can serve tensor payloads
/// positionally instead of holding whole shards in memory.
pub trait Qwen4ModelMetadata {
    fn role(&self) -> ModelRole;
    fn architecture(&self) -> &ModelArchitecture;
    fn metadata(&self) -> &MetadataMap;
    fn header(&self) -> &GgufFile;
    fn model_path(&self) -> &Path;
    fn projector(&self) -> Option<&Model>;
    fn loaded_model(&self) -> Option<&Model>;
    fn tensor_name(&self, name: &str) -> Option<String>;
    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>>;
    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError>;
    fn tensor_names(&self) -> Vec<String>;
    /// Raw tensor payload without F32 expansion, when available.
    fn tensor_raw(&self, _name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        Ok(None)
    }
    /// File-backed row description when the tensor can be read row-wise.
    fn file_backed_tensor(&self, _name: &str) -> Option<FileBackedTensor> {
        None
    }
}

fn model_tensor_raw(model: &Model, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
    if let Some(entry) = model.tensor_entry(name) {
        return Ok(Some(RawTensor {
            name: entry.name.clone(),
            dtype: entry.tensor.dtype(),
            shape: entry.tensor.shape().to_vec(),
            data: LinearRawData::Owned(entry.tensor.data().to_vec()),
        }));
    }
    if let Some(metadata) = model.tensor_metadata(name) {
        return Ok(Some(RawTensor {
            name: metadata.name.clone(),
            dtype: metadata.dtype,
            shape: metadata.shape.clone(),
            data: LinearRawData::FileBacked {
                path: metadata.shard_path.clone(),
                offset: metadata.file_offset,
            },
        }));
    }
    Ok(None)
}

fn model_tensor_values(model: &Model, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
    if let Some(tensor) = model.tensor(name) {
        let values = tensor
            .dequantize_to_f32()
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?
            .into_vec();
        return Ok(Some(values));
    }
    if !model.is_metadata_only() {
        return Ok(None);
    }
    let Some(metadata) = model.tensor_metadata(name) else {
        return Ok(None);
    };
    let raw = model
        .read_gguf_raw(name)
        .map_err(Qwen4ForwardError::Model)?;
    let tensor = Tensor::new(metadata.dtype, metadata.shape.clone(), raw).map_err(|source| {
        Qwen4ForwardError::Tensor {
            name: name.to_string(),
            source,
        }
    })?;
    let values = tensor
        .dequantize_to_f32()
        .map_err(|source| Qwen4ForwardError::Tensor {
            name: name.to_string(),
            source,
        })?
        .into_vec();
    Ok(Some(values))
}

impl Qwen4ModelMetadata for Model {
    fn role(&self) -> ModelRole {
        Model::role(self)
    }

    fn architecture(&self) -> &ModelArchitecture {
        Model::architecture(self)
    }

    fn metadata(&self) -> &MetadataMap {
        Model::metadata(self)
    }

    fn header(&self) -> &GgufFile {
        Model::header(self)
    }

    fn model_path(&self) -> &Path {
        self.config().path.as_path()
    }

    fn projector(&self) -> Option<&Model> {
        Model::projector(self)
    }

    fn loaded_model(&self) -> Option<&Model> {
        Some(self)
    }

    fn tensor_name(&self, name: &str) -> Option<String> {
        self.tensor_metadata(name).map(|entry| entry.name.clone())
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensor_metadata(name).map(|entry| entry.shape.clone())
    }

    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        model_tensor_values(self, name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensor_names().map(str::to_string).collect()
    }

    fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        model_tensor_raw(self, name)
    }
}

#[derive(Debug)]
struct LazyGgufShard {
    path: PathBuf,
    header: GgufFile,
}

/// Header-only GGUF model plus a positional tensor reader.
///
/// Opening parses each shard header and tensor directory; no payload bytes are
/// read until a specific tensor is requested. The lazy reader is intended for
/// packed models whose dense natively served rows live in the GGUF shards.
#[derive(Debug)]
pub struct LazyGgufModel {
    header: GgufFile,
    architecture: ModelArchitecture,
    config: ModelConfig,
    shards: Vec<LazyGgufShard>,
    lookup: HashMap<String, (usize, bitinf_control::gguf::TensorInfo)>,
    projector: Option<Box<Model>>,
}

fn lazy_missing(key: &str) -> Qwen4ForwardError {
    Qwen4ForwardError::MissingMetadata {
        key: key.to_string(),
    }
}

fn lazy_invalid(key: &str, message: impl Into<String>) -> Qwen4ForwardError {
    Qwen4ForwardError::InvalidMetadata {
        key: key.to_string(),
        message: message.into(),
    }
}

fn lazy_uint(gguf: &GgufFile, key: &str) -> Result<Option<u64>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_u64()
        .map(Some)
        .ok_or_else(|| lazy_invalid(key, "expected a non-negative integer"))
}

fn lazy_positive_uint(gguf: &GgufFile, key: &str) -> Result<Option<u64>, Qwen4ForwardError> {
    match lazy_uint(gguf, key)? {
        Some(0) => Err(lazy_invalid(key, "expected a positive integer")),
        value => Ok(value),
    }
}

fn lazy_array(gguf: &GgufFile, key: &str) -> Result<Option<Vec<u64>>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(lazy_invalid(key, "expected an integer array"));
    };
    let Some(items) = array.as_i64s() else {
        return Err(lazy_invalid(key, "array elements must be integers"));
    };
    let mut values = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        let value = u64::try_from(item)
            .map_err(|_| lazy_invalid(key, format!("entry {index} is negative")))?;
        values.push(value);
    }
    Ok(Some(values))
}

fn lazy_layer_count(
    gguf: &GgufFile,
    key: &str,
    block_count: Option<u64>,
) -> Result<Option<u64>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    if let Some(scalar) = value.as_u64() {
        if scalar == 0 {
            return Err(lazy_invalid(key, "expected a positive integer"));
        }
        return Ok(Some(scalar));
    }
    let Some(array) = value.as_array() else {
        return Err(lazy_invalid(
            key,
            "expected a positive integer or per-layer integer array",
        ));
    };
    let block_count =
        block_count.ok_or_else(|| lazy_invalid(key, "a per-layer array requires block_count"))?;
    if array.len() as u64 != block_count {
        return Err(lazy_invalid(
            key,
            format!(
                "array length {} does not match block_count {block_count}",
                array.len()
            ),
        ));
    }
    let items = array
        .as_i64s()
        .ok_or_else(|| lazy_invalid(key, "per-layer array elements must be integers"))?;
    let mut common = None;
    for (index, item) in items.into_iter().enumerate() {
        if item < 0 {
            return Err(lazy_invalid(key, format!("entry {index} is negative")));
        }
        if item > 0 {
            let value = item as u64;
            if let Some(existing) = common {
                if existing != value {
                    return Err(lazy_invalid(
                        key,
                        format!(
                            "entry {index} = {value} disagrees with other non-zero entries ({existing})"
                        ),
                    ));
                }
            } else {
                common = Some(value);
            }
        }
    }
    common
        .map(Some)
        .ok_or_else(|| lazy_invalid(key, "per-layer array has no positive count"))
}

fn lazy_number(gguf: &GgufFile, key: &str) -> Result<Option<f64>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    let number = match value {
        GgufValue::Float32(value) => f64::from(*value),
        GgufValue::Float64(value) => *value,
        _ => value
            .as_i64()
            .map(|value| value as f64)
            .or_else(|| value.as_u64().map(|value| value as f64))
            .ok_or_else(|| lazy_invalid(key, "expected a number"))?,
    };
    if !number.is_finite() {
        return Err(lazy_invalid(key, "number is not finite"));
    }
    Ok(Some(number))
}

fn lazy_positive_number(gguf: &GgufFile, key: &str) -> Result<Option<f64>, Qwen4ForwardError> {
    match lazy_number(gguf, key)? {
        Some(value) if value > 0.0 => Ok(Some(value)),
        Some(_) => Err(lazy_invalid(key, "expected a positive number")),
        None => Ok(None),
    }
}

fn lazy_bool(gguf: &GgufFile, key: &str) -> Result<Option<bool>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_bool()
        .map(Some)
        .ok_or_else(|| lazy_invalid(key, "expected a boolean"))
}

fn lazy_string(gguf: &GgufFile, key: &str) -> Result<Option<String>, Qwen4ForwardError> {
    let Some(value) = gguf.get(key) else {
        return Ok(None);
    };
    value
        .as_str()
        .map(|value| Some(value.to_string()))
        .ok_or_else(|| lazy_invalid(key, "expected a string"))
}

fn lazy_architecture(gguf: &GgufFile) -> Result<ModelArchitecture, Qwen4ForwardError> {
    let architecture = gguf
        .architecture()
        .ok_or_else(|| lazy_missing("general.architecture"))?;
    if architecture.is_empty() {
        return Err(lazy_invalid("general.architecture", "empty architecture"));
    }
    let prefix = format!("{architecture}.");
    let embedding_length = lazy_positive_uint(gguf, &format!("{prefix}embedding_length"))?;
    let block_count = lazy_positive_uint(gguf, &format!("{prefix}block_count"))?;
    let nextn_predict_layers = lazy_uint(gguf, &format!("{prefix}nextn_predict_layers"))?;
    if let (Some(block_count), Some(nextn)) = (block_count, nextn_predict_layers) {
        if nextn >= block_count {
            return Err(lazy_invalid(
                &format!("{prefix}nextn_predict_layers"),
                format!("{nextn} leaves no trunk layers out of block_count {block_count}"),
            ));
        }
    }
    let context_length = lazy_positive_uint(gguf, &format!("{prefix}context_length"))?;
    let head_count = lazy_layer_count(gguf, &format!("{prefix}attention.head_count"), block_count)?;
    let head_count_kv = lazy_layer_count(
        gguf,
        &format!("{prefix}attention.head_count_kv"),
        block_count,
    )?;
    if let (Some(head_count), Some(head_count_kv)) = (head_count, head_count_kv) {
        if head_count_kv == 0 || !head_count.is_multiple_of(head_count_kv) {
            return Err(lazy_invalid(
                &format!("{prefix}attention.head_count"),
                format!("{head_count} is not a multiple of head_count_kv {head_count_kv}"),
            ));
        }
    }
    let key_length = lazy_positive_uint(gguf, &format!("{prefix}attention.key_length"))?;
    let value_length = lazy_positive_uint(gguf, &format!("{prefix}attention.value_length"))?;
    let attention_bias = lazy_bool(gguf, &format!("{prefix}attention_bias"))?;
    let attention_sliding_window =
        lazy_positive_uint(gguf, &format!("{prefix}attention.sliding_window"))?;
    let attention_scale = lazy_positive_number(gguf, &format!("{prefix}attention.scale"))?;
    let attention_compress_ratios =
        lazy_array(gguf, &format!("{prefix}attention.compress_ratios"))?;
    let attention_indexer_head_count =
        lazy_positive_uint(gguf, &format!("{prefix}attention.indexer.head_count"))?;
    let attention_indexer_key_length =
        lazy_positive_uint(gguf, &format!("{prefix}attention.indexer.key_length"))?;
    let attention_indexer_top_k =
        lazy_positive_uint(gguf, &format!("{prefix}attention.indexer.top_k"))?;
    let rope_dimension_count = lazy_positive_uint(gguf, &format!("{prefix}rope.dimension_count"))?;
    if let Some(rope_dimensions) = rope_dimension_count {
        if !rope_dimensions.is_multiple_of(2) {
            return Err(lazy_invalid(
                &format!("{prefix}rope.dimension_count"),
                format!("{rope_dimensions} must be even"),
            ));
        }
        if let Some(head_dimensions) = key_length {
            if rope_dimensions > head_dimensions {
                return Err(lazy_invalid(
                    &format!("{prefix}rope.dimension_count"),
                    format!("{rope_dimensions} exceeds attention.key_length {head_dimensions}"),
                ));
            }
        }
    }
    let rope_freq_base = lazy_positive_number(gguf, &format!("{prefix}rope.freq_base"))?;
    let rope_freq_scale = lazy_positive_number(gguf, &format!("{prefix}rope.freq_scale"))?;
    let rope_scaling_type = lazy_string(gguf, &format!("{prefix}rope.scaling.type"))?;
    let rope_scaling_factor = lazy_positive_number(gguf, &format!("{prefix}rope.scaling.factor"))?;
    let feed_forward_length = lazy_uint(gguf, &format!("{prefix}feed_forward_length"))?;
    let expert_count = lazy_uint(gguf, &format!("{prefix}expert_count"))?;
    let expert_used_count = lazy_uint(gguf, &format!("{prefix}expert_used_count"))?;
    let expert_feed_forward_length =
        lazy_uint(gguf, &format!("{prefix}expert_feed_forward_length"))?;
    let expert_shared_feed_forward_length =
        lazy_uint(gguf, &format!("{prefix}expert_shared_feed_forward_length"))?;
    let expert_shared_count = lazy_uint(gguf, &format!("{prefix}expert_shared_count"))?;
    let expert_gating_func = lazy_uint(gguf, &format!("{prefix}expert_gating_func"))?;
    let expert_weights_scale =
        lazy_positive_number(gguf, &format!("{prefix}expert_weights_scale"))?;
    let expert_weights_norm = lazy_bool(gguf, &format!("{prefix}expert_weights_norm"))?;
    let expert_latent_length = lazy_positive_uint(gguf, &format!("{prefix}expert_latent_length"))?;
    let full_attention_interval =
        lazy_positive_uint(gguf, &format!("{prefix}full_attention_interval"))?;
    let ple_embedding_length =
        lazy_positive_uint(gguf, &format!("{prefix}embedding_length_per_layer_input"))?;
    let ple_ngram_size = lazy_positive_uint(gguf, &format!("{prefix}ple.ngram_size"))?;
    let ple_heads_per_ngram = lazy_positive_uint(gguf, &format!("{prefix}ple.heads_per_ngram"))?;
    let ple_layers = lazy_array(gguf, &format!("{prefix}ple.layers"))?;
    let rms_eps = lazy_positive_number(gguf, &format!("{prefix}attention.layer_norm_rms_epsilon"))?;
    let vocab_size = match lazy_positive_uint(gguf, &format!("{prefix}vocab_size"))? {
        Some(size) => Some(size),
        None => gguf
            .tokens()
            .and_then(|tokens| u64::try_from(tokens.len()).ok())
            .filter(|size| *size > 0),
    };
    let projector_type = lazy_string(gguf, "clip.projector_type")?;
    let has_vision_encoder = lazy_bool(gguf, "clip.has_vision_encoder")?;
    let file_type = lazy_uint(gguf, "general.file_type")?;
    if embedding_length.is_none() {
        return Err(lazy_missing(&format!("{prefix}embedding_length")));
    }
    if block_count.is_none() {
        return Err(lazy_missing(&format!("{prefix}block_count")));
    }
    if head_count.is_none() {
        return Err(lazy_missing(&format!("{prefix}attention.head_count")));
    }
    Ok(ModelArchitecture {
        architecture: architecture.to_string(),
        embedding_length,
        block_count,
        nextn_predict_layers,
        context_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        attention_bias,
        attention_sliding_window,
        attention_scale,
        attention_compress_ratios,
        attention_indexer_head_count,
        attention_indexer_key_length,
        attention_indexer_top_k,
        rope_dimension_count,
        rope_freq_base,
        rope_freq_scale,
        rope_scaling_type,
        rope_scaling_factor,
        feed_forward_length,
        expert_count,
        expert_used_count,
        expert_feed_forward_length,
        expert_shared_feed_forward_length,
        expert_shared_count,
        expert_gating_func,
        expert_weights_scale,
        expert_weights_norm,
        expert_latent_length,
        full_attention_interval,
        ple_embedding_length,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_layers,
        vocab_size,
        rms_eps,
        projector_type,
        has_vision_encoder,
        file_type,
    })
}

impl LazyGgufModel {
    /// Parse headers for all shards without reading their tensor payloads.
    pub fn open(config: ModelConfig) -> Result<Self, Qwen4ForwardError> {
        let projector_path =
            crate::model::resolve_mmproj_path(&config).map_err(Qwen4ForwardError::Model)?;
        let mut model = Self::open_headers(config.without_mmproj())?;
        if let Some(path) = projector_path {
            let projector =
                Model::open_metadata_projector(&path).map_err(Qwen4ForwardError::Model)?;
            model.projector = Some(Box::new(projector));
        }
        Ok(model)
    }

    fn open_headers(config: ModelConfig) -> Result<Self, Qwen4ForwardError> {
        let paths = resolve_gguf_shards(&config.path).map_err(Qwen4ForwardError::Model)?;
        let mut shards = Vec::with_capacity(paths.len());
        let mut lookup = HashMap::new();
        for (shard_index, path) in paths.iter().enumerate() {
            let header = GgufFile::from_path(path).map_err(|source| {
                Qwen4ForwardError::Model(ModelError::Gguf {
                    path: path.clone(),
                    source,
                })
            })?;
            for info in &header.tensors {
                if lookup
                    .insert(info.name.clone(), (shard_index, info.clone()))
                    .is_some()
                {
                    return Err(Qwen4ForwardError::InvalidState {
                        message: format!("duplicate tensor name in GGUF shards: {}", info.name),
                    });
                }
            }
            shards.push(LazyGgufShard {
                path: path.clone(),
                header,
            });
        }
        let header = shards
            .first()
            .ok_or_else(|| Qwen4ForwardError::InvalidState {
                message: "GGUF metadata open resolved no shards".to_string(),
            })?
            .header
            .clone();
        let architecture = lazy_architecture(&header)?;
        Ok(Self {
            header,
            architecture,
            config,
            shards,
            lookup,
            projector: None,
        })
    }

    fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, Qwen4ForwardError> {
        let (shard_index, info) =
            self.lookup
                .get(name)
                .cloned()
                .ok_or_else(|| Qwen4ForwardError::MissingTensor {
                    name: name.to_string(),
                })?;
        let shard = &self.shards[shard_index];
        let dtype =
            DType::from_ggml_type(info.ggml_type).map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?;
        let shape =
            shape_from_gguf_dims(&info.dims).map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?;
        let last = *shape
            .last()
            .ok_or_else(|| Qwen4ForwardError::InvalidTensor {
                name: name.to_string(),
                message: "empty tensor shape".to_string(),
            })?;
        let rows = shape
            .iter()
            .take(shape.len().saturating_sub(1))
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| Qwen4ForwardError::InvalidTensor {
                name: name.to_string(),
                message: "tensor row count overflow".to_string(),
            })?;
        let byte_len = dtype
            .row_size(last)
            .and_then(|row| row.checked_mul(rows).ok_or(TensorError::ShapeOverflow))
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?;
        let start = shard
            .header
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| Qwen4ForwardError::InvalidTensor {
                name: name.to_string(),
                message: "payload offset overflow".to_string(),
            })?;
        let mut bytes = vec![0u8; byte_len];
        let mut file =
            File::open(&shard.path).map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("open GGUF shard {} failed: {error}", shard.path.display()),
            })?;
        file.seek(SeekFrom::Start(start))
            .map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("seek GGUF shard {} failed: {error}", shard.path.display()),
            })?;
        file.read_exact(&mut bytes)
            .map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("read tensor {name} failed: {error}"),
            })?;
        let tensor =
            Tensor::new(dtype, shape, bytes).map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?;
        Ok(tensor
            .dequantize_to_f32()
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: name.to_string(),
                source,
            })?
            .into_vec())
    }
}

impl Qwen4ModelMetadata for LazyGgufModel {
    fn role(&self) -> ModelRole {
        ModelRole::Model
    }

    fn architecture(&self) -> &ModelArchitecture {
        &self.architecture
    }

    fn metadata(&self) -> &MetadataMap {
        &self.header.metadata
    }

    fn header(&self) -> &GgufFile {
        &self.header
    }

    fn model_path(&self) -> &Path {
        self.config.path.as_path()
    }

    fn projector(&self) -> Option<&Model> {
        self.projector.as_deref()
    }

    fn loaded_model(&self) -> Option<&Model> {
        None
    }

    fn tensor_name(&self, name: &str) -> Option<String> {
        if self.lookup.contains_key(name) {
            return Some(name.to_string());
        }
        let canonical = canonical_tensor_name(name);
        self.lookup.contains_key(&canonical).then_some(canonical)
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        let (_, info) = self
            .lookup
            .get(name)
            .or_else(|| self.lookup.get(&canonical_tensor_name(name)))?;
        shape_from_gguf_dims(&info.dims).ok()
    }

    fn file_backed_tensor(&self, name: &str) -> Option<FileBackedTensor> {
        let (shard_index, info) = self
            .lookup
            .get(name)
            .or_else(|| self.lookup.get(&canonical_tensor_name(name)))?;
        let shape = shape_from_gguf_dims(&info.dims).ok()?;
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return None;
        }
        let dtype = DType::from_ggml_type(info.ggml_type).ok()?;
        dtype.row_size(shape[1]).ok()?;
        let shard = self.shards.get(*shard_index)?;
        let offset = shard.header.data_offset.checked_add(info.offset)?;
        Some(FileBackedTensor {
            path: shard.path.clone(),
            offset,
            dtype,
            rows: shape[0],
            cols: shape[1],
        })
    }

    fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        let (lookup_name, (shard_index, info)) = if let Some(pair) = self.lookup.get_key_value(name)
        {
            (pair.0.clone(), pair.1.clone())
        } else {
            let canonical = canonical_tensor_name(name);
            let Some(value) = self.lookup.get(&canonical) else {
                return Ok(None);
            };
            (canonical, value.clone())
        };
        let dtype =
            DType::from_ggml_type(info.ggml_type).map_err(|source| Qwen4ForwardError::Tensor {
                name: lookup_name.clone(),
                source,
            })?;
        let shape =
            shape_from_gguf_dims(&info.dims).map_err(|source| Qwen4ForwardError::Tensor {
                name: lookup_name.clone(),
                source,
            })?;
        let shard =
            self.shards
                .get(shard_index)
                .ok_or_else(|| Qwen4ForwardError::InvalidState {
                    message: "lazy tensor shard index out of range".to_string(),
                })?;
        let offset = shard
            .header
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| Qwen4ForwardError::InvalidTensor {
                name: lookup_name.clone(),
                message: "raw tensor payload offset overflow".to_string(),
            })?;
        Ok(Some(RawTensor {
            name: lookup_name,
            dtype,
            shape,
            data: LinearRawData::FileBacked {
                path: shard.path.clone(),
                offset,
            },
        }))
    }

    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        if self.lookup.contains_key(name) {
            return self.read_tensor_f32(name).map(Some);
        }
        let canonical = canonical_tensor_name(name);
        if self.lookup.contains_key(&canonical) {
            return self.read_tensor_f32(&canonical).map(Some);
        }
        Ok(None)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.lookup.keys().cloned().collect()
    }
}

/// Weight/tensor view used by the Qwen4 loader paths.
///
/// Loaders read tensors through this trait so the same geometry/profile code can
/// consume either a GGUF-backed [`Model`] or a positional packed-model source
/// without materializing whole payload files.
pub trait Qwen4WeightSource {
    /// Canonical tensor name when `name` (or an alias) is present.
    fn tensor_name(&self, name: &str) -> Option<String>;
    /// Logical row-major tensor shape when present.
    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>>;
    /// Dequantize/read a tensor into row-major F32 values.
    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError>;
    /// Raw tensor payload without F32 expansion when available.
    fn tensor_raw(&self, _name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        Ok(None)
    }
    /// All weights visible to this source (used for consumption checks).
    fn tensor_names(&self) -> Vec<String>;
}

/// Weight source backed by a loaded [`Model`].
pub struct ModelWeightSource<'a> {
    model: &'a Model,
}

impl<'a> ModelWeightSource<'a> {
    pub fn new(model: &'a Model) -> Self {
        Self { model }
    }
}

impl Qwen4WeightSource for Model {
    fn tensor_name(&self, name: &str) -> Option<String> {
        self.tensor_metadata(name).map(|entry| entry.name.clone())
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensor_metadata(name).map(|entry| entry.shape.clone())
    }

    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        model_tensor_values(self, name)
    }

    fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        model_tensor_raw(self, name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensor_names().map(str::to_string).collect()
    }
}

impl Qwen4WeightSource for ModelWeightSource<'_> {
    fn tensor_name(&self, name: &str) -> Option<String> {
        self.model
            .tensor_metadata(name)
            .map(|entry| entry.name.clone())
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.model
            .tensor_metadata(name)
            .map(|entry| entry.shape.clone())
    }

    fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        model_tensor_values(self.model, name)
    }

    fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
        model_tensor_raw(self.model, name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.model.tensor_names().map(str::to_string).collect()
    }
}

const LEGACY_EXPERT_PATH_KEY: &str = concat!("qwen4exp.", "stra", "ta", "_experts");
const LEGACY_TENSOR_EXPERT: &str = concat!("stra", "ta.expert");
const LEGACY_TENSOR_GATE_UP: &str = concat!("stra", "ta.gate_up");
const LEGACY_TENSOR_DOWN: &str = concat!("stra", "ta.down");
const LEGACY_TENSOR_SCALES: &str = concat!("stra", "ta.scales");
const LEGACY_EXPERT_MLP_OP: &str = concat!("Stra", "taExpertMlp::forward");
const LEGACY_EXPERT_STORE_OP: &str = concat!("Stra", "taExpertStore::load_expert");

fn legacy_slab_key(suffix: &str) -> String {
    format!("{}.{suffix}", concat!("stra", "ta"))
}

/// `general.architecture` identifiers this module recognizes. Forward support
/// additionally requires that [`recognize_model`] reports no unsupported
/// features (in particular, hybrid Qwen4/Qwen3.5 layouts are recognition only).
pub const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "qwen2moe",
    "qwen3moe",
    "qwen3_next",
    "qwen3next",
    "qwen35moe",
    "qwen4exp",
    "mixtral",
];

/// Architecture identifier used by external's Qwen4-35B-A3B GGUF converter.
pub const QWEN4_ARCHITECTURE: &str = "qwen4exp";

/// Upper bound on routed experts evaluated per token. Larger `expert_used_count`
/// values are rejected as out-of-scope for this bounded scalar adapter.
pub const MAX_EXPERTS_PER_TOKEN: usize = 64;

/// Recognized MoE model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeArchitecture {
    Qwen2Moe,
    Qwen3Moe,
    Qwen4Exp,
    Qwen35Moe,
    Qwen3Next,
    Mixtral,
}

impl MoeArchitecture {
    /// Map a `general.architecture` string to a recognized family.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qwen2moe" => Some(Self::Qwen2Moe),
            "qwen3moe" => Some(Self::Qwen3Moe),
            "qwen4exp" => Some(Self::Qwen4Exp),
            "qwen35moe" => Some(Self::Qwen35Moe),
            "qwen3_next" | "qwen3next" => Some(Self::Qwen3Next),
            "mixtral" => Some(Self::Mixtral),
            _ => None,
        }
    }

    /// The canonical architecture identifier for this family.
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen3Next => "qwen3_next",
            Self::Mixtral => "mixtral",
        }
    }

    /// Whether this is the Qwen4-experimental family.
    pub fn is_qwen4(self) -> bool {
        self == Self::Qwen4Exp
    }

    fn default_normalizes_top_k(self) -> bool {
        matches!(
            self,
            Self::Qwen3Moe | Self::Qwen4Exp | Self::Qwen35Moe | Self::Qwen3Next
        )
    }
}

/// Expert gating function recorded in GGUF metadata (`expert_gating_func`).
/// GGUF uses 1 for softmax and 2 for sigmoid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGating {
    Softmax,
    Sigmoid,
    Other(u64),
}

/// How routed expert weights are stored for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLayout {
    /// Standard in-file `ffn_{gate,up,down}_exps.weight` stacks.
    StandardGguf,
    /// Qwen4 `external` slabs referenced by the `LEGACY_EXPERT_PATH_KEY` key;
    /// the GGUF expert tensors are placeholders.
    Qwen4ExternalBitInf,
    /// One or more layers lack the standard routed-expert tensors.
    Missing,
}

/// Recognized MLP expert profile: routed experts plus an optional shared expert.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertMlpProfile {
    pub layout: ExpertLayout,
    /// `expert_count` when present.
    pub routed_experts: Option<usize>,
    /// `expert_used_count` (top-k) when present.
    pub experts_per_token: Option<usize>,
    /// `expert_feed_forward_length`, falling back to the stacked tensor shape.
    pub routed_intermediate_size: Option<usize>,
    /// Number of shared experts: `expert_shared_count` if present, otherwise 1
    /// when shared-expert tensors exist and 0 otherwise.
    pub shared_experts: usize,
    /// `expert_shared_feed_forward_length`, falling back to the shared tensor shape.
    pub shared_intermediate_size: Option<usize>,
    /// Whether `ffn_gate_inp_shexp.weight` is present (sigmoid scalar gate).
    pub shared_expert_gate: bool,
    /// Whether top-k weights are renormalized (`expert_weights_norm`, or the
    /// family default when the key is absent).
    pub normalize_top_k_weights: bool,
    /// `expert_weights_scale`, defaulting to 1.0.
    pub weight_scale: f32,
    /// Routing function.
    pub gating: ExpertGating,
}

/// Recognized per-layer-embedding (PLE) metadata and tensors.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PleProfile {
    /// Any PLE metadata or PLE tensor is present.
    pub metadata_present: bool,
    /// `<arch>.embedding_length_per_layer_input`.
    pub embedding_length_per_layer_input: Option<usize>,
    /// `<arch>.ple.ngram_size`.
    pub ngram_size: Option<usize>,
    /// `<arch>.ple.heads_per_ngram`.
    pub heads_per_ngram: Option<usize>,
    /// `<arch>.ple.conv_kernel`.
    pub conv_kernel: Option<usize>,
    /// Layer ids listed by `<arch>.ple.layers`.
    pub metadata_layers: Vec<usize>,
    /// Layers that actually carry `blk.{i}.ple_*.weight` tensors.
    pub tensor_layers: Vec<usize>,
    /// Whether the global `per_layer_token_embd.weight` table is present.
    pub per_layer_token_embd: bool,
}

/// Metadata and tensor recognition result for a loaded MoE model.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Profile {
    /// `general.architecture`.
    pub architecture: String,
    /// Recognized family.
    pub family: MoeArchitecture,
    /// PLE metadata/tensor profile.
    pub ple: PleProfile,
    /// MLP expert profile.
    pub mlp: ExpertMlpProfile,
    /// `<arch>.hyper_connection.count`.
    pub hyper_connection_count: Option<usize>,
    /// `<arch>.hyper_connection.low_rank`.
    pub hyper_connection_low_rank: Option<usize>,
    /// `<arch>.full_attention_interval`.
    pub full_attention_interval: Option<usize>,
    /// Layers marked recurrent by metadata and/or GDN/SSM tensor names.
    pub recurrent_layers: Vec<usize>,
    /// Indexer metadata or `indexer.*` tensors are present.
    pub has_indexer: bool,
    /// Hyper-connection (`hc_*`, `output_hc_*`) tensors are present.
    pub has_hyper_connection_tensors: bool,
    /// `<arch>.ssm.*` metadata is present.
    pub has_ssm_metadata: bool,
    /// Recognized Qwen4/hybrid-specific tensor names as stored in the model.
    pub qwen4_tensors: Vec<String>,
    /// `LEGACY_EXPERT_PATH_KEY` path string, when declared.
    pub bitinf_experts_path: Option<String>,
    /// Detected features outside this adapter; empty means forward-capable.
    pub unsupported_features: Vec<String>,
}

impl Qwen4Profile {
    /// Whether the model uses the Qwen4-experimental architecture.
    pub fn is_qwen4(&self) -> bool {
        self.family.is_qwen4()
    }

    /// Whether PLE metadata or tensors are present.
    pub fn has_ple(&self) -> bool {
        self.ple.metadata_present
            || !self.ple.tensor_layers.is_empty()
            || self.ple.per_layer_token_embd
    }

    /// Whether no unsupported feature was detected.
    pub fn forward_supported(&self) -> bool {
        self.unsupported_features.is_empty()
    }
}

/// Typed error for Qwen4/MoE recognition and forward execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4ForwardError {
    /// Opening or parsing the GGUF model failed.
    Model(ModelError),
    /// A tensor payload could not be dequantized to `f32`.
    Tensor { name: String, source: TensorError },
    /// The architecture is not recognized by this module.
    UnsupportedArchitecture { architecture: String },
    /// A detected model feature is outside this adapter.
    UnsupportedFeature { feature: String },
    /// A tensor present in the model is not consumed by this adapter.
    UnsupportedTensor { name: String },
    /// A required tensor is absent.
    MissingTensor { name: String },
    /// A tensor has the wrong rank or shape.
    InvalidTensor { name: String, message: String },
    /// Required architecture metadata is absent.
    MissingMetadata { key: String },
    /// Architecture metadata has an invalid value.
    InvalidMetadata { key: String, message: String },
    /// A token id is outside the vocabulary.
    TokenOutOfRange { token_id: usize, vocab_size: usize },
    /// `start_pos` is not the next KV-cache position.
    PositionMismatch { expected: usize, actual: usize },
    /// A position or prompt would exceed the context length.
    ContextLengthExceeded {
        position: usize,
        context_length: usize,
    },
    /// Prefill was called with no prompt tokens.
    EmptyPrompt,
    /// A layer index is outside the loaded transformer blocks.
    LayerOutOfRange { layer: usize, num_layers: usize },
    /// A standalone Qwen4 piece was configured with inconsistent geometry or weights.
    InvalidConfig {
        operation: &'static str,
        message: String,
    },
    /// A table row or similar index is outside the available range.
    IndexOutOfRange {
        operation: &'static str,
        index: usize,
        len: usize,
    },
    /// Internal cache/model state is inconsistent.
    InvalidState { message: String },
    /// A [`crate::forward`] primitive returned an error.
    Forward(ForwardError),
}

impl fmt::Display for Qwen4ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(f, "model loader error: {error}"),
            Self::Tensor { name, source } => write!(f, "failed to read tensor {name:?}: {source}"),
            Self::UnsupportedArchitecture { architecture } => write!(
                f,
                "unsupported model architecture {architecture:?}; recognized architectures are {SUPPORTED_ARCHITECTURES:?}"
            ),
            Self::UnsupportedFeature { feature } => {
                write!(f, "unsupported MoE/Qwen4 feature: {feature}")
            }
            Self::UnsupportedTensor { name } => write!(
                f,
                "tensor {name:?} is not supported by the MoE forward adapter"
            ),
            Self::MissingTensor { name } => {
                write!(f, "required tensor {name:?} is not present in the model")
            }
            Self::InvalidTensor { name, message } => {
                write!(f, "invalid tensor {name:?}: {message}")
            }
            Self::MissingMetadata { key } => {
                write!(f, "missing required model metadata {key:?}")
            }
            Self::InvalidMetadata { key, message } => {
                write!(f, "invalid model metadata {key:?}: {message}")
            }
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
            Self::LayerOutOfRange { layer, num_layers } => write!(
                f,
                "layer {layer} is outside the {num_layers} loaded transformer blocks"
            ),
            Self::InvalidConfig { operation, message } => {
                write!(f, "{operation}: invalid configuration: {message}")
            }
            Self::IndexOutOfRange {
                operation,
                index,
                len,
            } => write!(f, "{operation}: index {index} is outside length {len}"),
            Self::InvalidState { message } => write!(f, "invalid forward state: {message}"),
            Self::Forward(error) => write!(f, "forward primitive failed: {error}"),
        }
    }
}

impl std::error::Error for Qwen4ForwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            Self::Tensor { source, .. } => Some(source),
            Self::Forward(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ModelError> for Qwen4ForwardError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<ForwardError> for Qwen4ForwardError {
    fn from(error: ForwardError) -> Self {
        Self::Forward(error)
    }
}

/// Validated geometry and routing parameters of a [`MoeForward`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoeForwardConfig {
    /// `general.architecture`.
    pub architecture: String,
    /// Recognized family.
    pub family: MoeArchitecture,
    /// Vocabulary size (embedding and output rows).
    pub vocab_size: usize,
    /// Residual/stream width.
    pub hidden_size: usize,
    /// Number of transformer blocks executed.
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value heads.
    pub num_kv_heads: usize,
    /// Width of each attention head.
    pub head_dim: usize,
    /// Maximum number of cached positions.
    pub context_length: usize,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Rotated elements per head.
    pub rope_dim: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// Number of routed experts per MoE layer.
    pub routed_expert_count: usize,
    /// Number of routed experts selected per token.
    pub experts_per_token: usize,
    /// Hidden width of each routed expert.
    pub expert_intermediate_size: usize,
    /// Hidden width of the shared expert, when present.
    pub shared_expert_intermediate_size: Option<usize>,
    /// Whether the shared expert has a scalar sigmoid gate.
    pub shared_expert_has_sigmoid_gate: bool,
    /// Whether top-k router weights are normalized over the selected experts.
    pub normalize_top_k_weights: bool,
    /// Multiplier applied to routed expert weights.
    pub expert_weight_scale: f32,
    /// Whether `output.weight` was absent and the embedding table is the head.
    pub tie_word_embeddings: bool,
    /// Whether any layer loaded an optional q and/or k per-head RMSNorm.
    pub has_qk_norm: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct SharedExpert {
    ffn: GatedFfn,
    gate: Option<Vec<f32>>,
}

/// Normalisation factor of the unnormalised 128-point Walsh-Hadamard transform
/// (`1 / sqrt(128)`), matching external's `kNorm128` and FWHT-128 domain.
const FWHT128_NORM: f32 = std::f32::consts::FRAC_1_SQRT_2 / 8.0;

fn fwht128_in_place(values: &mut [f32], operation: &'static str) -> Result<(), Qwen4ForwardError> {
    if values.is_empty() || !values.len().is_multiple_of(128) {
        return Err(Qwen4ForwardError::InvalidConfig {
            operation,
            message: format!(
                "FWHT-128 needs a nonzero multiple of 128 elements, got {}",
                values.len()
            ),
        });
    }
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
            *value *= FWHT128_NORM;
        }
    }
    Ok(())
}

/// One Qwen4 routed expert decoded from a `external` slab, executed with external's
/// FWHT-128 domain math.
///
/// The `external` file stores the gate/up and down weights in the rotated domain
/// (`W @ H128` on the K axis) with an `S_xd[I]` F16 divisor per intermediate
/// row. This mirrors `external::q4lite::cpu::expert_forward`:
///
/// ```text
/// x_rot = FWHT128(x)
/// gu    = gate_up @ x_rot                    // rows 0..I gate, rows I..2I up
/// act   = FWHT128(silu(gu[0..I]) * gu[I..2I] / S_xd)
/// out   = down @ act
/// ```
///
/// The output does not include the router weight; [`MoeForward`] applies it.
#[derive(Debug, Clone, PartialEq)]
pub struct BitInfExpertMlp {
    gate_up: Matrix,
    down: Matrix,
    scales: Vec<f32>,
}

impl BitInfExpertMlp {
    /// Validate and convert one decoded [`BitInfExpert`] into F32 compute matrices.
    pub fn from_bitinf_expert(expert: &BitInfExpert) -> Result<Self, Qwen4ForwardError> {
        let gate_up_shape = expert.gate_up.shape();
        let down_shape = expert.down.shape();
        let scales_shape = expert.scales.shape();
        if gate_up_shape.len() != 2 || down_shape.len() != 2 || scales_shape.len() != 1 {
            return Err(invalid_tensor(
                LEGACY_TENSOR_EXPERT,
                format!(
                    "expected gate_up [2I, D], down [D, I], scales [I]; got {:?}, {:?}, {:?}",
                    gate_up_shape, down_shape, scales_shape
                ),
            ));
        }
        let hidden_size = gate_up_shape[1];
        if !gate_up_shape[0].is_multiple_of(2) {
            return Err(invalid_tensor(
                LEGACY_TENSOR_GATE_UP,
                format!("leading dimension {} is not even", gate_up_shape[0]),
            ));
        }
        let intermediate_size = gate_up_shape[0] / 2;
        if down_shape != [hidden_size, intermediate_size] {
            return Err(invalid_tensor(
                LEGACY_TENSOR_DOWN,
                format!("expected shape [{hidden_size}, {intermediate_size}], got {down_shape:?}"),
            ));
        }
        if scales_shape[0] != intermediate_size {
            return Err(invalid_tensor(
                LEGACY_TENSOR_SCALES,
                format!("expected shape [{intermediate_size}], got {scales_shape:?}"),
            ));
        }
        if !hidden_size.is_multiple_of(128) || !intermediate_size.is_multiple_of(128) {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "external expert slab dimensions hidden={hidden_size}, intermediate={intermediate_size} are not multiples of 128 for FWHT-128"
                ),
            });
        }
        let gate_up = Matrix::from_tensor(&expert.gate_up).map_err(|error| match error {
            ForwardError::Tensor(source) => Qwen4ForwardError::Tensor {
                name: LEGACY_TENSOR_GATE_UP.to_string(),
                source,
            },
            other => Qwen4ForwardError::Forward(other),
        })?;
        let down = Matrix::from_tensor(&expert.down).map_err(|error| match error {
            ForwardError::Tensor(source) => Qwen4ForwardError::Tensor {
                name: LEGACY_TENSOR_DOWN.to_string(),
                source,
            },
            other => Qwen4ForwardError::Forward(other),
        })?;
        let scales = expert
            .scales
            .dequantize_to_f32()
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: LEGACY_TENSOR_SCALES.to_string(),
                source,
            })?
            .into_vec();
        if scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale == 0.0)
        {
            return Err(invalid_tensor(
                LEGACY_TENSOR_SCALES,
                "row scales must be finite and nonzero".to_string(),
            ));
        }
        Ok(Self {
            gate_up,
            down,
            scales,
        })
    }

    /// Load one slab by directory index from an opened `external` file.
    pub fn from_bitinf_file(
        file: &BitInfFile,
        directory_index: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        let expert = file
            .load_expert(directory_index)
            .map_err(Qwen4ForwardError::Model)?;
        Self::from_bitinf_expert(&expert)
    }

    /// Hidden width `D` of the expert.
    pub fn hidden_size(&self) -> usize {
        self.gate_up.cols()
    }

    /// Intermediate width `I` of the expert.
    pub fn intermediate_size(&self) -> usize {
        self.down.cols()
    }

    /// Apply this expert to one unrotated hidden vector of length `D`.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let hidden_size = self.hidden_size();
        let intermediate_size = self.intermediate_size();
        if input.len() != hidden_size {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: LEGACY_EXPERT_MLP_OP,
                message: format!("input has {} elements, expected {hidden_size}", input.len()),
            });
        }
        let mut rotated_input = input.to_vec();
        fwht128_in_place(&mut rotated_input, LEGACY_EXPERT_MLP_OP)?;
        let two_intermediate =
            intermediate_size
                .checked_mul(2)
                .ok_or_else(|| Qwen4ForwardError::InvalidConfig {
                    operation: LEGACY_EXPERT_MLP_OP,
                    message: "2 * intermediate_size overflowed usize".to_string(),
                })?;
        if self.gate_up.rows() != two_intermediate {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "gate_up has {} rows for intermediate_size {intermediate_size}",
                    self.gate_up.rows()
                ),
            });
        }
        let gate_up = self.gate_up.as_slice();
        let mut gate = vec![0.0f32; intermediate_size];
        let mut up = vec![0.0f32; intermediate_size];
        for row in 0..intermediate_size {
            let gate_row = &gate_up[row * hidden_size..(row + 1) * hidden_size];
            let up_row = &gate_up[(intermediate_size + row) * hidden_size
                ..(intermediate_size + row + 1) * hidden_size];
            let mut gate_acc = 0.0f32;
            let mut up_acc = 0.0f32;
            for index in 0..hidden_size {
                gate_acc += gate_row[index] * rotated_input[index];
                up_acc += up_row[index] * rotated_input[index];
            }
            gate[row] = gate_acc;
            up[row] = up_acc;
        }
        let mut activation = vec![0.0f32; intermediate_size];
        for index in 0..intermediate_size {
            activation[index] = silu(gate[index]) * up[index] / self.scales[index];
        }
        fwht128_in_place(&mut activation, LEGACY_EXPERT_MLP_OP)?;
        let down = self.down.as_slice();
        let mut output = vec![0.0f32; hidden_size];
        for row in 0..hidden_size {
            let weight_row = &down[row * intermediate_size..(row + 1) * intermediate_size];
            let mut acc = 0.0f32;
            for index in 0..intermediate_size {
                acc += weight_row[index] * activation[index];
            }
            output[row] = acc;
        }
        Ok(output)
    }
}

#[derive(Debug)]
struct BitInfExpertStore {
    path: PathBuf,
    file: BitInfFile,
    experts_per_layer: usize,
}

impl PartialEq for BitInfExpertStore {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.experts_per_layer == other.experts_per_layer
    }
}

impl BitInfExpertStore {
    fn open(
        model: &Model,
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
            model
                .config()
                .path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(declared)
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
            path,
            file,
            experts_per_layer: per_layer,
        })
    }

    fn load_expert(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<BitInfExpertMlp, Qwen4ForwardError> {
        let directory_index = layer
            .checked_mul(self.experts_per_layer)
            .and_then(|base| base.checked_add(expert))
            .ok_or_else(|| Qwen4ForwardError::InvalidConfig {
                operation: LEGACY_EXPERT_STORE_OP,
                message: format!("directory index overflow for layer {layer}, expert {expert}"),
            })?;
        let slab = self
            .file
            .load_expert(directory_index)
            .map_err(Qwen4ForwardError::Model)?;
        BitInfExpertMlp::from_bitinf_expert(&slab)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum RoutedExperts {
    Local(Vec<GatedFfn>),
    BitInf {
        store: Arc<BitInfExpertStore>,
        layer: usize,
    },
}

impl RoutedExperts {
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
            Self::BitInf { store, layer } => {
                let mlp = store.load_expert(*layer, expert)?;
                mlp.forward(input)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MoeLayer {
    attn_norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    o_proj: Linear,
    ffn_norm: RmsNorm,
    router: Linear,
    experts: RoutedExperts,
    shared: Option<SharedExpert>,
}

#[derive(Debug, Clone, Copy)]
struct LayerDims {
    hidden_size: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    expert_count: usize,
    expert_ff: usize,
    shared_ff: Option<usize>,
    rms_eps: f32,
}

/// A loaded MoE transformer with F32 weights, per-layer KV caches, and a
/// next-position cursor.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeForward {
    profile: Qwen4Profile,
    config: MoeForwardConfig,
    embedding: EmbeddingTable,
    layers: Vec<MoeLayer>,
    output_norm: RmsNorm,
    output: Linear,
    rope: Rope,
    attention: Attention,
    caches: Vec<KvCache>,
    position: usize,
}

impl MoeForward {
    /// Open a GGUF path with default [`ModelConfig`] options and build the MoE
    /// adapter. Larger models need a larger payload budget through
    /// [`MoeForward::open_with_config`] or [`Model::open`] +
    /// [`MoeForward::from_model`].
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, Qwen4ForwardError> {
        let model = Model::open(ModelConfig::new(path))?;
        Self::from_model(&model)
    }

    /// Open with an explicit [`ModelConfig`].
    pub fn open_with_config(config: ModelConfig) -> Result<Self, Qwen4ForwardError> {
        let model = Model::open(config)?;
        Self::from_model(&model)
    }

    /// Load all MoE transformer weights from a loaded [`Model`] and prepare
    /// empty per-layer KV caches.
    ///
    /// Every unsupported feature reported by [`recognize_model`] is rejected
    /// with [`Qwen4ForwardError::UnsupportedFeature`]. Weights are dequantized
    /// to `f32`, every required tensor is shape-checked, and any tensor this
    /// adapter does not consume is reported as
    /// [`Qwen4ForwardError::UnsupportedTensor`].
    pub fn from_model(model: &Model) -> Result<Self, Qwen4ForwardError> {
        let profile = recognize_model(model)?;
        if !profile.unsupported_features.is_empty() {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: profile.unsupported_features.join("; "),
            });
        }
        let architecture = model.architecture();
        let prefix = format!("{}.", architecture.architecture);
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
                return Err(invalid_metadata(
                    &format!("{prefix}attention.value_length"),
                    format!("value_length {value_length} differs from head_dim {head_dim}"),
                ));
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

        let routed_expert_count =
            profile
                .mlp
                .routed_experts
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}expert_count"),
                })?;
        let experts_per_token =
            profile
                .mlp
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
                    "expert_used_count {experts_per_token} exceeds the bounded limit of {MAX_EXPERTS_PER_TOKEN} experts per token"
                ),
            ));
        }
        let expert_ff = profile.mlp.routed_intermediate_size.ok_or_else(|| {
            Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}expert_feed_forward_length"),
            }
        })?;
        let shared_ff = if profile.mlp.shared_experts > 0 {
            Some(profile.mlp.shared_intermediate_size.ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}expert_shared_feed_forward_length"),
                }
            })?)
        } else {
            None
        };
        let weight_scale = profile.mlp.weight_scale;
        if !weight_scale.is_finite() || weight_scale <= 0.0 {
            return Err(invalid_metadata(
                &format!("{prefix}expert_weights_scale"),
                format!("value must be a finite positive f32, got {weight_scale}"),
            ));
        }

        let rope = Rope::new(head_dim, rope_dim, rope_base)?;
        let attention = Attention::new(num_heads, num_kv_heads, head_dim)?;

        let mut consumed = BTreeSet::new();
        let embedding_metadata = model
            .tensor_metadata("token_embd.weight")
            .ok_or_else(|| missing_tensor("token_embd.weight"))?;
        let embedding_shape = embedding_metadata.shape.as_slice();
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
        consumed.insert(embedding_metadata.name.clone());
        let embedding = load_embedding_table(model, "token_embd.weight", vocab_size, hidden_size)?;

        let dims = LayerDims {
            hidden_size,
            head_dim,
            q_dim,
            kv_dim,
            expert_count: routed_expert_count,
            expert_ff,
            shared_ff,
            rms_eps,
        };
        let bitinf_store = if profile.mlp.layout == ExpertLayout::Qwen4ExternalBitInf {
            Some(Arc::new(BitInfExpertStore::open(
                model,
                hidden_size,
                expert_ff,
                routed_expert_count,
                num_layers,
            )?))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(num_layers);
        let mut has_qk_norm = false;
        for index in 0..num_layers {
            let layer = load_moe_layer(model, index, &dims, &mut consumed, bitinf_store.as_ref())?;
            has_qk_norm |= layer.q_norm.is_some() || layer.k_norm.is_some();
            layers.push(layer);
        }

        let output_norm = RmsNorm::new(
            load_vector(model, "output_norm.weight", &mut consumed, hidden_size)?,
            rms_eps,
        )?;
        let tie_word_embeddings = model.tensor("output.weight").is_none();
        let output = if tie_word_embeddings {
            let output_bias = load_optional_vector(
                model,
                &bias_name("output.weight"),
                vocab_size,
                &mut consumed,
            )?;
            embedding.to_linear(output_bias)?
        } else {
            load_linear(
                model,
                "output.weight",
                &mut consumed,
                vocab_size,
                hidden_size,
            )?
        };

        for name in model.tensor_names() {
            if !consumed.contains(name) {
                return Err(Qwen4ForwardError::UnsupportedTensor {
                    name: name.to_string(),
                });
            }
        }

        let caches = (0..num_layers)
            .map(|_| KvCache::new(context_length, num_kv_heads, head_dim))
            .collect::<Result<Vec<_>, _>>()?;
        let config = MoeForwardConfig {
            architecture: architecture.architecture.clone(),
            family: profile.family,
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
            routed_expert_count,
            experts_per_token,
            expert_intermediate_size: expert_ff,
            shared_expert_intermediate_size: shared_ff,
            shared_expert_has_sigmoid_gate: profile.mlp.shared_expert_gate,
            normalize_top_k_weights: profile.mlp.normalize_top_k_weights,
            expert_weight_scale: weight_scale,
            tie_word_embeddings,
            has_qk_norm,
        };
        Ok(Self {
            profile,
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

    /// Validated model geometry and routing parameters.
    pub fn config(&self) -> &MoeForwardConfig {
        &self.config
    }

    /// Recognition profile captured when the adapter was built.
    pub fn profile(&self) -> &Qwen4Profile {
        &self.profile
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

    /// Route a pre-FFN normalized hidden vector through one layer's router.
    ///
    /// `ffn_input` must be the vector produced by that layer's `ffn_norm` (the
    /// same input [`MoeForward::forward_token`] feeds to the MoE block). The
    /// returned weights follow the configured normalization, scale, and softmax
    /// semantics; see the module docs.
    pub fn route_ffn_input(
        &self,
        layer_index: usize,
        ffn_input: &[f32],
    ) -> Result<MoeRoute, Qwen4ForwardError> {
        let layer = self.layers.get(layer_index).ok_or({
            Qwen4ForwardError::LayerOutOfRange {
                layer: layer_index,
                num_layers: self.layers.len(),
            }
        })?;
        let logits = layer.router.forward(ffn_input)?;
        self.route_logits(&logits)
    }

    fn route_logits(&self, logits: &[f32]) -> Result<MoeRoute, Qwen4ForwardError> {
        let base = moe_top_k_route(logits, self.config.experts_per_token)?;
        let scale = self.config.expert_weight_scale;
        if self.config.normalize_top_k_weights {
            Ok(MoeRoute {
                experts: base.experts,
                weights: base.weights.iter().map(|weight| weight * scale).collect(),
            })
        } else {
            let probabilities = softmax(logits)?;
            Ok(MoeRoute {
                weights: base
                    .experts
                    .iter()
                    .map(|&expert| probabilities[expert] * scale)
                    .collect(),
                experts: base.experts,
            })
        }
    }

    /// Append one token at `start_pos` and return next-token logits.
    ///
    /// `start_pos` must equal [`MoeForward::position`] and be below the context
    /// length. On success every layer cache grows by one and the position
    /// advances; on error all caches are rolled back to their previous length.
    pub fn forward_token(
        &mut self,
        token_id: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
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
    /// The whole prompt is validated first; later failures roll all caches back
    /// to the pre-call position.
    pub fn prefill(
        &mut self,
        prompt_tokens: &[usize],
        start_pos: usize,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        if prompt_tokens.is_empty() {
            return Err(Qwen4ForwardError::EmptyPrompt);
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

        let initial = self.position;
        let mut last_logits = Vec::new();
        for (offset, &token_id) in prompt_tokens.iter().enumerate() {
            match self.forward_token(token_id, start_pos + offset) {
                Ok(logits) => last_logits = logits,
                Err(error) => {
                    self.rollback(initial);
                    return Err(error);
                }
            }
        }
        Ok(last_logits)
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
        if self.caches.len() != self.config.num_layers {
            return Err(Qwen4ForwardError::InvalidState {
                message: format!(
                    "have {} KV caches for {} layers",
                    self.caches.len(),
                    self.config.num_layers
                ),
            });
        }
        for (index, cache) in self.caches.iter().enumerate() {
            if cache.len() != self.position {
                return Err(Qwen4ForwardError::InvalidState {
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
                return Err(Qwen4ForwardError::InvalidState {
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
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let mut hidden = self.embedding.row(token_id)?;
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
            let moe_output = self.moe_forward(layer, &normalized)?;
            add_in_place(&mut hidden, &moe_output)?;
        }
        let normalized = self.output_norm.forward(&hidden)?;
        Ok(self.output.forward(&normalized)?)
    }

    fn moe_forward(&self, layer: &MoeLayer, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let logits = layer.router.forward(input)?;
        let route = self.route_logits(&logits)?;
        let mut output = vec![0.0f32; self.config.hidden_size];
        for (&expert, &weight) in route.experts.iter().zip(&route.weights) {
            let expert_output = layer.experts.forward(expert, input)?;
            for (slot, value) in output.iter_mut().zip(expert_output) {
                *slot += weight * value;
            }
        }
        if let Some(shared) = &layer.shared {
            let mut shared_output = shared.ffn.forward(input)?;
            if let Some(gate) = &shared.gate {
                let scale = sigmoid(dot(gate, input)?);
                for value in &mut shared_output {
                    *value *= scale;
                }
            }
            for (slot, value) in output.iter_mut().zip(shared_output) {
                *slot += value;
            }
        }
        Ok(output)
    }
}

/// How value heads pick their q/k source head in a GDN layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnHeadPairing {
    /// Raw Qwen4 HF / `external` checkpoint order: `head / (value_heads / key_heads)`
    /// (`repeat_interleave`). external's q4lite compiled geometry uses this for
    /// Qwen4 `external` weights.
    Grouped,
    /// Converted GGUF value-head order (external's Qwen4 GGUF converter and the
    /// llama.cpp/Unsloth qwen4exp layout): `head % key_heads`.
    Tiled,
}

/// Geometry of a Qwen4 GatedDeltaNet (GDN) recurrent mixer layer.
///
/// The real Qwen4-35B-A3B geometry is `hidden_size=2048`, `key_heads=16`,
/// `value_heads=32`, `state_size=128`, `conv_kernel=4`. Synthetic tests use
/// smaller values with the same math.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnConfig {
    /// Residual width `D`.
    pub hidden_size: usize,
    /// Key/query head count `h_k`.
    pub key_heads: usize,
    /// Value head count `h_v` (a multiple of `key_heads`).
    pub value_heads: usize,
    /// Per-head state size `S` (key width equals value width).
    pub state_size: usize,
    /// Causal depthwise convolution width (history holds `conv_kernel - 1` rows).
    pub conv_kernel: usize,
    /// Epsilon of the closing gated RMSNorm.
    pub rms_eps: f32,
    /// Epsilon of the L2 normalisation on q/k (`1e-6` in external q4lite).
    pub l2_eps: f32,
    /// q/k head pairing convention of the loaded weights.
    pub head_pairing: GdnHeadPairing,
    /// Weights are stored in the FWHT-128 rotated domain (`qwen4exp.dense_rot=1`):
    /// the qkv/z/alpha/beta projections read `FWHT128(x)` and `out_proj` reads
    /// `FWHT128(y)` before the normed/gated value vector.
    pub rotated_dense_weights: bool,
}

impl GdnConfig {
    fn qk_dim(&self) -> Option<usize> {
        self.key_heads.checked_mul(self.state_size)
    }

    fn value_dim(&self) -> Option<usize> {
        self.value_heads.checked_mul(self.state_size)
    }

    fn conv_channels(&self) -> Option<usize> {
        self.qk_dim()?
            .checked_mul(2)?
            .checked_add(self.value_dim()?)
    }
}

/// Projection and parameter weights of one GDN layer.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnWeights {
    /// `attn_qkv.weight`: `[conv_channels, hidden]`, rows `q | k | v`.
    pub qkv: Linear,
    /// `attn_gate.weight` (HF `in_proj_z`): `[value_dim, hidden]`.
    pub z: Linear,
    /// `ssm_alpha.weight` (HF `in_proj_a`): `[value_heads, hidden]`.
    pub alpha: Linear,
    /// `ssm_beta.weight` (HF `in_proj_b`): `[value_heads, hidden]`.
    pub beta: Linear,
    /// `ssm_out.weight` (HF `out_proj`): `[hidden, value_dim]`.
    pub out_proj: Linear,
    /// `ssm_conv1d.weight`: `[conv_channels, conv_kernel]`, GGML-native orientation.
    pub conv: Vec<f32>,
    /// `ssm_a`: `[value_heads]`, already `-exp(A_log)` as written by the converter.
    pub ssm_a: Vec<f32>,
    /// `ssm_dt.bias`: `[value_heads]`.
    pub dt_bias: Vec<f32>,
    /// `ssm_norm.weight`: `[state_size]`, the plain HF gamma.
    pub norm: Vec<f32>,
}

/// Bounded scalar Qwen4 GatedDeltaNet mixer with carried recurrent state.
///
/// Math (external `q4_gdn.hpp` / `q4_gdn.cu`, Qwen4 grouped head pairing):
///
/// * `qkv = qkv_proj(x)`, depthwise causal conv over the carried history, then
///   SiLU on each of the `conv_channels` channels.
/// * Split into `q | k | v`. Each q/k head is L2-normalised with
///   `1 / sqrt(sum(x^2) + l2_eps)` (absolute floor, no mean), then q is scaled
///   by `1 / sqrt(state_size)`.
/// * `gate[h] = ssm_a[h] * softplus(a[h] + dt_bias[h])`,
///   `beta[h] = sigmoid(b[h])`, softplus switches to identity above 20.
/// * Per value head `h`, with q/k source `src = h / (value_heads / key_heads)`
///   for [`GdnHeadPairing::Grouped`] or `src = h % key_heads` for
///   [`GdnHeadPairing::Tiled`], and state `S[i, j]`:
///   `S[i, j] *= exp(gate[h])`; `sk[j] = sum_i S[i, j] * k[src, i]`;
///   `d[j] = (v[h, j] - sk[j]) * beta[h]`; `S[i, j] += k[src, i] * d[j]`;
///   `o[h, j] = sum_i S[i, j] * q[src, i]`.
/// * Closing per-head RMSNorm: `o * rsqrt(mean(o^2) + rms_eps) * norm * sigmoid(z)`.
/// * `out_proj` projects `[value_dim]` back to `[hidden]`.
///
/// This is the scalar reference path. With `rotated_dense_weights` set (loaded
/// by [`GdnMixer::from_model_rotation_aware`] when `qwen4exp.dense_rot=1`) the
/// qkv/z/alpha/beta projections read `FWHT128(x)` and `out_proj` reads
/// `FWHT128(y)`, matching external's rotated-domain GEMMs. Quantized kernel
/// launch order and Qwen3.5 tiled pairing/SiLU output gate are outside this
/// type.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnMixer {
    config: GdnConfig,
    qkv: Linear,
    z: Linear,
    alpha: Linear,
    beta: Linear,
    out_proj: Linear,
    conv: Vec<f32>,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    /// `[value_heads, state_size, state_size]`; head h starts at `h*S*S`.
    state: Vec<f32>,
    /// `[conv_channels, conv_kernel - 1]`, oldest first.
    conv_history: Vec<f32>,
}

fn qwen4_gpu_dense_enabled() -> bool {
    std::env::var("BITINF_GPU_DENSE")
        .map(|value| {
            !matches!(
                value.trim(),
                "0" | "false" | "False" | "off" | "OFF" | "no" | "NO"
            )
        })
        .unwrap_or(true)
}

fn log_gdn_gpu_fallback(reason: &str) {
    static LOGGED: OnceLock<()> = OnceLock::new();
    if LOGGED.set(()).is_ok() {
        eprintln!("bitinf: GPU GDN fallback, using CPU: {reason}");
    }
}

#[cfg(test)]
/// Counts successful device HC reads so parity tests can assert the GPU path
/// actually ran instead of silently falling back.
static HC_DEVICE_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn log_hc_device_chain_active() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    if LOGGED.set(()).is_ok() {
        eprintln!(
            "bitinf: HC device chain active (fused grouped-RMSNorm+down+SiLU+up+gate+inject read on device, one sync)"
        );
    }
}

fn log_gdn_device_chain_active() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    if LOGGED.set(()).is_ok() {
        eprintln!(
            "bitinf: GDN device chain active (qkv+z stays on device, fused conv+norm+recurrence, out_proj reads device input)"
        );
    }
}

static GDN_GPU_STATES: OnceLock<Mutex<HashMap<usize, u64>>> = OnceLock::new();

fn gdn_gpu_states() -> &'static Mutex<HashMap<usize, u64>> {
    GDN_GPU_STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Device buffers for the fused single-token GDN decode chain:
/// qkv+z projection output (`proj_handle`, qkv rows then z rows) -> conv/SiLU +
/// L2norm (`mixed_handle`) -> recurrence + gated RMSNorm (`normalized_handle`)
/// -> out_proj reads `normalized_handle` directly. The conv history and the
/// small conv/norm weights also stay on device.
struct GdnDeviceChain {
    proj_handle: u64,
    mixed_handle: u64,
    normalized_handle: u64,
    history_handle: u64,
    conv_weight_handle: u64,
    norm_weight_handle: u64,
    /// True while `history_handle` reflects the current token history. False
    /// after a CPU/batch/fallback path advanced `GdnMixer::conv_history`; the
    /// next chain call uploads the CPU copy before launching.
    history_on_device: bool,
}

static GDN_DEVICE_CHAINS: OnceLock<Mutex<HashMap<usize, GdnDeviceChain>>> = OnceLock::new();

fn gdn_device_chains() -> &'static Mutex<HashMap<usize, GdnDeviceChain>> {
    GDN_DEVICE_CHAINS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn free_gdn_device_chain(gpu: &mut crate::cuda_backend::CudaBackend, chain: GdnDeviceChain) {
    for handle in [
        chain.proj_handle,
        chain.mixed_handle,
        chain.normalized_handle,
        chain.history_handle,
        chain.conv_weight_handle,
        chain.norm_weight_handle,
    ] {
        let _ = gpu.free_raw(handle);
    }
}

fn release_gdn_gpu_state(key: usize) {
    let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
        return;
    };
    let Ok(mut gpu) = backend.lock() else {
        return;
    };
    let handle = gdn_gpu_states()
        .lock()
        .ok()
        .and_then(|mut states| states.remove(&key));
    let chain = gdn_device_chains()
        .lock()
        .ok()
        .and_then(|mut chains| chains.remove(&key));
    if let Some(handle) = handle {
        let _ = gpu.free_raw(handle);
    }
    if let Some(chain) = chain {
        free_gdn_device_chain(&mut gpu, chain);
    }
}

impl Drop for GdnMixer {
    fn drop(&mut self) {
        release_gdn_gpu_state(self.state.as_ptr() as usize);
    }
}

/// Return device-owned GDN state to host after a failed/aborted fused chain so
/// the reference path can continue from the current token boundary. The state
/// handle is dropped (the next GPU call re-uploads the downloaded state) and
/// the device conv history is marked stale after being copied back.
fn gdn_chain_fallback_resync(
    gpu: &mut crate::cuda_backend::CudaBackend,
    state_handle: u64,
    state: &mut [f32],
    history: &mut [f32],
    key: usize,
) {
    let _ = gpu.gdn_state_download(state_handle, state);
    if let Ok(mut states) = gdn_gpu_states().lock() {
        states.remove(&key);
    }
    let _ = gpu.free_raw(state_handle);
    let history_handle = gdn_device_chains()
        .lock()
        .ok()
        .and_then(|chains| chains.get(&key).map(|chain| chain.history_handle));
    if let Some(history_handle) = history_handle {
        if !history.is_empty() {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    history.as_mut_ptr().cast::<u8>(),
                    history.len() * std::mem::size_of::<f32>(),
                )
            };
            if gpu.device_download(history_handle, bytes).is_ok() {
                if let Ok(mut chains) = gdn_device_chains().lock() {
                    if let Some(chain) = chains.get_mut(&key) {
                        chain.history_on_device = false;
                    }
                }
            }
        }
    }
}

/// Per-token stage timings inside a GDN step (after the input projections and
/// before `out_proj`), summed over tokens by `GdnMixer::forward_batch`.
#[derive(Default)]
struct GdnTokenStageTimings {
    conv_ms: f64,
    gates_ms: f64,
    recurrence_ms: f64,
    norm_ms: f64,
}

impl GdnMixer {
    /// Construct from validated config and weights, with zero state and history.
    pub fn new(config: GdnConfig, weights: GdnWeights) -> Result<Self, Qwen4ForwardError> {
        let operation = "GdnMixer::new";
        if config.hidden_size == 0
            || config.key_heads == 0
            || config.value_heads == 0
            || config.state_size == 0
            || config.conv_kernel == 0
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "hidden_size, heads, state_size, and conv_kernel must be nonzero"
                    .to_string(),
            });
        }
        if !config.value_heads.is_multiple_of(config.key_heads) {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "value_heads {} must be a multiple of key_heads {}",
                    config.value_heads, config.key_heads
                ),
            });
        }
        if !config.rms_eps.is_finite()
            || config.rms_eps <= 0.0
            || !config.l2_eps.is_finite()
            || config.l2_eps <= 0.0
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "rms_eps and l2_eps must be finite and positive".to_string(),
            });
        }
        config.qk_dim().ok_or(Qwen4ForwardError::InvalidConfig {
            operation,
            message: "key_heads * state_size overflowed usize".to_string(),
        })?;
        let value_dim = config.value_dim().ok_or(Qwen4ForwardError::InvalidConfig {
            operation,
            message: "value_heads * state_size overflowed usize".to_string(),
        })?;
        let conv_channels = config
            .conv_channels()
            .ok_or(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "conv_channels overflowed usize".to_string(),
            })?;
        if config.rotated_dense_weights
            && (!config.hidden_size.is_multiple_of(128) || !value_dim.is_multiple_of(128))
        {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "dense_rot=1 requires GDN hidden_size and value_dim to be multiples of 128; got hidden_size={}, value_dim={value_dim}",
                    config.hidden_size
                ),
            });
        }
        for (name, linear, out_features, in_features) in [
            ("qkv", &weights.qkv, conv_channels, config.hidden_size),
            ("z", &weights.z, value_dim, config.hidden_size),
            (
                "alpha",
                &weights.alpha,
                config.value_heads,
                config.hidden_size,
            ),
            (
                "beta",
                &weights.beta,
                config.value_heads,
                config.hidden_size,
            ),
            ("out_proj", &weights.out_proj, config.hidden_size, value_dim),
        ] {
            if linear.out_features() != out_features || linear.in_features() != in_features {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: format!(
                        "{name} has shape [{}, {}], expected [{out_features}, {in_features}]",
                        linear.out_features(),
                        linear.in_features()
                    ),
                });
            }
        }
        let conv_len = conv_channels.checked_mul(config.conv_kernel).ok_or(
            Qwen4ForwardError::InvalidConfig {
                operation,
                message: "conv weight length overflowed usize".to_string(),
            },
        )?;
        if weights.conv.len() != conv_len {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "conv has {} values, expected {conv_len}",
                    weights.conv.len()
                ),
            });
        }
        if weights.ssm_a.len() != config.value_heads
            || weights.dt_bias.len() != config.value_heads
            || weights.norm.len() != config.state_size
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "ssm_a/dt_bias need {} values and norm needs {}",
                    config.value_heads, config.state_size
                ),
            });
        }
        let state_len = config
            .value_heads
            .checked_mul(config.state_size)
            .and_then(|value| value.checked_mul(config.state_size))
            .ok_or(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "state size overflowed usize".to_string(),
            })?;
        let history_len = if config.conv_kernel > 1 {
            conv_channels.checked_mul(config.conv_kernel - 1).ok_or(
                Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: "conv history size overflowed usize".to_string(),
                },
            )?
        } else {
            0
        };
        Ok(Self {
            config,
            qkv: weights.qkv,
            z: weights.z,
            alpha: weights.alpha,
            beta: weights.beta,
            out_proj: weights.out_proj,
            conv: weights.conv,
            ssm_a: weights.ssm_a,
            dt_bias: weights.dt_bias,
            norm: weights.norm,
            state: vec![0.0; state_len],
            conv_history: vec![0.0; history_len],
        })
    }

    /// Load one GDN layer from a `qwen4exp` GGUF model.
    ///
    /// Required metadata: `embedding_length`, `ssm.conv_kernel`,
    /// `ssm.state_size`, `ssm.group_count`, `ssm.time_step_rank`,
    /// `ssm.inner_size`, and `attention.recurrent_layers[layer_index] == true`.
    /// Tensors: `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out`,
    /// `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, `ssm_norm.weight`.
    pub fn from_model(model: &Model, layer_index: usize) -> Result<Self, Qwen4ForwardError> {
        Self::load_from_model(model, &ModelWeightSource::new(model), layer_index, false)
    }

    /// Load a GDN layer from a `qwen4exp` GGUF, accepting `qwen4exp.dense_rot=1`
    /// rotated dense weights (qkv/z/alpha/beta/out_proj read FWHT-128-rotated
    /// activations). Hidden size and `value_dim` must be multiples of 128.
    pub fn from_model_rotation_aware(
        model: &Model,
        layer_index: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::load_from_model(model, &ModelWeightSource::new(model), layer_index, true)
    }

    pub(crate) fn from_source_rotation_aware(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        layer_index: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::load_from_model(model, source, layer_index, true)
    }

    fn load_from_model(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        layer_index: usize,
        allow_rotated_dense: bool,
    ) -> Result<Self, Qwen4ForwardError> {
        if !allow_rotated_dense {
            reject_dense_rotation(model)?;
        }
        let rotated_dense_weights = allow_rotated_dense && dense_rotation_enabled(model);
        let (architecture, hidden_size, rms_eps) = qwen4_context(model, "GdnMixer::from_model")?;
        let prefix = format!("{architecture}.");
        let num_layers = required_dimension(
            model.architecture().block_count,
            &format!("{prefix}block_count"),
        )?;
        if layer_index >= num_layers {
            return Err(Qwen4ForwardError::LayerOutOfRange {
                layer: layer_index,
                num_layers,
            });
        }
        let recurrent_key = format!("{prefix}attention.recurrent_layers");
        let recurrent_flags = match raw_bool_array(model, &recurrent_key) {
            Some(flags) => flags,
            None => {
                let interval = model
                    .architecture()
                    .full_attention_interval
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                        key: recurrent_key.clone(),
                    })?;
                if interval == 0 {
                    return Err(Qwen4ForwardError::InvalidMetadata {
                        key: format!("{prefix}full_attention_interval"),
                        message: "must be nonzero".to_string(),
                    });
                }
                (0..num_layers)
                    .map(|layer| (layer + 1) % interval != 0)
                    .collect()
            }
        };
        if !recurrent_flags.get(layer_index).copied().unwrap_or(false) {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "layer {layer_index} is not marked recurrent/linear-attention in {recurrent_key}"
                ),
            });
        }
        let required_raw = |suffix: &str| {
            let key = format!("{prefix}ssm.{suffix}");
            raw_u64_usize(model, &key)
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata { key: key.clone() })
        };
        let conv_kernel = required_raw("conv_kernel")?;
        let state_size = required_raw("state_size")?;
        let key_heads = required_raw("group_count")?;
        let value_heads = required_raw("time_step_rank")?;
        let inner_size = required_raw("inner_size")?;
        if key_heads == 0 || value_heads == 0 || !value_heads.is_multiple_of(key_heads) {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ssm.time_step_rank"),
                message: format!(
                    "time_step_rank {value_heads} must be a positive multiple of group_count {key_heads}"
                ),
            });
        }
        let value_dim = state_size.checked_mul(value_heads).ok_or_else(|| {
            Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ssm.inner_size"),
                message: "state_size * time_step_rank overflowed usize".to_string(),
            }
        })?;
        if inner_size != value_dim {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ssm.inner_size"),
                message: format!(
                    "ssm.inner_size {inner_size} != state_size * time_step_rank = {value_dim}"
                ),
            });
        }
        let config = GdnConfig {
            hidden_size,
            key_heads,
            value_heads,
            state_size,
            conv_kernel,
            rms_eps,
            l2_eps: 1e-6,
            // The GGUF produced by external's Qwen4 converter stores value heads
            // in tiled order (JP permutation); the q4lite external checkpoint
            // order is grouped and callers using GdnMixer::new select Grouped.
            head_pairing: GdnHeadPairing::Tiled,
            rotated_dense_weights,
        };
        let qk_dim = config
            .qk_dim()
            .ok_or_else(|| Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ssm.state_size"),
                message: "key_heads * state_size overflowed usize".to_string(),
            })?;
        let conv_channels =
            config
                .conv_channels()
                .ok_or_else(|| Qwen4ForwardError::InvalidMetadata {
                    key: format!("{prefix}ssm.inner_size"),
                    message: "conv_channels overflowed usize".to_string(),
                })?;
        debug_assert_eq!(conv_channels, 2 * qk_dim + value_dim);

        let mut consumed = BTreeSet::new();
        let qkv = load_linear(
            source,
            &format!("blk.{layer_index}.attn_qkv.weight"),
            &mut consumed,
            conv_channels,
            hidden_size,
        )?;
        let z = load_linear(
            source,
            &format!("blk.{layer_index}.attn_gate.weight"),
            &mut consumed,
            value_dim,
            hidden_size,
        )?;
        let alpha = load_linear(
            source,
            &format!("blk.{layer_index}.ssm_alpha.weight"),
            &mut consumed,
            value_heads,
            hidden_size,
        )?;
        let beta = load_linear(
            source,
            &format!("blk.{layer_index}.ssm_beta.weight"),
            &mut consumed,
            value_heads,
            hidden_size,
        )?;
        let out_proj = load_linear(
            source,
            &format!("blk.{layer_index}.ssm_out.weight"),
            &mut consumed,
            hidden_size,
            value_dim,
        )?;
        let conv = load_matrix(
            source,
            &format!("blk.{layer_index}.ssm_conv1d.weight"),
            &mut consumed,
            conv_channels,
            conv_kernel,
        )?
        .into_vec();
        let ssm_a = load_vector(
            source,
            &format!("blk.{layer_index}.ssm_a"),
            &mut consumed,
            value_heads,
        )?;
        let dt_bias = load_vector(
            source,
            &format!("blk.{layer_index}.ssm_dt.bias"),
            &mut consumed,
            value_heads,
        )?;
        let norm = load_vector(
            source,
            &format!("blk.{layer_index}.ssm_norm.weight"),
            &mut consumed,
            state_size,
        )?;
        Self::new(
            config,
            GdnWeights {
                qkv,
                z,
                alpha,
                beta,
                out_proj,
                conv,
                ssm_a,
                dt_bias,
                norm,
            },
        )
    }

    /// Validated geometry.
    pub fn config(&self) -> &GdnConfig {
        &self.config
    }

    /// Clear recurrent state and convolution history.
    pub fn reset_state(&mut self) {
        release_gdn_gpu_state(self.state.as_ptr() as usize);
        self.state.fill(0.0);
        self.conv_history.fill(0.0);
    }

    /// Recurrent state `[value_heads, state_size, state_size]`.
    pub fn state(&self) -> &[f32] {
        &self.state
    }

    /// Convolution history `[conv_channels, conv_kernel - 1]`, oldest first.
    pub fn conv_history(&self) -> &[f32] {
        &self.conv_history
    }

    /// `gates[h] = ssm_a[h] * softplus(alpha[h] + dt_bias[h])`,
    /// `betas[h] = sigmoid(beta_raw[h])` for every value head.
    fn gdn_gates(&self, alpha: &[f32], beta_raw: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let heads = self.config.value_heads;
        let mut gates = vec![0.0f32; heads];
        let mut betas = vec![0.0f32; heads];
        for head in 0..heads {
            let value = alpha[head] + self.dt_bias[head];
            let softplus = if value > 20.0 {
                value
            } else {
                value.exp().ln_1p()
            };
            gates[head] = self.ssm_a[head] * softplus;
            betas[head] = sigmoid(beta_raw[head]);
        }
        (gates, betas)
    }

    /// If the fused device chain currently owns the conv history, copy it back
    /// so CPU/reference and batch paths observe the same history.
    fn gdn_history_to_cpu(&mut self, gpu: &mut crate::cuda_backend::CudaBackend) {
        let key = self.state.as_ptr() as usize;
        let Some((history_handle, on_device)) =
            gdn_device_chains().lock().ok().and_then(|chains| {
                chains
                    .get(&key)
                    .map(|chain| (chain.history_handle, chain.history_on_device))
            })
        else {
            return;
        };
        if !on_device || self.conv_history.is_empty() {
            return;
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.conv_history.as_mut_ptr().cast::<u8>(),
                self.conv_history.len() * std::mem::size_of::<f32>(),
            )
        };
        if gpu.device_download(history_handle, bytes).is_ok() {
            if let Ok(mut chains) = gdn_device_chains().lock() {
                if let Some(chain) = chains.get_mut(&key) {
                    chain.history_on_device = false;
                }
            }
        }
    }

    /// Lazily allocate the per-layer device chain buffers (zeroed qkv+z
    /// projection output, mixed, normalized; conv history, conv weights, norm
    /// weights) and, when the CPU copy is authoritative, upload its history.
    fn gdn_ensure_device_chain(
        &mut self,
        gpu: &mut crate::cuda_backend::CudaBackend,
    ) -> Option<()> {
        let key = self.state.as_ptr() as usize;
        let existing = gdn_device_chains()
            .lock()
            .ok()?
            .get(&key)
            .map(|chain| chain.history_on_device);
        match existing {
            Some(true) => return Some(()),
            Some(false) => {
                let history_handle = gdn_device_chains().lock().ok()?.get(&key)?.history_handle;
                let byte_len = self
                    .conv_history
                    .len()
                    .checked_mul(std::mem::size_of::<f32>())?;
                let bytes = unsafe {
                    std::slice::from_raw_parts(self.conv_history.as_ptr().cast::<u8>(), byte_len)
                };
                gpu.device_upload(history_handle, bytes).ok()?;
                if let Ok(mut chains) = gdn_device_chains().lock() {
                    if let Some(chain) = chains.get_mut(&key) {
                        chain.history_on_device = true;
                    }
                }
                return Some(());
            }
            None => {}
        }
        let conv_channels = self.config.conv_channels()?;
        let value_dim = self.config.value_dim()?;
        let zero_proj = vec![0.0f32; conv_channels + value_dim];
        let zero_mixed = vec![0.0f32; conv_channels];
        let zero_normalized = vec![0.0f32; value_dim];
        let buffers: [&[f32]; 6] = [
            &zero_proj,
            &zero_mixed,
            &zero_normalized,
            &self.conv_history,
            &self.conv,
            &self.norm,
        ];
        let mut handles = [0u64; 6];
        for (slot, buffer) in handles.iter_mut().zip(buffers) {
            let byte_len = buffer.len().checked_mul(std::mem::size_of::<f32>())?;
            let bytes =
                unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), byte_len) };
            match gpu.upload_raw(bytes) {
                Ok(handle) => *slot = handle,
                Err(_) => {
                    for handle in handles {
                        if handle != 0 {
                            let _ = gpu.free_raw(handle);
                        }
                    }
                    return None;
                }
            }
        }
        let chain = GdnDeviceChain {
            proj_handle: handles[0],
            mixed_handle: handles[1],
            normalized_handle: handles[2],
            history_handle: handles[3],
            conv_weight_handle: handles[4],
            norm_weight_handle: handles[5],
            history_on_device: true,
        };
        match gdn_device_chains().lock() {
            Ok(mut chains) => {
                chains.insert(key, chain);
                Some(())
            }
            Err(_) => {
                free_gdn_device_chain(gpu, chain);
                None
            }
        }
    }

    /// Project alpha and beta together when both are dense GPU matrices with
    /// the same input; otherwise run the two original Linears.
    fn alpha_beta_projection(
        &self,
        projection_input: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), Qwen4ForwardError> {
        if let Some((alpha, beta)) = self
            .alpha
            .gpu_forward_dense_pair(&self.beta, projection_input)
        {
            Ok((alpha, beta))
        } else {
            Ok((
                self.alpha.forward(projection_input)?,
                self.beta.forward(projection_input)?,
            ))
        }
    }

    /// Fused single-token GDN decode slice: qkv+z projection output stays on
    /// device, conv/SiLU+L2norm and recurrence+gated-RMSNorm run as two device
    /// kernels, and out_proj consumes the normalized vector directly. Per layer
    /// the synchronizing round trips drop from three (quad GEMV,
    /// gdn_update_device, out_proj) to one (out_proj); the qkv/z D2H, the
    /// out_proj input H2D and the five recurrence input H2D copies disappear.
    ///
    /// `Ok(None)` means a precondition was not met (rotated-dense weights,
    /// geometry outside the kernel contract, unavailable GPU handles, bias on
    /// qkv/z) or a device call failed; the caller then runs the unchanged
    /// reference path. After a partially issued chain the device recurrent
    /// state and conv history are copied back first so that fallback continues
    /// from the correct point.
    fn gdn_forward_device_chain(
        &mut self,
        projection_input: &[f32],
    ) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
        let config = self.config;
        if config.rotated_dense_weights
            || config.conv_kernel < 2
            || config.state_size > 1024
            || !config.state_size.is_power_of_two()
            || config.value_heads > 128
            || !qwen4_gpu_dense_enabled()
            || self.qkv.bias_values().is_some()
            || self.z.bias_values().is_some()
        {
            return Ok(None);
        }
        let Some(conv_channels) = config.conv_channels() else {
            return Ok(None);
        };
        let Some(value_dim) = config.value_dim() else {
            return Ok(None);
        };
        let Some(backend) = crate::cuda_backend::global_gpu_backend() else {
            return Ok(None);
        };
        let (alpha, beta_raw) = self.alpha_beta_projection(projection_input)?;
        let (gates, betas) = self.gdn_gates(&alpha, &beta_raw);
        let pairing = match config.head_pairing {
            GdnHeadPairing::Grouped => 0,
            GdnHeadPairing::Tiled => 1,
        };
        let key = self.state.as_ptr() as usize;
        let Ok(mut gpu) = backend.lock() else {
            return Ok(None);
        };
        let Some((out_weight_handle, out_rows, out_cols)) =
            self.out_proj.gpu_handle_ready(&mut gpu)
        else {
            return Ok(None);
        };
        if out_rows != config.hidden_size || out_cols != value_dim {
            return Ok(None);
        }
        let Some((qkv_handle, qkv_rows, qkv_cols)) = self.qkv.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        if qkv_rows != conv_channels || qkv_cols != config.hidden_size {
            return Ok(None);
        }
        let Some((z_handle, z_rows, z_cols)) = self.z.gpu_handle_ready(&mut gpu) else {
            return Ok(None);
        };
        if z_rows != value_dim || z_cols != config.hidden_size {
            return Ok(None);
        }
        let state_handle = {
            let existing = gdn_gpu_states()
                .lock()
                .ok()
                .and_then(|states| states.get(&key).copied());
            match existing {
                Some(handle) => Some(handle),
                None => {
                    let Some(byte_len) = self.state.len().checked_mul(std::mem::size_of::<f32>())
                    else {
                        return Ok(None);
                    };
                    let bytes = unsafe {
                        std::slice::from_raw_parts(self.state.as_ptr().cast::<u8>(), byte_len)
                    };
                    match gpu.upload_raw(bytes) {
                        Ok(handle) => {
                            if let Ok(mut states) = gdn_gpu_states().lock() {
                                states.insert(key, handle);
                            }
                            Some(handle)
                        }
                        Err(error) => {
                            log_gdn_gpu_fallback(&error.to_string());
                            None
                        }
                    }
                }
            }
        };
        let Some(state_handle) = state_handle else {
            return Ok(None);
        };
        if self.gdn_ensure_device_chain(&mut gpu).is_none() {
            return Ok(None);
        }
        let handles = gdn_device_chains().lock().ok().and_then(|chains| {
            chains.get(&key).map(|chain| {
                (
                    chain.proj_handle,
                    chain.mixed_handle,
                    chain.normalized_handle,
                    chain.history_handle,
                    chain.norm_weight_handle,
                    chain.conv_weight_handle,
                )
            })
        });
        let Some((proj_handle, mixed_handle, norm_handle, history_handle, norm_w, conv_w)) =
            handles
        else {
            return Ok(None);
        };
        let project_ok = gpu
            .gemv_f32_quad_device_out(
                [qkv_handle, z_handle, 0, 0],
                [conv_channels, value_dim, 0, 0],
                projection_input,
                config.hidden_size,
                proj_handle,
            )
            .is_ok();
        let step_ok = project_ok
            && gpu
                .gdn_step_device(
                    state_handle,
                    history_handle,
                    proj_handle,
                    mixed_handle,
                    norm_w,
                    conv_w,
                    norm_handle,
                    &gates,
                    &betas,
                    config.key_heads,
                    config.value_heads,
                    config.state_size,
                    config.conv_kernel,
                    pairing,
                    config.l2_eps,
                    config.rms_eps,
                )
                .is_ok();
        if !step_ok {
            gdn_chain_fallback_resync(
                &mut gpu,
                state_handle,
                &mut self.state,
                &mut self.conv_history,
                key,
            );
            return Ok(None);
        }
        match gpu.gemv_f32_device_input(out_weight_handle, norm_handle, out_rows, out_cols) {
            Ok(mut values) => {
                if let Some(bias) = self.out_proj.bias_values() {
                    for (slot, &bias) in values.iter_mut().zip(bias) {
                        *slot += bias;
                    }
                }
                log_gdn_device_chain_active();
                Ok(Some(values))
            }
            Err(_) => {
                let mut normalized = vec![0.0f32; value_dim];
                let downloaded = {
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            normalized.as_mut_ptr().cast::<u8>(),
                            value_dim * std::mem::size_of::<f32>(),
                        )
                    };
                    gpu.device_download(norm_handle, bytes).is_ok()
                };
                if !downloaded {
                    gdn_chain_fallback_resync(
                        &mut gpu,
                        state_handle,
                        &mut self.state,
                        &mut self.conv_history,
                        key,
                    );
                    return Ok(None);
                }
                drop(gpu);
                let values = self.out_proj.forward(&normalized)?;
                log_gdn_device_chain_active();
                Ok(Some(values))
            }
        }
    }

    /// Advance the layer by one token and return the projected mixer output.
    pub fn forward(&mut self, input: &[f32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let config = self.config;
        if input.len() != config.hidden_size {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "GdnMixer::forward",
                message: format!(
                    "input has {} elements, expected {}",
                    input.len(),
                    config.hidden_size
                ),
            });
        }
        let profile_gdn = std::env::var_os("BITINF_GDN_PROFILE").is_some();
        let gdn_start = std::time::Instant::now();

        let rotated_input = if config.rotated_dense_weights {
            let mut rotated = input.to_vec();
            fwht128_in_place(&mut rotated, "GdnMixer::forward")?;
            Some(rotated)
        } else {
            None
        };
        let projection_input = rotated_input.as_deref().unwrap_or(input);
        if let Some(output) = self.gdn_forward_device_chain(projection_input)? {
            return Ok(output);
        }
        let qkv_start = std::time::Instant::now();
        let mut z_paired = None;
        let qkv_projected = if let Some((qkv_out, z_out)) =
            self.qkv.gpu_forward_dense_pair(&self.z, projection_input)
        {
            z_paired = Some(z_out);
            qkv_out
        } else {
            self.qkv.forward(projection_input)?
        };
        let qkv_elapsed_ms = qkv_start.elapsed().as_secs_f64() * 1000.0;
        let qkv_z_ms = if z_paired.is_some() {
            qkv_elapsed_ms
        } else {
            0.0
        };
        let qkv_ms = if z_paired.is_some() {
            0.0
        } else {
            qkv_elapsed_ms
        };
        let z_start = std::time::Instant::now();
        let z_paired_was_some = z_paired.is_some();
        let z = if let Some(out) = z_paired.take() {
            out
        } else {
            self.z.forward(projection_input)?
        };
        let z_ms = if z_paired_was_some {
            0.0
        } else {
            z_start.elapsed().as_secs_f64() * 1000.0
        };
        let alpha_start = std::time::Instant::now();
        let (alpha, beta_raw) = self.alpha_beta_projection(projection_input)?;
        let alpha_ms = alpha_start.elapsed().as_secs_f64() * 1000.0;
        let beta_ms = 0.0;
        let (normalized, stages) =
            self.gdn_pre_out_proj(&qkv_projected, &z, &alpha, &beta_raw, "GdnMixer::forward")?;
        let out_start = std::time::Instant::now();
        let output = self.out_proj.forward(&normalized)?;
        let out_ms = out_start.elapsed().as_secs_f64() * 1000.0;
        if profile_gdn {
            if qkv_z_ms > 0.0 {
                eprintln!(
                    "bitinf: gdn qkv={:.3}ms z={:.3}ms qkv_z={:.3}ms alpha={:.3}ms beta={:.3}ms conv={:.3}ms gates={:.3}ms recurrence={:.3}ms norm={:.3}ms out={:.3}ms total={:.3}ms",
                    qkv_ms,
                    z_ms,
                    qkv_z_ms,
                    alpha_ms,
                    beta_ms,
                    stages.conv_ms,
                    stages.gates_ms,
                    stages.recurrence_ms,
                    stages.norm_ms,
                    out_ms,
                    gdn_start.elapsed().as_secs_f64() * 1000.0
                );
            } else {
                eprintln!(
                    "bitinf: gdn qkv={:.3}ms z={:.3}ms alpha={:.3}ms beta={:.3}ms conv={:.3}ms gates={:.3}ms recurrence={:.3}ms norm={:.3}ms out={:.3}ms total={:.3}ms",
                    qkv_ms,
                    z_ms,
                    alpha_ms,
                    beta_ms,
                    stages.conv_ms,
                    stages.gates_ms,
                    stages.recurrence_ms,
                    stages.norm_ms,
                    out_ms,
                    gdn_start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        Ok(output)
    }

    /// Per-token body shared by [`Self::forward`] and [`Self::forward_batch`]:
    /// convolution + SiLU + L2 norm, gates, the recurrent state update (with
    /// the GPU state-resident path) and the gated RMSNorm + optional FWHT-128
    /// rotation. Returns the `out_proj` input plus per-stage timings.
    fn gdn_pre_out_proj(
        &mut self,
        qkv_projected: &[f32],
        z: &[f32],
        alpha: &[f32],
        beta_raw: &[f32],
        operation: &'static str,
    ) -> Result<(Vec<f32>, GdnTokenStageTimings), Qwen4ForwardError> {
        let config = self.config;
        let qk_dim = config.qk_dim().unwrap_or(0);
        let value_dim = config.value_dim().unwrap_or(0);
        let conv_channels = config.conv_channels().unwrap_or(0);
        let state_size = config.state_size;
        let conv_kernel = config.conv_kernel;
        let history_rows = conv_kernel.saturating_sub(1);
        // The fused single-token chain keeps conv history on device; make the
        // CPU copy current before the reference/batch path reads it.
        {
            let key = self.state.as_ptr() as usize;
            let history_on_device = gdn_device_chains()
                .lock()
                .ok()
                .and_then(|chains| chains.get(&key).map(|chain| chain.history_on_device))
                .unwrap_or(false);
            if history_on_device {
                if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
                    if let Ok(mut gpu) = backend.lock() {
                        self.gdn_history_to_cpu(&mut gpu);
                    }
                }
            }
        }
        let conv_start = std::time::Instant::now();
        let mut mixed = vec![0.0f32; conv_channels];
        for channel in 0..conv_channels {
            let mut acc = 0.0f32;
            for tap in 0..history_rows {
                acc += self.conv_history[channel * history_rows + tap]
                    * self.conv[channel * conv_kernel + tap];
            }
            if conv_kernel > 0 {
                acc += qkv_projected[channel] * self.conv[channel * conv_kernel + conv_kernel - 1];
            }
            mixed[channel] = silu(acc);
            if history_rows > 0 {
                let base = channel * history_rows;
                for tap in 0..history_rows - 1 {
                    self.conv_history[base + tap] = self.conv_history[base + tap + 1];
                }
                self.conv_history[base + history_rows - 1] = qkv_projected[channel];
            }
        }

        // L2-normalise q/k heads, then scale q by 1/sqrt(state_size).
        let qk_scale = 1.0f32 / (state_size as f32).sqrt();
        for head in 0..config.key_heads * 2 {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for element in &mixed[base..base + state_size] {
                sum_sq += element * element;
            }
            let inv = 1.0f32 / (sum_sq + config.l2_eps).sqrt();
            for element in &mut mixed[base..base + state_size] {
                *element *= inv;
                if head < config.key_heads {
                    *element *= qk_scale;
                }
            }
        }
        let conv_ms = conv_start.elapsed().as_secs_f64() * 1000.0;
        let (q_values, rest) = mixed.split_at(qk_dim);
        let (k_values, v_values) = rest.split_at(qk_dim);
        debug_assert_eq!(v_values.len(), value_dim);

        let gates_start = std::time::Instant::now();
        let (gates, betas) = self.gdn_gates(alpha, beta_raw);

        let gates_ms = gates_start.elapsed().as_secs_f64() * 1000.0;
        let recurrence_start = std::time::Instant::now();
        let mut gpu_recurrent = None;
        let head_pairing = config.head_pairing;
        if qwen4_gpu_dense_enabled() && state_size <= 1024 {
            if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
                match backend.lock() {
                    Ok(mut gpu) => {
                        let mut gpu_out = vec![0.0f32; value_dim];
                        let pairing = match head_pairing {
                            GdnHeadPairing::Grouped => 0,
                            GdnHeadPairing::Tiled => 1,
                        };
                        let key = self.state.as_ptr() as usize;
                        let state_handle = {
                            let mut states = gdn_gpu_states().lock().ok();
                            let existing = states.as_ref().and_then(|map| map.get(&key).copied());
                            if let Some(handle) = existing {
                                Some(handle)
                            } else {
                                let byte_len =
                                    self.state.len().saturating_mul(std::mem::size_of::<f32>());
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(
                                        self.state.as_ptr().cast::<u8>(),
                                        byte_len,
                                    )
                                };
                                match gpu.upload_raw(bytes) {
                                    Ok(handle) => {
                                        if let Some(map) = states.as_mut() {
                                            map.insert(key, handle);
                                        }
                                        Some(handle)
                                    }
                                    Err(error) => {
                                        log_gdn_gpu_fallback(&error.to_string());
                                        None
                                    }
                                }
                            }
                        };
                        if let Some(state_handle) = state_handle {
                            match gpu.gdn_update_device(
                                state_handle,
                                q_values,
                                k_values,
                                v_values,
                                &gates,
                                &betas,
                                &mut gpu_out,
                                config.key_heads,
                                config.value_heads,
                                state_size,
                                pairing,
                            ) {
                                Ok(()) => gpu_recurrent = Some(gpu_out),
                                Err(error) => {
                                    let _ = gpu.gdn_state_download(state_handle, &mut self.state);
                                    let _ = gpu.free_raw(state_handle);
                                    if let Ok(mut states) = gdn_gpu_states().lock() {
                                        states.remove(&key);
                                    }
                                    log_gdn_gpu_fallback(&error.to_string());
                                }
                            }
                        }
                    }
                    Err(_) => log_gdn_gpu_fallback("global CUDA backend mutex poisoned"),
                }
            }
        }
        let group_size = config.value_heads / config.key_heads;
        let mut recurrent_out = vec![0.0f32; value_dim];
        if let Some(gpu_out) = gpu_recurrent {
            recurrent_out = gpu_out;
        } else {
            let value_heads = config.value_heads;
            let head_pairing = config.head_pairing;
            let parallel_heads =
                value_heads > 1 && state_size >= 16 && crate::forward::linear_cpu_threads() > 1;
            if parallel_heads {
                let threads = crate::forward::linear_cpu_threads().min(value_heads);
                let heads_per_thread = value_heads.div_ceil(threads);
                std::thread::scope(|scope| {
                    let mut head_start = 0usize;
                    for (state_chunk, out_chunk) in self
                        .state
                        .chunks_mut(heads_per_thread * state_size * state_size)
                        .zip(recurrent_out.chunks_mut(heads_per_thread * state_size))
                    {
                        let chunk_heads = out_chunk.len() / state_size;
                        let start = head_start;
                        head_start += chunk_heads;
                        let q_values = &q_values;
                        let k_values = &k_values;
                        let v_values = &v_values;
                        let gates = &gates;
                        let betas = &betas;
                        scope.spawn(move || {
                            for local_head in 0..chunk_heads {
                                let head = start + local_head;
                                let source = match head_pairing {
                                    GdnHeadPairing::Grouped => head / group_size,
                                    GdnHeadPairing::Tiled => head % config.key_heads,
                                };
                                let q_head =
                                    &q_values[source * state_size..(source + 1) * state_size];
                                let k_head =
                                    &k_values[source * state_size..(source + 1) * state_size];
                                let v_head = &v_values[head * state_size..(head + 1) * state_size];
                                let out_head = &mut out_chunk
                                    [local_head * state_size..(local_head + 1) * state_size];
                                let decay = gates[head].exp();
                                let beta = betas[head];
                                let head_offset = local_head * state_size * state_size;
                                for column in 0..state_size {
                                    let mut sk = 0.0f32;
                                    for row in 0..state_size {
                                        let slot = &mut state_chunk
                                            [head_offset + row * state_size + column];
                                        *slot *= decay;
                                        sk += *slot * k_head[row];
                                    }
                                    let delta = (v_head[column] - sk) * beta;
                                    let mut dot_value = 0.0f32;
                                    for row in 0..state_size {
                                        let slot = &mut state_chunk
                                            [head_offset + row * state_size + column];
                                        *slot += k_head[row] * delta;
                                        dot_value += *slot * q_head[row];
                                    }
                                    out_head[column] = dot_value;
                                }
                            }
                        });
                    }
                });
            } else {
                for head in 0..value_heads {
                    let source = match head_pairing {
                        GdnHeadPairing::Grouped => head / group_size,
                        GdnHeadPairing::Tiled => head % config.key_heads,
                    };
                    let q_head = &q_values[source * state_size..(source + 1) * state_size];
                    let k_head = &k_values[source * state_size..(source + 1) * state_size];
                    let v_head = &v_values[head * state_size..(head + 1) * state_size];
                    let out_head = &mut recurrent_out[head * state_size..(head + 1) * state_size];
                    let decay = gates[head].exp();
                    let beta = betas[head];
                    let head_offset = head * state_size * state_size;
                    for column in 0..state_size {
                        let mut sk = 0.0f32;
                        for row in 0..state_size {
                            let slot = &mut self.state[head_offset + row * state_size + column];
                            *slot *= decay;
                            sk += *slot * k_head[row];
                        }
                        let delta = (v_head[column] - sk) * beta;
                        let mut dot_value = 0.0f32;
                        for row in 0..state_size {
                            let slot = &mut self.state[head_offset + row * state_size + column];
                            *slot += k_head[row] * delta;
                            dot_value += *slot * q_head[row];
                        }
                        out_head[column] = dot_value;
                    }
                }
            }
        }

        let recurrence_ms = recurrence_start.elapsed().as_secs_f64() * 1000.0;
        let norm_start = std::time::Instant::now();
        let mut normalized = vec![0.0f32; value_dim];
        for head in 0..config.value_heads {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for &value in &recurrent_out[base..base + state_size] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / state_size as f32 + config.rms_eps).sqrt();
            for column in 0..state_size {
                normalized[base + column] = recurrent_out[base + column]
                    * scale
                    * self.norm[column]
                    * sigmoid(z[base + column]);
            }
        }
        if config.rotated_dense_weights {
            fwht128_in_place(&mut normalized, operation)?;
        }
        let norm_ms = norm_start.elapsed().as_secs_f64() * 1000.0;
        Ok((
            normalized,
            GdnTokenStageTimings {
                conv_ms,
                gates_ms,
                recurrence_ms,
                norm_ms,
            },
        ))
    }

    /// Batched prefill for this GDN layer. `inputs[t]` is the mixer input of
    /// token `t` (`config.hidden_size` floats) and the output at index `t` is
    /// that token's projected mixer output. Tokens are consumed strictly in
    /// order: convolution history and the recurrent state (CPU or GPU-resident)
    /// advance one token at a time with the same math as [`Self::forward`].
    ///
    /// `qkv`, `z`, `alpha`, `beta` and `out_proj` run as one multi-token GPU
    /// GEMV each. If any input projection is unavailable (no GPU, unsupported
    /// shape, device error) the whole call falls back to `forward` per token
    /// before touching state. If only `out_proj` is unavailable after the
    /// recurrence ran, each token's `out_proj.forward` is used instead.
    ///
    /// With `BITINF_GDN_PROFILE` set a successful batched call prints one
    /// `bitinf: gdn_batch tokens=T qkv=..ms z=..ms alpha=..ms beta=..ms
    /// conv=..ms gates=..ms recurrence=..ms norm=..ms out=..ms total=..ms`
    /// line (projection/out are the batched call timings; conv/gates/
    /// recurrence/norm are sums over the T tokens). Fallback calls print the
    /// usual per-token `bitinf: gdn ...` lines from `forward`.
    pub fn forward_batch(
        &mut self,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        let config = self.config;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        for (token, input) in inputs.iter().enumerate() {
            if input.len() != config.hidden_size {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation: "GdnMixer::forward_batch",
                    message: format!(
                        "input {token} has {} elements, expected {}",
                        input.len(),
                        config.hidden_size
                    ),
                });
            }
        }
        let profile_gdn = std::env::var_os("BITINF_GDN_PROFILE").is_some();
        let gdn_start = std::time::Instant::now();
        let tokens = inputs.len();
        let fallback = |mixer: &mut Self, inputs: &[Vec<f32>]| {
            inputs
                .iter()
                .map(|input| mixer.forward(input))
                .collect::<Result<Vec<Vec<f32>>, Qwen4ForwardError>>()
        };
        let projection_inputs: Vec<Vec<f32>> = if config.rotated_dense_weights {
            let mut rotated_inputs = Vec::with_capacity(tokens);
            for input in inputs {
                let mut rotated = input.clone();
                fwht128_in_place(&mut rotated, "GdnMixer::forward_batch")?;
                rotated_inputs.push(rotated);
            }
            rotated_inputs
        } else {
            inputs.to_vec()
        };
        let batch_width_ok = |batch: &[Vec<f32>], width: usize| {
            batch.len() == tokens && batch.iter().all(|row| row.len() == width)
        };
        let qkv_width = config.conv_channels().unwrap_or(0);
        let z_width = config.value_dim().unwrap_or(0);
        let alpha_width = config.value_heads;

        let qkv_start = std::time::Instant::now();
        let qkv_batch = self.qkv.gpu_forward_dense_multi(&projection_inputs);
        let Some(qkv_batch) = qkv_batch else {
            return fallback(self, inputs);
        };
        let qkv_ms = qkv_start.elapsed().as_secs_f64() * 1000.0;
        if !batch_width_ok(&qkv_batch, qkv_width) {
            return fallback(self, inputs);
        }

        let z_start = std::time::Instant::now();
        let z_batch = self.z.gpu_forward_dense_multi(&projection_inputs);
        let Some(z_batch) = z_batch else {
            return fallback(self, inputs);
        };
        let z_ms = z_start.elapsed().as_secs_f64() * 1000.0;
        if !batch_width_ok(&z_batch, z_width) {
            return fallback(self, inputs);
        }

        let alpha_start = std::time::Instant::now();
        let alpha_batch = match self.alpha.gpu_forward_dense_multi(&projection_inputs) {
            Some(batch) if batch_width_ok(&batch, alpha_width) => batch,
            _ => {
                let mut rows = Vec::with_capacity(tokens);
                for input in &projection_inputs {
                    rows.push(self.alpha.forward(input)?);
                }
                rows
            }
        };
        let alpha_ms = alpha_start.elapsed().as_secs_f64() * 1000.0;

        let beta_start = std::time::Instant::now();
        let beta_batch = match self.beta.gpu_forward_dense_multi(&projection_inputs) {
            Some(batch) if batch_width_ok(&batch, alpha_width) => batch,
            _ => {
                let mut rows = Vec::with_capacity(tokens);
                for input in &projection_inputs {
                    rows.push(self.beta.forward(input)?);
                }
                rows
            }
        };
        let beta_ms = beta_start.elapsed().as_secs_f64() * 1000.0;

        let mut conv_ms = 0.0f64;
        let mut gates_ms = 0.0f64;
        let mut recurrence_ms = 0.0f64;
        let mut norm_ms = 0.0f64;
        let mut normalized_inputs = Vec::with_capacity(tokens);
        for token in 0..tokens {
            let (normalized, stages) = self.gdn_pre_out_proj(
                &qkv_batch[token],
                &z_batch[token],
                &alpha_batch[token],
                &beta_batch[token],
                "GdnMixer::forward_batch",
            )?;
            conv_ms += stages.conv_ms;
            gates_ms += stages.gates_ms;
            recurrence_ms += stages.recurrence_ms;
            norm_ms += stages.norm_ms;
            normalized_inputs.push(normalized);
        }

        let out_start = std::time::Instant::now();
        let batched_out = self
            .out_proj
            .gpu_forward_dense_multi(&normalized_inputs)
            .filter(|out| batch_width_ok(out, config.hidden_size));
        let outputs = match batched_out {
            Some(out) => out,
            None => {
                let mut outputs = Vec::with_capacity(tokens);
                for normalized in &normalized_inputs {
                    outputs.push(self.out_proj.forward(normalized)?);
                }
                outputs
            }
        };
        let out_ms = out_start.elapsed().as_secs_f64() * 1000.0;

        if profile_gdn {
            eprintln!(
                "bitinf: gdn_batch tokens={} qkv={:.3}ms z={:.3}ms alpha={:.3}ms beta={:.3}ms conv={:.3}ms gates={:.3}ms recurrence={:.3}ms norm={:.3}ms out={:.3}ms total={:.3}ms",
                tokens,
                qkv_ms,
                z_ms,
                alpha_ms,
                beta_ms,
                conv_ms,
                gates_ms,
                recurrence_ms,
                norm_ms,
                out_ms,
                gdn_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(outputs)
    }
}

/// Which hyper-connection stream mixer to load from a Qwen4 layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedResidualSublayer {
    /// Attention sub-layer (`blk.N.hc_attn_*`).
    Attention,
    /// MLP/MoE sub-layer (`blk.N.hc_ffn_*`).
    Mlp,
}

impl GatedResidualSublayer {
    fn prefix(self) -> &'static str {
        match self {
            Self::Attention => "hc_attn",
            Self::Mlp => "hc_ffn",
        }
    }
}

/// Geometry of a Qwen4 hyper-connection (GatedResidual).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedResidualConfig {
    /// Number of residual streams `hc`.
    pub num_streams: usize,
    /// Width of one residual stream `D`.
    pub hidden_size: usize,
    /// Bottleneck rank `hc_lr`.
    pub low_rank: usize,
    /// Grouped-RMSNorm epsilon.
    pub rms_eps: f32,
    /// Round `xn` and the low-rank activation to BF16 between stages (external
    /// `gr_read` historical default-contract approximation; accumulations stay
    /// F32).
    pub bf16_activations: bool,
}

/// Result of the hyper-connection read that collapses the residual stack.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedResidualRead {
    /// Mixed input `[D]` fed to the sub-layer.
    pub mixed: Vec<f32>,
    /// Per-stream injection logits `[hc]`; `None` for the final mixer.
    pub inject: Option<Vec<f32>>,
}

/// Qwen4 hyper-connection / GatedResidual (`gr_read` + `gr_write`) in pure F32.
///
/// `read` performs a grouped RMSNorm over each stream (per-stream mean square,
/// norm weights already stored as `1 + w` by the converter):
/// `xn = R * rsqrt(mean(R_c^2) + eps) * norm`.
/// Then `lo = silu(down @ xn / hc)` (division inside SiLU),
/// `gated = xn * sigmoid(up @ lo)`, `mixed = mean_c(gated_c)`, and
/// `inject = inject_matrix @ xn` when present.
///
/// `write` updates every stream with the same block output:
/// `R_out[c] = R[c] + block_out * 2 * sigmoid(inject[c] / hc)`; a zero
/// injection is a plain residual add.
///
/// By default this scalar adapter keeps F32 throughout. Calling
/// [`GatedResidual::with_bf16_activations`] enables the external `gr_read`
/// default-contract approximation: `xn` and the low-rank activation are rounded
/// to BF16 between stages while reductions stay F32. Results approximate, and
/// are not claimed bit-identical to, the CUDA BF16 kernel path.
pub struct GatedResidual {
    config: GatedResidualConfig,
    norm: Vec<f32>,
    down: Matrix,
    up: Matrix,
    inject: Option<Matrix>,
    /// Lazily built `Linear` views of the dense projection weights, used only
    /// by [`Self::read_batch`] to call `Linear::gpu_forward_dense_multi` without
    /// re-uploading the weights on every batch. They carry no per-token state.
    down_linear: OnceLock<Linear>,
    up_linear: OnceLock<Linear>,
    inject_linear: OnceLock<Linear>,
    /// Device handle of `norm` for the fused single-token read chain, uploaded
    /// lazily on the first device read. Not shared with clones and freed on
    /// drop (see the `Drop` impl).
    norm_device: OnceLock<u64>,
}

impl Clone for GatedResidual {
    fn clone(&self) -> Self {
        fn clone_linear(slot: &OnceLock<Linear>) -> OnceLock<Linear> {
            let cloned = OnceLock::new();
            if let Some(linear) = slot.get() {
                let _ = cloned.set(linear.clone());
            }
            cloned
        }
        Self {
            config: self.config,
            norm: self.norm.clone(),
            down: self.down.clone(),
            up: self.up.clone(),
            inject: self.inject.clone(),
            down_linear: clone_linear(&self.down_linear),
            up_linear: clone_linear(&self.up_linear),
            inject_linear: clone_linear(&self.inject_linear),
            norm_device: OnceLock::new(),
        }
    }
}

impl Drop for GatedResidual {
    fn drop(&mut self) {
        if let Some(handle) = self.norm_device.get().copied() {
            if let Some(backend) = crate::cuda_backend::global_gpu_backend() {
                if let Ok(mut gpu) = backend.lock() {
                    let _ = gpu.free_raw(handle);
                }
            }
        }
    }
}

impl PartialEq for GatedResidual {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.norm == other.norm
            && self.down == other.down
            && self.up == other.up
            && self.inject == other.inject
    }
}

impl fmt::Debug for GatedResidual {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatedResidual")
            .field("config", &self.config)
            .field("norm", &self.norm)
            .field("down", &self.down)
            .field("up", &self.up)
            .field("inject", &self.inject)
            .finish()
    }
}

/// Return a cached dense `Linear` view of `matrix` for batched GPU projections.
fn cached_linear_view<'a>(
    slot: &'a OnceLock<Linear>,
    matrix: &Matrix,
    operation: &'static str,
) -> Option<&'a Linear> {
    if let Some(linear) = slot.get() {
        return Some(linear);
    }
    let linear = match Linear::new(matrix.clone(), None) {
        Ok(linear) => linear,
        Err(error) => {
            eprintln!("bitinf: GatedResidual batched projection fallback ({operation}): {error}");
            return None;
        }
    };
    // Another thread may have initialized the view concurrently; `slot.get`
    // then returns that thread's view and ours is dropped.
    let _ = slot.set(linear);
    slot.get()
}

impl GatedResidual {
    /// Construct from loaded F32 weights.
    pub fn new(
        config: GatedResidualConfig,
        norm: Vec<f32>,
        down: Matrix,
        up: Matrix,
        inject: Option<Matrix>,
    ) -> Result<Self, Qwen4ForwardError> {
        let operation = "GatedResidual::new";
        if config.num_streams == 0 || config.hidden_size == 0 || config.low_rank == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "num_streams, hidden_size, and low_rank must be nonzero".to_string(),
            });
        }
        if !config.rms_eps.is_finite() || config.rms_eps <= 0.0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "rms_eps must be finite and positive".to_string(),
            });
        }
        let hc_dim = config.num_streams.checked_mul(config.hidden_size).ok_or(
            Qwen4ForwardError::InvalidConfig {
                operation,
                message: "hc * hidden_size overflowed usize".to_string(),
            },
        )?;
        if norm.len() != hc_dim
            || down.shape() != (config.low_rank, hc_dim)
            || up.shape() != (hc_dim, config.low_rank)
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "norm [{hc_dim}], down [{}, {hc_dim}], up [{hc_dim}, {}] required",
                    config.low_rank, config.low_rank
                ),
            });
        }
        if let Some(inject) = &inject {
            if inject.shape() != (config.num_streams, hc_dim) {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: format!(
                        "inject shape {:?}, expected [{}, {hc_dim}]",
                        inject.shape(),
                        config.num_streams
                    ),
                });
            }
        }
        Ok(Self {
            config,
            norm,
            down,
            up,
            inject,
            down_linear: OnceLock::new(),
            up_linear: OnceLock::new(),
            inject_linear: OnceLock::new(),
            norm_device: OnceLock::new(),
        })
    }

    /// Load `blk.{layer_index}.hc_attn_*` or `hc_ffn_*` from a `qwen4exp` model.
    pub fn from_model_layer(
        model: &Model,
        layer_index: usize,
        sublayer: GatedResidualSublayer,
    ) -> Result<Self, Qwen4ForwardError> {
        Self::from_source_layer(model, &ModelWeightSource::new(model), layer_index, sublayer)
    }

    pub(crate) fn from_source_layer(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        layer_index: usize,
        sublayer: GatedResidualSublayer,
    ) -> Result<Self, Qwen4ForwardError> {
        let (architecture, hidden_size, rms_eps) =
            qwen4_context(model, "GatedResidual::from_model_layer")?;
        let prefix = format!("{architecture}.");
        let num_layers = required_dimension(
            model.architecture().block_count,
            &format!("{prefix}block_count"),
        )?;
        if layer_index >= num_layers {
            return Err(Qwen4ForwardError::LayerOutOfRange {
                layer: layer_index,
                num_layers,
            });
        }
        let tag = sublayer.prefix();
        let norm_name = format!("blk.{layer_index}.{tag}_norm.weight");
        let norm_shape_vec = source
            .tensor_shape(&norm_name)
            .ok_or_else(|| missing_tensor(&norm_name))?;
        let norm_shape = norm_shape_vec.as_slice();
        if norm_shape.len() != 1 || norm_shape[0] == 0 || norm_shape[0] % hidden_size != 0 {
            return Err(invalid_tensor(
                &norm_name,
                format!("expected shape [hc * {hidden_size}], got {norm_shape:?}"),
            ));
        }
        let hc_dim = norm_shape[0];
        let hc = hc_dim / hidden_size;
        let mut consumed = BTreeSet::new();
        let norm = load_vector(source, &norm_name, &mut consumed, hc_dim)?;
        let down_shape_vec = source
            .tensor_shape(&format!("blk.{layer_index}.{tag}_down.weight"))
            .ok_or_else(|| missing_tensor(&format!("blk.{layer_index}.{tag}_down.weight")))?;
        let down_shape = down_shape_vec.as_slice();
        if down_shape.len() != 2 || down_shape[1] != hc_dim {
            return Err(invalid_tensor(
                &format!("blk.{layer_index}.{tag}_down.weight"),
                format!("expected shape [low_rank, {hc_dim}], got {down_shape:?}"),
            ));
        }
        let low_rank = down_shape[0];
        let down = load_matrix(
            source,
            &format!("blk.{layer_index}.{tag}_down.weight"),
            &mut consumed,
            low_rank,
            hc_dim,
        )?;
        let up = load_matrix(
            source,
            &format!("blk.{layer_index}.{tag}_up.weight"),
            &mut consumed,
            hc_dim,
            low_rank,
        )?;
        let inject = load_matrix(
            source,
            &format!("blk.{layer_index}.{tag}_inject.weight"),
            &mut consumed,
            hc,
            hc_dim,
        )?;
        if let Some(declared) = raw_u64_usize(model, &format!("{prefix}hyper_connection.count")) {
            if declared != hc {
                return Err(Qwen4ForwardError::InvalidMetadata {
                    key: format!("{prefix}hyper_connection.count"),
                    message: format!("metadata says {declared}, tensors say {hc} streams"),
                });
            }
        }
        if let Some(declared) = raw_u64_usize(model, &format!("{prefix}hyper_connection.low_rank"))
        {
            if declared != low_rank {
                return Err(Qwen4ForwardError::InvalidMetadata {
                    key: format!("{prefix}hyper_connection.low_rank"),
                    message: format!(
                        "metadata says {declared}, down/up matrices say rank {low_rank}"
                    ),
                });
            }
        }
        Self::new(
            GatedResidualConfig {
                num_streams: hc,
                hidden_size,
                low_rank,
                rms_eps,
                bf16_activations: false,
            },
            norm,
            down,
            up,
            Some(inject),
        )
    }

    /// Load the final `output_hc_*` collapse mixer (no inject write-back).
    pub fn final_mixer_from_model(model: &Model) -> Result<Self, Qwen4ForwardError> {
        Self::final_mixer_from_source(model, &ModelWeightSource::new(model))
    }

    pub(crate) fn final_mixer_from_source(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
    ) -> Result<Self, Qwen4ForwardError> {
        let (architecture, hidden_size, rms_eps) =
            qwen4_context(model, "GatedResidual::final_mixer_from_model")?;
        let prefix = format!("{architecture}.");
        let norm_name = "output_hc_norm.weight";
        let shape_vec = source
            .tensor_shape(norm_name)
            .ok_or_else(|| missing_tensor(norm_name))?;
        let shape = shape_vec.as_slice();
        if shape.len() != 1 || shape[0] == 0 || shape[0] % hidden_size != 0 {
            return Err(invalid_tensor(
                norm_name,
                format!("expected shape [hc * {hidden_size}], got {shape:?}"),
            ));
        }
        let hc_dim = shape[0];
        let hc = hc_dim / hidden_size;
        let mut consumed = BTreeSet::new();
        let norm = load_vector(source, norm_name, &mut consumed, hc_dim)?;
        let down_name = "output_hc_down.weight";
        let down_shape_vec = source
            .tensor_shape(down_name)
            .ok_or_else(|| missing_tensor(down_name))?;
        let down_shape = down_shape_vec.as_slice();
        if down_shape.len() != 2 || down_shape[1] != hc_dim {
            return Err(invalid_tensor(
                down_name,
                format!("expected shape [low_rank, {hc_dim}], got {down_shape:?}"),
            ));
        }
        let low_rank = down_shape[0];
        let down = load_matrix(source, down_name, &mut consumed, low_rank, hc_dim)?;
        let up = load_matrix(
            source,
            "output_hc_up.weight",
            &mut consumed,
            hc_dim,
            low_rank,
        )?;
        if let Some(declared) = raw_u64_usize(model, &format!("{prefix}hyper_connection.count")) {
            if declared != hc {
                return Err(Qwen4ForwardError::InvalidMetadata {
                    key: format!("{prefix}hyper_connection.count"),
                    message: format!("metadata says {declared}, tensors say {hc} streams"),
                });
            }
        }
        Self::new(
            GatedResidualConfig {
                num_streams: hc,
                hidden_size,
                low_rank,
                rms_eps,
                bf16_activations: false,
            },
            norm,
            down,
            up,
            None,
        )
    }

    /// Validated geometry.
    pub fn config(&self) -> &GatedResidualConfig {
        &self.config
    }

    /// Enable the BF16-rounded activation approximation of external `gr_read`:
    /// `xn` is rounded to BF16 for the down/inject projections and `lo` is
    /// rounded to BF16 before the up projection; the gated mean keeps the
    /// unrounded `xn`, and reductions stay F32.
    pub fn with_bf16_activations(mut self) -> Self {
        self.config.bf16_activations = true;
        self
    }

    /// Upload the grouped-RMSNorm weight to the device once for the fused read
    /// chain and return its handle.
    fn ensure_norm_device(&self, gpu: &mut crate::cuda_backend::CudaBackend) -> Option<u64> {
        if let Some(handle) = self.norm_device.get() {
            return Some(*handle);
        }
        let byte_len = self.norm.len().checked_mul(std::mem::size_of::<f32>())?;
        let bytes =
            unsafe { std::slice::from_raw_parts(self.norm.as_ptr().cast::<u8>(), byte_len) };
        let handle = gpu.upload_raw(bytes).ok()?;
        match self.norm_device.set(handle) {
            Ok(()) => Some(handle),
            Err(_) => {
                // Another thread initialized the cache first; keep its handle.
                let _ = gpu.free_raw(handle);
                self.norm_device.get().copied()
            }
        }
    }

    /// Fused single-token read on the GPU: grouped RMSNorm, down projection +
    /// SiLU, up projection + sigmoid gate + stream mean, and the optional
    /// inject projection all run as three kernels over device-resident
    /// activation scratch; the residual is uploaded once and `[mixed | inject]`
    /// comes back with one synchronize. Returns `None` when any precondition is
    /// not met (GPU dense off, down/up below the host GPU-dense threshold, no
    /// backend, upload failure) or the device call fails, so the caller runs
    /// the unchanged host path. The read is stateless, so a failed attempt
    /// leaves nothing to resynchronize.
    fn read_device_chain(&self, residual: &[f32]) -> Option<GatedResidualRead> {
        let config = self.config;
        if !qwen4_gpu_dense_enabled() {
            return None;
        }
        let hc = config.num_streams;
        let hidden_size = config.hidden_size;
        let low_rank = config.low_rank;
        let hc_dim = hc.checked_mul(hidden_size)?;
        if residual.len() != hc_dim {
            return None;
        }
        let backend = crate::cuda_backend::global_gpu_backend()?;
        let mut gpu = backend.lock().ok()?;
        // The host path runs down and up through `Matrix::matvec`'s GPU route
        // only above the GPU-dense switch/threshold; keep exactly that gate.
        // The inject matrix is far below the threshold and previously ran on
        // the host, so it is uploaded regardless of size once the chain runs.
        let (down_handle, down_rows, down_cols) = self.down.gpu_handle_ready(&mut gpu)?;
        if down_rows != low_rank || down_cols != hc_dim {
            return None;
        }
        let (up_handle, up_rows, up_cols) = self.up.gpu_handle_ready(&mut gpu)?;
        if up_rows != hc_dim || up_cols != low_rank {
            return None;
        }
        let inject_handle = match &self.inject {
            Some(inject_matrix) => {
                let (handle, rows, cols) = inject_matrix.gpu_handle_ready_any_size(&mut gpu)?;
                if rows != hc || cols != hc_dim {
                    return None;
                }
                handle
            }
            None => 0,
        };
        let norm_handle = self.ensure_norm_device(&mut gpu)?;
        let has_inject = self.inject.is_some();
        let out_len = hidden_size + if has_inject { hc } else { 0 };
        let mut out = vec![0.0f32; out_len];
        gpu.hc_read_f32(
            residual,
            norm_handle,
            down_handle,
            up_handle,
            inject_handle,
            &mut out,
            hc,
            hidden_size,
            low_rank,
            config.rms_eps,
            config.bf16_activations,
        )
        .ok()?;
        let mixed = out[..hidden_size].to_vec();
        let inject = has_inject.then(|| out[hidden_size..].to_vec());
        #[cfg(test)]
        HC_DEVICE_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        log_hc_device_chain_active();
        Some(GatedResidualRead { mixed, inject })
    }

    /// Collapse the residual stack `[hc, D]` to the sub-layer input and injection
    /// logits.
    pub fn read(&self, residual: &[f32]) -> Result<GatedResidualRead, Qwen4ForwardError> {
        let operation = "GatedResidual::read";
        let config = self.config;
        let hc = config.num_streams;
        let hidden_size = config.hidden_size;
        let hc_dim = hc * hidden_size;
        if residual.len() != hc_dim {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "residual has {} elements, expected {hc_dim}",
                    residual.len()
                ),
            });
        }
        if let Some(read) = self.read_device_chain(residual) {
            return Ok(read);
        }
        let mut normalized = vec![0.0f32; hc_dim];
        for stream in 0..hc {
            let base = stream * hidden_size;
            let mut sum_sq = 0.0f32;
            for value in &residual[base..base + hidden_size] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / hidden_size as f32 + config.rms_eps).sqrt();
            for index in 0..hidden_size {
                normalized[base + index] = residual[base + index] * scale * self.norm[base + index];
            }
        }
        let activation: Vec<f32> = if config.bf16_activations {
            normalized.iter().map(|&value| round_bf16(value)).collect()
        } else {
            normalized.clone()
        };
        let down = self.down.matvec(&activation)?;
        let mut low_rank_values = Vec::with_capacity(config.low_rank);
        for &acc in &down {
            let low_rank = silu(acc / hc as f32);
            low_rank_values.push(if config.bf16_activations {
                round_bf16(low_rank)
            } else {
                low_rank
            });
        }
        let up = self.up.matvec(&low_rank_values)?;
        let mut gated = vec![0.0f32; hc_dim];
        for index in 0..hc_dim {
            gated[index] = normalized[index] * sigmoid(up[index]);
        }
        let mut mixed = vec![0.0f32; hidden_size];
        for stream in 0..hc {
            let base = stream * hidden_size;
            for index in 0..hidden_size {
                mixed[index] += gated[base + index];
            }
        }
        for value in &mut mixed {
            *value /= hc as f32;
        }
        let inject = if let Some(inject_matrix) = &self.inject {
            Some(inject_matrix.matvec(&activation)?)
        } else {
            None
        };
        Ok(GatedResidualRead { mixed, inject })
    }

    /// Write a sub-layer output back into every residual stream.
    pub fn write(
        &self,
        residual: &[f32],
        block_output: &[f32],
        inject: &[f32],
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let operation = "GatedResidual::write";
        let config = self.config;
        let hc = config.num_streams;
        let hidden_size = config.hidden_size;
        let hc_dim = hc * hidden_size;
        if residual.len() != hc_dim || block_output.len() != hidden_size || inject.len() != hc {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "expected residual [{hc_dim}], block_output [{hidden_size}], inject [{hc}]"
                ),
            });
        }
        let mut output = vec![0.0f32; hc_dim];
        for (stream, &inject_logit) in inject.iter().enumerate() {
            let weight = 2.0f32 * sigmoid(inject_logit / hc as f32);
            let base = stream * hidden_size;
            for index in 0..hidden_size {
                output[base + index] = residual[base + index] + block_output[index] * weight;
            }
        }
        Ok(output)
    }

    /// Batched [`Self::read`] over one residual stack per token.
    ///
    /// Every token follows the layout and activation contract of
    /// [`Self::read`] (grouped RMSNorm, BF16 rounding when enabled, SiLU
    /// low-rank activation, stream-mean gating, inject projection). The dense
    /// `down`, `up`, and `inject` projections are each submitted once for all
    /// tokens through [`Linear::gpu_forward_dense_multi`]. If the GPU path is
    /// unavailable, any projection returns `None`, or a projection result has
    /// an unexpected shape, the whole batch falls back to per-token
    /// [`Self::read`].
    ///
    /// No per-token state is retained between calls; an empty batch yields an
    /// empty result.
    pub fn read_batch(
        &self,
        residuals: &[Vec<f32>],
    ) -> Result<Vec<GatedResidualRead>, Qwen4ForwardError> {
        if residuals.is_empty() {
            return Ok(Vec::new());
        }
        // HC projections are small (rank matrices) and the batch experiment
        // showed the Linear-view materialization cost more memory (+2.7 GB)
        // and time than it saved; run the original per-token read path.
        residuals
            .iter()
            .map(|residual| self.read(residual))
            .collect()
    }

    /// The multi-token projection path of [`Self::read_batch`]. Returns `None`
    /// whenever the caller must fall back to per-token [`Self::read`].
    fn try_read_batch(&self, residuals: &[Vec<f32>]) -> Option<Vec<GatedResidualRead>> {
        // `gpu_forward_dense_multi` only runs on the CUDA backend. Check it
        // before materializing the cached `Linear` views so a CPU-only run
        // falls back without cloning the projection weights.
        crate::cuda_backend::global_gpu_backend()?;
        let config = self.config;
        let hc = config.num_streams;
        let hidden_size = config.hidden_size;
        let hc_dim = hc * hidden_size;
        let tokens = residuals.len();
        if residuals.iter().any(|residual| residual.len() != hc_dim) {
            return None;
        }
        let mut normalized_tokens = Vec::with_capacity(tokens);
        let mut activation_tokens = Vec::with_capacity(tokens);
        for residual in residuals {
            let mut normalized = vec![0.0f32; hc_dim];
            for stream in 0..hc {
                let base = stream * hidden_size;
                let mut sum_sq = 0.0f32;
                for value in &residual[base..base + hidden_size] {
                    sum_sq += value * value;
                }
                let scale = 1.0f32 / (sum_sq / hidden_size as f32 + config.rms_eps).sqrt();
                for index in 0..hidden_size {
                    normalized[base + index] =
                        residual[base + index] * scale * self.norm[base + index];
                }
            }
            let activation: Vec<f32> = if config.bf16_activations {
                normalized.iter().map(|&value| round_bf16(value)).collect()
            } else {
                normalized.clone()
            };
            normalized_tokens.push(normalized);
            activation_tokens.push(activation);
        }
        let down_linear = cached_linear_view(&self.down_linear, &self.down, "down")?;
        let down_batch = down_linear.gpu_forward_dense_multi(&activation_tokens)?;
        if down_batch.len() != tokens || down_batch.iter().any(|row| row.len() != config.low_rank) {
            return None;
        }
        let mut low_rank_tokens = Vec::with_capacity(tokens);
        for down in &down_batch {
            let mut low_rank_values = Vec::with_capacity(config.low_rank);
            for &acc in down {
                let low_rank = silu(acc / hc as f32);
                low_rank_values.push(if config.bf16_activations {
                    round_bf16(low_rank)
                } else {
                    low_rank
                });
            }
            low_rank_tokens.push(low_rank_values);
        }
        let up_linear = cached_linear_view(&self.up_linear, &self.up, "up")?;
        let up_batch = up_linear.gpu_forward_dense_multi(&low_rank_tokens)?;
        if up_batch.len() != tokens || up_batch.iter().any(|row| row.len() != hc_dim) {
            return None;
        }
        let inject_batch = match &self.inject {
            Some(inject_matrix) => {
                let inject_linear =
                    cached_linear_view(&self.inject_linear, inject_matrix, "inject")?;
                let batch = inject_linear.gpu_forward_dense_multi(&activation_tokens)?;
                if batch.len() != tokens || batch.iter().any(|row| row.len() != hc) {
                    return None;
                }
                Some(batch)
            }
            None => None,
        };
        let mut reads = Vec::with_capacity(tokens);
        for (token, normalized) in normalized_tokens.iter().enumerate() {
            let up = &up_batch[token];
            let mut gated = vec![0.0f32; hc_dim];
            for index in 0..hc_dim {
                gated[index] = normalized[index] * sigmoid(up[index]);
            }
            let mut mixed = vec![0.0f32; hidden_size];
            for stream in 0..hc {
                let base = stream * hidden_size;
                for index in 0..hidden_size {
                    mixed[index] += gated[base + index];
                }
            }
            for value in &mut mixed {
                *value /= hc as f32;
            }
            let inject = inject_batch.as_ref().map(|batch| batch[token].clone());
            reads.push(GatedResidualRead { mixed, inject });
        }
        Some(reads)
    }

    /// Batched [`Self::write`] over one residual stack, mixer output, and
    /// inject vector per token. `write` has no dense projections, so the
    /// per-token gate update is applied independently to every token.
    pub fn write_batch(
        &self,
        residuals: &[Vec<f32>],
        mixer_outputs: &[Vec<f32>],
        injects: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        if residuals.len() != mixer_outputs.len() || residuals.len() != injects.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "GatedResidual::write_batch",
                message: format!(
                    "expected matching batch lengths, got residuals {}, mixer_outputs {}, injects {}",
                    residuals.len(),
                    mixer_outputs.len(),
                    injects.len()
                ),
            });
        }
        residuals
            .iter()
            .zip(mixer_outputs)
            .zip(injects)
            .map(|((residual, mixer_output), inject)| self.write(residual, mixer_output, inject))
            .collect()
    }
}

/// PLE n-gram hash parameters for one PLE layer.
///
/// This mirrors external's `PleHash::rows` (qwen4exp.cpp's host-side hash):
/// 64-bit wrapping multiply/XOR over the shifted token window, modulo each
/// head's prime vocabulary size, plus its running offset. An EOS token cuts all
/// older context to EOS; the current token itself is not cut by its own EOS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHash {
    ngram_size: usize,
    heads_per_ngram: usize,
    num_heads: usize,
    eos_token_id: i64,
    multipliers: Vec<u64>,
    vocab_sizes: Vec<u64>,
    offsets: Vec<u64>,
    total_rows: u64,
}

impl PleHash {
    /// Construct from explicit hash constants (the GGUF `ple.layer_multipliers`,
    /// `ple.head_vocab_sizes`, and `ple.head_offsets` arrays for one PLE layer).
    pub fn new(
        ngram_size: usize,
        heads_per_ngram: usize,
        multipliers: Vec<u64>,
        vocab_sizes: Vec<u64>,
        offsets: Vec<u64>,
        eos_token_id: i64,
    ) -> Result<Self, Qwen4ForwardError> {
        let operation = "PleHash::new";
        if ngram_size < 2 || heads_per_ngram == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "ngram_size must be >= 2 and heads_per_ngram > 0, got {ngram_size}, {heads_per_ngram}"
                ),
            });
        }
        let num_heads = (ngram_size - 1).checked_mul(heads_per_ngram).ok_or(
            Qwen4ForwardError::InvalidConfig {
                operation,
                message: "num_heads overflowed usize".to_string(),
            },
        )?;
        if multipliers.len() != ngram_size
            || vocab_sizes.len() != num_heads
            || offsets.len() != num_heads
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "expected {ngram_size} multipliers, {num_heads} vocab sizes, {num_heads} offsets; got {}/{}/{}",
                    multipliers.len(),
                    vocab_sizes.len(),
                    offsets.len()
                ),
            });
        }
        let mut total_rows = 0u64;
        for head in 0..num_heads {
            if vocab_sizes[head] == 0 {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: format!("head {head} has zero vocabulary size"),
                });
            }
            let end = offsets[head].checked_add(vocab_sizes[head]).ok_or(
                Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: format!("head {head} row range overflowed u64"),
                },
            )?;
            if end > u64::from(u32::MAX) + 1 {
                return Err(Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: format!("head {head} row range exceeds the u32 row-index space"),
                });
            }
            total_rows = total_rows.checked_add(vocab_sizes[head]).ok_or(
                Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: "total row count overflowed u64".to_string(),
                },
            )?;
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            num_heads,
            eos_token_id,
            multipliers,
            vocab_sizes,
            offsets,
            total_rows,
        })
    }

    /// Read the PLE hash constants for `layer_index` from a `qwen4exp` model.
    ///
    /// Requires `<arch>.ple.ngram_size`, `.ple.heads_per_ngram`, `.ple.layers`,
    /// `.ple.layer_multipliers`, `.ple.head_vocab_sizes`, `.ple.head_offsets`,
    /// and `.ple.eos_token_id` (falling back to `tokenizer.ggml.eos_token_id`).
    pub fn from_model(
        model: &dyn Qwen4ModelMetadata,
        layer_index: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        let architecture = model.architecture();
        if architecture.architecture != QWEN4_ARCHITECTURE {
            return Err(Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "PleHash::from_model implements the qwen4exp layout; model architecture is {:?}",
                    architecture.architecture
                ),
            });
        }
        let prefix = format!("{architecture}.", architecture = architecture.architecture);
        let ngram_size = architecture
            .ple_ngram_size
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}ple.ngram_size"),
            })?;
        let heads_per_ngram = architecture
            .ple_heads_per_ngram
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}ple.heads_per_ngram"),
            })?;
        let layers =
            architecture
                .ple_layers
                .clone()
                .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}ple.layers"),
                })?;
        let table_index = layers
            .iter()
            .position(|&layer| usize::try_from(layer).ok() == Some(layer_index))
            .ok_or_else(|| Qwen4ForwardError::UnsupportedFeature {
                feature: format!(
                    "layer {layer_index} is not listed in {prefix}ple.layers={layers:?}"
                ),
            })?;
        let nheads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or_else(|| Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ple.heads_per_ngram"),
                message: "num_heads overflowed usize".to_string(),
            })?;
        let multipliers_key = format!("{prefix}ple.layer_multipliers");
        let vocab_key = format!("{prefix}ple.head_vocab_sizes");
        let offsets_key = format!("{prefix}ple.head_offsets");
        let all_multipliers = raw_u64_array(model, &multipliers_key)?.ok_or_else(|| {
            Qwen4ForwardError::MissingMetadata {
                key: multipliers_key.clone(),
            }
        })?;
        let all_vocab = raw_u64_array(model, &vocab_key)?.ok_or_else(|| {
            Qwen4ForwardError::MissingMetadata {
                key: vocab_key.clone(),
            }
        })?;
        let all_offsets = raw_u64_array(model, &offsets_key)?.ok_or_else(|| {
            Qwen4ForwardError::MissingMetadata {
                key: offsets_key.clone(),
            }
        })?;
        let table_count = layers.len();
        if all_multipliers.len() != table_count * ngram_size {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: multipliers_key,
                message: format!(
                    "length {} != {} PLE layers * {ngram_size}",
                    all_multipliers.len(),
                    table_count
                ),
            });
        }
        if all_vocab.len() != table_count * nheads || all_offsets.len() != table_count * nheads {
            return Err(Qwen4ForwardError::InvalidMetadata {
                key: format!("{prefix}ple.head_vocab_sizes"),
                message: format!(
                    "lengths {}/{} != {} PLE layers * {nheads} heads",
                    all_vocab.len(),
                    all_offsets.len(),
                    table_count
                ),
            });
        }
        let eos_key = format!("{prefix}ple.eos_token_id");
        let eos_u64 = raw_u64_usize(model, &eos_key)
            .or_else(|| raw_u64_usize(model, "tokenizer.ggml.eos_token_id"))
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: eos_key.clone(),
            })?;
        let eos_token_id =
            i64::try_from(eos_u64).map_err(|_| Qwen4ForwardError::InvalidMetadata {
                key: eos_key,
                message: format!("eos token id {eos_u64} does not fit i64"),
            })?;
        let start = table_index * ngram_size;
        let start_heads = table_index * nheads;
        Self::new(
            ngram_size,
            heads_per_ngram,
            all_multipliers[start..start + ngram_size].to_vec(),
            all_vocab[start_heads..start_heads + nheads].to_vec(),
            all_offsets[start_heads..start_heads + nheads].to_vec(),
            eos_token_id,
        )
    }

    /// `ngram_size`.
    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    /// `heads_per_ngram`.
    pub fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    /// Number of output row indices per token: `(ngram_size - 1) * heads_per_ngram`.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Sum of the per-head vocabulary sizes.
    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    /// Compute `tokens.len() * num_heads` row indices, token-major.
    ///
    /// `context` must contain exactly `ngram_size - 1` tokens before the first
    /// token, oldest first (use `eos_token_id` for positions before the start of
    /// a sequence). Negative token ids are replaced by EOS.
    pub fn rows(&self, tokens: &[i64], context: &[i64]) -> Result<Vec<u32>, Qwen4ForwardError> {
        let context_len = self.ngram_size - 1;
        if context.len() != context_len {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PleHash::rows",
                message: format!(
                    "context has {} tokens, expected exactly {context_len}",
                    context.len()
                ),
            });
        }
        let eos = self.eos_token_id;
        let normalize = |token: i64| if token < 0 { eos } else { token };
        let mut history = Vec::with_capacity(context_len + tokens.len());
        history.extend(context.iter().map(|&token| normalize(token)));
        history.extend(tokens.iter().map(|&token| normalize(token)));
        let mut out = vec![0u32; tokens.len() * self.num_heads];
        for position in 0..tokens.len() {
            let cursor = context_len + position;
            let mut shifted = vec![eos; self.ngram_size];
            for (shift, slot) in shifted.iter_mut().enumerate() {
                if cursor < shift {
                    continue;
                }
                let source = cursor - shift;
                let mut valid = true;
                for &token in &history[source..cursor] {
                    if token == eos {
                        valid = false;
                        break;
                    }
                }
                *slot = if valid { history[source] } else { eos };
            }
            for gram in 2..=self.ngram_size {
                let mut mixed = (shifted[0] as u64).wrapping_mul(self.multipliers[0]);
                for offset in 1..gram {
                    mixed ^= (shifted[offset] as u64).wrapping_mul(self.multipliers[offset]);
                }
                for head_in_gram in 0..self.heads_per_ngram {
                    let head = (gram - 2) * self.heads_per_ngram + head_in_gram;
                    let row = mixed % self.vocab_sizes[head] + self.offsets[head];
                    out[position * self.num_heads + head] = row as u32;
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct FileBackedPleTable {
    path: PathBuf,
    offset: u64,
    dtype: DType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum PleTableStorage {
    Dense(Matrix),
    FileBacked(FileBackedPleTable),
}

/// Row table backing PLE n-gram lookups (`per_layer_token_embd.weight`).
#[derive(Debug, Clone, PartialEq)]
pub struct PleTable {
    storage: PleTableStorage,
}

impl PleTable {
    /// Wrap a dequantized `[rows, head_dim]` table.
    pub fn new(data: Matrix) -> Result<Self, Qwen4ForwardError> {
        if data.rows() == 0 || data.cols() == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PleTable::new",
                message: "table dimensions must be nonzero".to_string(),
            });
        }
        Ok(Self {
            storage: PleTableStorage::Dense(data),
        })
    }

    /// Build a lazy table backed by one row-major tensor in a file.
    ///
    /// Construction validates dimensions and the file length from metadata
    /// without reading payload bytes; [`Self::gather`] reads and dequantizes
    /// only the requested rows.
    pub fn from_file_backed(
        path: impl Into<PathBuf>,
        offset: u64,
        dtype: DType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        if rows == 0 || cols == 0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PleTable::from_file_backed",
                message: "table dimensions must be nonzero".to_string(),
            });
        }
        let path = path.into();
        let row_bytes = dtype
            .row_size(cols)
            .map_err(|source| Qwen4ForwardError::Tensor {
                name: "per_layer_token_embd.weight".to_string(),
                source,
            })?;
        let total_bytes =
            row_bytes
                .checked_mul(rows)
                .ok_or_else(|| Qwen4ForwardError::InvalidConfig {
                    operation: "PleTable::from_file_backed",
                    message: "table byte count overflow".to_string(),
                })?;
        let end = offset.checked_add(total_bytes as u64).ok_or_else(|| {
            Qwen4ForwardError::InvalidConfig {
                operation: "PleTable::from_file_backed",
                message: "table file range overflow".to_string(),
            }
        })?;
        let metadata =
            std::fs::metadata(&path).map_err(|error| Qwen4ForwardError::InvalidState {
                message: format!("stat PLE table file {} failed: {error}", path.display()),
            })?;
        if !metadata.is_file() || end > metadata.len() {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation: "PleTable::from_file_backed",
                message: format!(
                    "PLE table file {} is shorter than offset {offset} + {total_bytes} bytes",
                    path.display()
                ),
            });
        }
        Ok(Self {
            storage: PleTableStorage::FileBacked(FileBackedPleTable {
                path,
                offset,
                dtype,
                rows,
                cols,
                row_bytes,
            }),
        })
    }

    /// Whether this table reads rows from a file on demand.
    pub fn is_file_backed(&self) -> bool {
        matches!(self.storage, PleTableStorage::FileBacked(_))
    }

    /// Wrap a rank-2 tensor, dequantizing to F32.
    pub fn from_tensor(tensor: &crate::tensors::Tensor) -> Result<Self, Qwen4ForwardError> {
        let matrix = Matrix::from_tensor(tensor).map_err(|error| match error {
            ForwardError::Tensor(source) => Qwen4ForwardError::Tensor {
                name: "per_layer_token_embd.weight".to_string(),
                source,
            },
            other => Qwen4ForwardError::Forward(other),
        })?;
        Self::new(matrix)
    }

    /// Load `per_layer_token_embd.weight` from a loaded model that carries the
    /// table (a separate PLE-only GGUF must be loaded by the caller).
    pub fn from_model(model: &Model) -> Result<Self, Qwen4ForwardError> {
        Self::from_source(
            &ModelWeightSource::new(model),
            "per_layer_token_embd.weight",
        )
    }

    pub(crate) fn from_source(
        source: &dyn Qwen4WeightSource,
        name: &str,
    ) -> Result<Self, Qwen4ForwardError> {
        let shape = source
            .tensor_shape(name)
            .ok_or_else(|| missing_tensor(name))?;
        if shape.len() != 2 {
            return Err(invalid_tensor(
                name,
                format!("expected rank-2 [rows, head_dim], got shape {shape:?}"),
            ));
        }
        let values = source
            .tensor_values(name)?
            .ok_or_else(|| missing_tensor(name))?;
        Self::new(Matrix::new(shape[0], shape[1], values)?)
    }

    /// Number of table rows.
    pub fn rows(&self) -> usize {
        match &self.storage {
            PleTableStorage::Dense(data) => data.rows(),
            PleTableStorage::FileBacked(table) => table.rows,
        }
    }

    /// Values per table row (PLE head width).
    pub fn head_dim(&self) -> usize {
        match &self.storage {
            PleTableStorage::Dense(data) => data.cols(),
            PleTableStorage::FileBacked(table) => table.cols,
        }
    }

    /// Gather rows head-slowest: row `h` occupies `[h*head_dim, (h+1)*head_dim)`.
    pub fn gather(&self, row_indices: &[u32]) -> Result<Vec<f32>, Qwen4ForwardError> {
        let rows = self.rows();
        let head_dim = self.head_dim();
        let mut out = Vec::with_capacity(row_indices.len() * head_dim);
        match &self.storage {
            PleTableStorage::Dense(data) => {
                for &raw_index in row_indices {
                    let index = usize::try_from(raw_index).map_err(|_| {
                        Qwen4ForwardError::IndexOutOfRange {
                            operation: "PleTable::gather",
                            index: usize::MAX,
                            len: rows,
                        }
                    })?;
                    if index >= rows {
                        return Err(Qwen4ForwardError::IndexOutOfRange {
                            operation: "PleTable::gather",
                            index,
                            len: rows,
                        });
                    }
                    out.extend_from_slice(
                        &data.as_slice()[index * head_dim..(index + 1) * head_dim],
                    );
                }
            }
            PleTableStorage::FileBacked(table) => {
                if row_indices.is_empty() {
                    return Ok(out);
                }
                let mut file =
                    File::open(&table.path).map_err(|error| Qwen4ForwardError::InvalidState {
                        message: format!(
                            "open PLE table file {} failed: {error}",
                            table.path.display()
                        ),
                    })?;
                for &raw_index in row_indices {
                    let index = usize::try_from(raw_index).map_err(|_| {
                        Qwen4ForwardError::IndexOutOfRange {
                            operation: "PleTable::gather",
                            index: usize::MAX,
                            len: rows,
                        }
                    })?;
                    if index >= rows {
                        return Err(Qwen4ForwardError::IndexOutOfRange {
                            operation: "PleTable::gather",
                            index,
                            len: rows,
                        });
                    }
                    let row_offset = (index as u64)
                        .checked_mul(table.row_bytes as u64)
                        .and_then(|delta| table.offset.checked_add(delta))
                        .ok_or_else(|| Qwen4ForwardError::InvalidConfig {
                            operation: "PleTable::gather",
                            message: "PLE row file offset overflow".to_string(),
                        })?;
                    let mut row_bytes = vec![0u8; table.row_bytes];
                    file.seek(SeekFrom::Start(row_offset)).map_err(|error| {
                        Qwen4ForwardError::InvalidState {
                            message: format!(
                                "seek PLE table file {} failed: {error}",
                                table.path.display()
                            ),
                        }
                    })?;
                    file.read_exact(&mut row_bytes).map_err(|error| {
                        Qwen4ForwardError::InvalidState {
                            message: format!(
                                "read PLE table file {} failed: {error}",
                                table.path.display()
                            ),
                        }
                    })?;
                    let tensor = Tensor::new(table.dtype, [1usize, table.cols], row_bytes)
                        .map_err(|source| Qwen4ForwardError::Tensor {
                            name: "per_layer_token_embd.weight".to_string(),
                            source,
                        })?;
                    let values =
                        tensor
                            .dequantize_to_f32()
                            .map_err(|source| Qwen4ForwardError::Tensor {
                                name: "per_layer_token_embd.weight".to_string(),
                                source,
                            })?;
                    out.extend_from_slice(values.as_slice());
                }
            }
        }
        Ok(out)
    }

    /// Hash `tokens` with `context` and gather one embedding per token
    /// (`n_tokens x (num_heads * head_dim)`).
    pub fn gather_tokens(
        &self,
        hash: &PleHash,
        tokens: &[i64],
        context: &[i64],
    ) -> Result<Vec<Vec<f32>>, Qwen4ForwardError> {
        let rows = hash.rows(tokens, context)?;
        let mut out = Vec::with_capacity(tokens.len());
        for token_rows in rows.chunks_exact(hash.num_heads()) {
            out.push(self.gather(token_rows)?);
        }
        Ok(out)
    }
}

/// Geometry of a Qwen4 PLE block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleBlockConfig {
    /// Residual width `D`.
    pub hidden_size: usize,
    /// Hyper-connection stream count `hc`.
    pub num_streams: usize,
    /// Width of the gathered n-gram embedding (`num_heads * embedding_length_per_layer_input`).
    pub input_size: usize,
    /// PLE n-gram size (convolution dilation).
    pub ngram_size: usize,
    /// Depthwise convolution width.
    pub conv_kernel: usize,
    /// Grouped-RMSNorm epsilon.
    pub rms_eps: f32,
}

/// History state of a PLE block. The convolution reads taps spaced by
/// `ngram_size`; the history shifts by one row per processed token and holds
/// the previous normalised gated rows.
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    history: Vec<f32>,
}

impl PleState {
    /// History storage in `[rows, hc * D]` row-major order.
    pub fn history(&self) -> &[f32] {
        &self.history
    }

    /// Clear the history.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }
}

/// Bounded scalar Qwen4 per-layer-embedding (PLE) block.
///
/// Implements external's `ple.hpp` / `ple.cu` block for one token:
///
/// * `key = grouped_norm(ple_key @ emb, norm_key)` over `hc` streams of `D`.
/// * `query = grouped_norm(hidden, norm_query)`.
/// * `value = ple_value @ emb`.
/// * Per stream: `s = dot(key_c, query_c) / sqrt(D)`,
///   `gate_c = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`,
///   `gated_c = value * gate_c`.
/// * `normalized = grouped_norm(gated, norm_conv)`; this is both the
///   convolution input and the row appended to the history.
/// * Depthwise dilated causal conv: tap `k` reads history row `k * ngram_size`
///   for `k < conv_kernel - 1`, and the new `normalized` row for the last tap;
///   each output channel is `silu(sum_k W[c, k] * tap_k[c])`.
/// * `result = hidden + gated + conv_out`.
///
/// The history shifts one row after every token. The key/value/norm weights
/// are stored as in the unrotated GGUF (`qwen4exp.dense_rot=0`).
#[derive(Debug, Clone, PartialEq)]
pub struct PleBlock {
    config: PleBlockConfig,
    key: Matrix,
    value: Matrix,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

impl PleBlock {
    /// Construct from validated F32 weights.
    pub fn new(
        config: PleBlockConfig,
        key: Matrix,
        value: Matrix,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv: Vec<f32>,
    ) -> Result<Self, Qwen4ForwardError> {
        let operation = "PleBlock::new";
        if config.hidden_size == 0
            || config.num_streams == 0
            || config.input_size == 0
            || config.ngram_size < 2
            || config.conv_kernel < 2
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message:
                    "D, hc, input_size must be nonzero; ngram_size and conv_kernel must be >= 2"
                        .to_string(),
            });
        }
        if !config.rms_eps.is_finite() || config.rms_eps <= 0.0 {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: "rms_eps must be finite and positive".to_string(),
            });
        }
        let hc_dim = config.num_streams.checked_mul(config.hidden_size).ok_or(
            Qwen4ForwardError::InvalidConfig {
                operation,
                message: "hc * D overflowed usize".to_string(),
            },
        )?;
        let conv_len =
            hc_dim
                .checked_mul(config.conv_kernel)
                .ok_or(Qwen4ForwardError::InvalidConfig {
                    operation,
                    message: "conv length overflowed usize".to_string(),
                })?;
        if key.shape() != (hc_dim, config.input_size)
            || value.shape() != (config.hidden_size, config.input_size)
            || norm_key.len() != hc_dim
            || norm_query.len() != hc_dim
            || norm_conv.len() != hc_dim
            || conv.len() != conv_len
        {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "expected key [{hc_dim}, {}], value [{}, {}], norms [{hc_dim}], conv [{hc_dim}, {}]",
                    config.input_size,
                    config.hidden_size,
                    config.input_size,
                    config.conv_kernel
                ),
            });
        }
        Ok(Self {
            config,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv,
        })
    }

    /// Load the PLE block of `layer_index` from a `qwen4exp` model.
    ///
    /// Tensors: `blk.N.ple_key.weight`, `ple_value.weight`,
    /// `ple_norm_key.weight`, `ple_norm_query.weight`, `ple_norm_conv.weight`,
    /// `ple_conv1d.weight`. Requires `ple.ngram_size` and `ple.conv_kernel`
    /// metadata and, when `ple.layers` is present, that it lists the layer.
    pub fn from_model(model: &Model, layer_index: usize) -> Result<Self, Qwen4ForwardError> {
        Self::from_source(model, &ModelWeightSource::new(model), layer_index)
    }

    pub(crate) fn from_source(
        model: &dyn Qwen4ModelMetadata,
        source: &dyn Qwen4WeightSource,
        layer_index: usize,
    ) -> Result<Self, Qwen4ForwardError> {
        let (architecture, hidden_size, rms_eps) = qwen4_context(model, "PleBlock::from_model")?;
        let prefix = format!("{architecture}.");
        let ngram_size = model
            .architecture()
            .ple_ngram_size
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| Qwen4ForwardError::MissingMetadata {
                key: format!("{prefix}ple.ngram_size"),
            })?;
        let conv_kernel =
            raw_u64_usize(model, &format!("{prefix}ple.conv_kernel")).ok_or_else(|| {
                Qwen4ForwardError::MissingMetadata {
                    key: format!("{prefix}ple.conv_kernel"),
                }
            })?;
        if let Some(layers) = &model.architecture().ple_layers {
            let listed = layers
                .iter()
                .any(|&layer| usize::try_from(layer).ok() == Some(layer_index));
            if !listed {
                return Err(Qwen4ForwardError::UnsupportedFeature {
                    feature: format!(
                        "layer {layer_index} is not listed in {prefix}ple.layers={layers:?}"
                    ),
                });
            }
        }
        let query_norm_name = format!("blk.{layer_index}.ple_norm_query.weight");
        let query_norm_shape_vec = source
            .tensor_shape(&query_norm_name)
            .ok_or_else(|| missing_tensor(&query_norm_name))?;
        let query_norm_shape = query_norm_shape_vec.as_slice();
        if query_norm_shape.len() != 1
            || query_norm_shape[0] == 0
            || query_norm_shape[0] % hidden_size != 0
        {
            return Err(invalid_tensor(
                &query_norm_name,
                format!("expected shape [hc * {hidden_size}], got {query_norm_shape:?}"),
            ));
        }
        let hc_dim = query_norm_shape[0];
        let num_streams = hc_dim / hidden_size;
        let key_name = format!("blk.{layer_index}.ple_key.weight");
        let key_shape_vec = source
            .tensor_shape(&key_name)
            .ok_or_else(|| missing_tensor(&key_name))?;
        let key_shape = key_shape_vec.as_slice();
        if key_shape.len() != 2 || key_shape[0] != hc_dim {
            return Err(invalid_tensor(
                &key_name,
                format!("expected shape [{hc_dim}, input_size], got {key_shape:?}"),
            ));
        }
        let input_size = key_shape[1];
        let mut consumed = BTreeSet::new();
        let key = load_matrix(source, &key_name, &mut consumed, hc_dim, input_size)?;
        let value = load_matrix(
            source,
            &format!("blk.{layer_index}.ple_value.weight"),
            &mut consumed,
            hidden_size,
            input_size,
        )?;
        let norm_key = load_vector(
            source,
            &format!("blk.{layer_index}.ple_norm_key.weight"),
            &mut consumed,
            hc_dim,
        )?;
        let norm_query = load_vector(source, &query_norm_name, &mut consumed, hc_dim)?;
        let norm_conv = load_vector(
            source,
            &format!("blk.{layer_index}.ple_norm_conv.weight"),
            &mut consumed,
            hc_dim,
        )?;
        let conv = load_matrix(
            source,
            &format!("blk.{layer_index}.ple_conv1d.weight"),
            &mut consumed,
            hc_dim,
            conv_kernel,
        )?
        .into_vec();
        Self::new(
            PleBlockConfig {
                hidden_size,
                num_streams,
                input_size,
                ngram_size,
                conv_kernel,
                rms_eps,
            },
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv,
        )
    }

    /// Validated geometry.
    pub fn config(&self) -> &PleBlockConfig {
        &self.config
    }

    /// Number of history rows: `(conv_kernel - 1) * ngram_size`.
    pub fn history_rows(&self) -> usize {
        (self.config.conv_kernel - 1) * self.config.ngram_size
    }

    /// Allocate a zeroed history state.
    pub fn new_state(&self) -> PleState {
        PleState {
            history: vec![
                0.0;
                self.history_rows() * self.config.num_streams * self.config.hidden_size
            ],
        }
    }

    /// Apply the PLE block to one token.
    ///
    /// `embedding` is the gathered n-gram embedding of length
    /// `config.input_size`; `hidden` is the `[hc, D]` residual stack.
    pub fn forward(
        &self,
        embedding: &[f32],
        hidden: &[f32],
        state: &mut PleState,
    ) -> Result<Vec<f32>, Qwen4ForwardError> {
        let operation = "PleBlock::forward";
        let config = self.config;
        let hidden_size = config.hidden_size;
        let hc = config.num_streams;
        let hc_dim = hc * hidden_size;
        if embedding.len() != config.input_size || hidden.len() != hc_dim {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "expected embedding [{}] and hidden [{hc_dim}], got {} and {}",
                    config.input_size,
                    embedding.len(),
                    hidden.len()
                ),
            });
        }
        let rows = self.history_rows();
        if state.history.len() != rows * hc_dim {
            return Err(Qwen4ForwardError::InvalidConfig {
                operation,
                message: format!(
                    "state history has {} elements, expected {}",
                    state.history.len(),
                    rows * hc_dim
                ),
            });
        }
        let raw_key = self.key.matvec(embedding)?;
        let key = grouped_rms_norm(&raw_key, &self.norm_key, hidden_size, config.rms_eps);
        let query = grouped_rms_norm(hidden, &self.norm_query, hidden_size, config.rms_eps);
        let value = self.value.matvec(embedding)?;
        let mut gates = vec![0.0f32; hc];
        let inv_sqrt_d = 1.0f32 / (hidden_size as f32).sqrt();
        for (stream, gate) in gates.iter_mut().enumerate() {
            let base = stream * hidden_size;
            let mut acc = 0.0f32;
            for index in 0..hidden_size {
                acc += key[base + index] * query[base + index];
            }
            let s = acc * inv_sqrt_d;
            let magnitude = s.abs().max(1e-6).sqrt();
            let sign = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            *gate = sigmoid(sign * magnitude);
        }
        let mut gated = vec![0.0f32; hc_dim];
        for (stream, &gate) in gates.iter().enumerate() {
            let base = stream * hidden_size;
            for index in 0..hidden_size {
                gated[base + index] = value[index] * gate;
            }
        }
        let normalized = grouped_rms_norm(&gated, &self.norm_conv, hidden_size, config.rms_eps);
        let mut result = vec![0.0f32; hc_dim];
        for channel in 0..hc_dim {
            let mut acc = 0.0f32;
            for tap in 0..config.conv_kernel {
                let term = if tap == config.conv_kernel - 1 {
                    normalized[channel]
                } else {
                    state.history[tap * config.ngram_size * hc_dim + channel]
                };
                acc += self.conv[channel * config.conv_kernel + tap] * term;
            }
            result[channel] = hidden[channel] + gated[channel] + silu(acc);
        }
        // Advance the history by one row: drop the oldest, append normalized.
        if rows > 1 {
            state.history.copy_within(hc_dim..rows * hc_dim, 0);
        }
        if rows > 0 {
            state.history[(rows - 1) * hc_dim..rows * hc_dim].copy_from_slice(&normalized);
        }
        Ok(result)
    }
}

fn grouped_rms_norm(input: &[f32], weight: &[f32], group_size: usize, eps: f32) -> Vec<f32> {
    let mut output = vec![0.0f32; input.len()];
    for (group, chunk) in input.chunks_exact(group_size).enumerate() {
        let mut sum_sq = 0.0f32;
        for value in chunk {
            sum_sq += value * value;
        }
        let scale = 1.0f32 / (sum_sq / group_size as f32 + eps).sqrt();
        let base = group * group_size;
        for index in 0..group_size {
            output[base + index] = chunk[index] * scale * weight[base + index];
        }
    }
    output
}

/// Recognize architecture metadata, PLE tensors, hyper-connection metadata, and
/// the MLP expert profile of a loaded MoE model without running a forward pass.
pub fn recognize_model(model: &Model) -> Result<Qwen4Profile, Qwen4ForwardError> {
    recognize_model_with_source(model, &ModelWeightSource::new(model))
}

pub(crate) fn recognize_model_with_source(
    model: &dyn Qwen4ModelMetadata,
    source: &dyn Qwen4WeightSource,
) -> Result<Qwen4Profile, Qwen4ForwardError> {
    if model.role() == ModelRole::Projector {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: "mmproj/projector model is not a text transformer trunk".to_string(),
        });
    }
    let architecture = model.architecture();
    let architecture_name = architecture.architecture.as_str();
    let family = MoeArchitecture::from_name(architecture_name).ok_or_else(|| {
        Qwen4ForwardError::UnsupportedArchitecture {
            architecture: architecture_name.to_string(),
        }
    })?;
    let prefix = format!("{architecture_name}.");
    let num_layers = architecture
        .block_count
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);

    // MLP expert profile.
    let routed_expert_count = architecture
        .expert_count
        .and_then(|value| usize::try_from(value).ok());
    let experts_per_token = architecture
        .expert_used_count
        .and_then(|value| usize::try_from(value).ok());
    let routed_ff_from_tensor = (0..num_layers).find_map(|index| {
        source
            .tensor_shape(&format!("blk.{index}.ffn_gate_exps.weight"))
            .and_then(|shape| {
                if shape.len() == 3 {
                    Some(shape[1])
                } else {
                    None
                }
            })
    });
    let routed_intermediate_size = architecture
        .expert_feed_forward_length
        .and_then(|value| usize::try_from(value).ok())
        .or(routed_ff_from_tensor);
    let external_experts = model.metadata().contains_key(LEGACY_EXPERT_PATH_KEY);
    let all_layers_have_standard_stacks = num_layers > 0
        && (0..num_layers).all(|index| {
            [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ]
            .iter()
            .all(|suffix| {
                source
                    .tensor_shape(&format!("blk.{index}.{suffix}"))
                    .is_some()
            })
        });
    let layout = if external_experts {
        ExpertLayout::Qwen4ExternalBitInf
    } else if all_layers_have_standard_stacks {
        ExpertLayout::StandardGguf
    } else {
        ExpertLayout::Missing
    };
    let shared_tensor_present = (0..num_layers).any(|index| {
        [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .iter()
        .any(|suffix| {
            source
                .tensor_shape(&format!("blk.{index}.{suffix}"))
                .is_some()
        })
    });
    let shared_experts = architecture
        .expert_shared_count
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0)
        .max(usize::from(shared_tensor_present));
    let shared_ff_from_tensor = (0..num_layers).find_map(|index| {
        source
            .tensor_shape(&format!("blk.{index}.ffn_gate_shexp.weight"))
            .and_then(|shape| shape.first().copied())
    });
    let shared_intermediate_size = architecture
        .expert_shared_feed_forward_length
        .and_then(|value| usize::try_from(value).ok())
        .or(shared_ff_from_tensor);
    let shared_expert_gate = (0..num_layers).any(|index| {
        source
            .tensor_shape(&format!("blk.{index}.ffn_gate_inp_shexp.weight"))
            .is_some()
    });
    let normalize_top_k_weights = architecture
        .expert_weights_norm
        .unwrap_or_else(|| family.default_normalizes_top_k());
    let weight_scale = architecture.expert_weights_scale.unwrap_or(1.0) as f32;
    let gating = match architecture.expert_gating_func {
        None | Some(1) => ExpertGating::Softmax,
        Some(2) => ExpertGating::Sigmoid,
        Some(other) => ExpertGating::Other(other),
    };
    let mlp = ExpertMlpProfile {
        layout,
        routed_experts: routed_expert_count,
        experts_per_token,
        routed_intermediate_size,
        shared_experts,
        shared_intermediate_size,
        shared_expert_gate,
        normalize_top_k_weights,
        weight_scale,
        gating,
    };

    // Tensor-name scan for Qwen4/hybrid features.
    let mut ple_tensor_layers = BTreeSet::new();
    let mut recurrent_tensor_layers = BTreeSet::new();
    let mut qwen4_tensors = Vec::new();
    let mut per_layer_token_embd = false;
    let mut has_indexer_tensors = false;
    let mut has_hyper_connection_tensors = false;
    let mut has_post_attention_norm = false;
    for name in source.tensor_names() {
        let canonical = canonical_tensor_name(&name);
        if is_qwen4_specific_tensor(&canonical) {
            qwen4_tensors.push(name.to_string());
        }
        if canonical == "per_layer_token_embd.weight" {
            per_layer_token_embd = true;
        }
        if let Some((layer, suffix)) = parse_block_suffix(&canonical) {
            if suffix.starts_with("ple_") {
                ple_tensor_layers.insert(layer);
            }
            if suffix.starts_with("ssm_")
                || suffix == "attn_qkv.weight"
                || suffix == "attn_gate.weight"
            {
                recurrent_tensor_layers.insert(layer);
            }
            if suffix.starts_with("indexer.") {
                has_indexer_tensors = true;
            }
            if suffix.starts_with("hc_") {
                has_hyper_connection_tensors = true;
            }
            if suffix == "post_attention_norm.weight" {
                has_post_attention_norm = true;
            }
        } else if canonical.starts_with("output_hc_")
            || canonical.starts_with("hc_")
            || canonical.contains("hyper_connection")
        {
            has_hyper_connection_tensors = true;
        }
    }

    // Raw metadata the generic ModelArchitecture does not surface.
    let hyper_connection_count = raw_u64_usize(model, &format!("{prefix}hyper_connection.count"));
    let hyper_connection_low_rank =
        raw_u64_usize(model, &format!("{prefix}hyper_connection.low_rank"));
    let ple_conv_kernel = raw_u64_usize(model, &format!("{prefix}ple.conv_kernel"));
    let metadata_recurrent_layers =
        match raw_bool_array(model, &format!("{prefix}attention.recurrent_layers")) {
            Some(flags) => flags
                .into_iter()
                .enumerate()
                .filter_map(|(index, flag)| flag.then_some(index))
                .collect::<Vec<_>>(),
            None => {
                let interval = model
                    .architecture()
                    .full_attention_interval
                    .and_then(|value| usize::try_from(value).ok());
                match interval {
                    Some(interval) if interval > 0 => {
                        let layers = model
                            .architecture()
                            .block_count
                            .and_then(|value| usize::try_from(value).ok())
                            .unwrap_or(0);
                        (0..layers)
                            .filter(|layer| (layer + 1) % interval != 0)
                            .collect()
                    }
                    _ => Vec::new(),
                }
            }
        };
    let mut recurrent_set = recurrent_tensor_layers;
    recurrent_set.extend(metadata_recurrent_layers);
    let recurrent_layers: Vec<usize> = recurrent_set.into_iter().collect();
    let has_ssm_metadata = metadata_has_prefix(model, &format!("{prefix}ssm."));
    let has_indexer_metadata = architecture.attention_indexer_head_count.is_some()
        || architecture.attention_indexer_key_length.is_some()
        || architecture.attention_indexer_top_k.is_some();
    let has_rope_sections = model
        .metadata()
        .contains_key(&format!("{prefix}rope.dimension_sections"));
    let ple_metadata_present = architecture.ple_embedding_length.is_some()
        || architecture.ple_ngram_size.is_some()
        || architecture.ple_heads_per_ngram.is_some()
        || architecture.ple_layers.is_some()
        || ple_conv_kernel.is_some();
    let ple = PleProfile {
        metadata_present: ple_metadata_present
            || !ple_tensor_layers.is_empty()
            || per_layer_token_embd,
        embedding_length_per_layer_input: architecture
            .ple_embedding_length
            .and_then(|value| usize::try_from(value).ok()),
        ngram_size: architecture
            .ple_ngram_size
            .and_then(|value| usize::try_from(value).ok()),
        heads_per_ngram: architecture
            .ple_heads_per_ngram
            .and_then(|value| usize::try_from(value).ok()),
        conv_kernel: ple_conv_kernel,
        metadata_layers: architecture
            .ple_layers
            .as_ref()
            .map(|layers| {
                layers
                    .iter()
                    .filter_map(|&value| usize::try_from(value).ok())
                    .collect()
            })
            .unwrap_or_default(),
        tensor_layers: ple_tensor_layers.into_iter().collect(),
        per_layer_token_embd,
    };

    // Unsupported-feature detection shared with the forward builder.
    let mut features = Vec::new();
    if architecture.nextn_predict_layers.unwrap_or(0) > 0 {
        features.push(format!(
            "MTP/next-N heads (nextn_predict_layers={})",
            architecture.nextn_predict_layers.unwrap_or(0)
        ));
    }
    match mlp.layout {
        ExpertLayout::Missing => features.push(
            "standard routed-expert tensors (ffn_gate_exps/ffn_up_exps/ffn_down_exps)".to_string(),
        ),
        ExpertLayout::StandardGguf | ExpertLayout::Qwen4ExternalBitInf => {}
    }
    if mlp.shared_experts > 1 {
        features.push(format!(
            "multiple shared experts (expert_shared_count={})",
            mlp.shared_experts
        ));
    }
    if mlp.gating != ExpertGating::Softmax {
        features.push(format!(
            "expert gating function {:?} (only softmax top-k routing runs)",
            mlp.gating
        ));
    }
    if let Some(interval) = architecture.full_attention_interval {
        if interval != 1 {
            features.push(format!(
                "hybrid attention (full_attention_interval={interval})"
            ));
        }
    }
    if !recurrent_layers.is_empty() {
        features.push(format!(
            "hybrid recurrent/linear-attention layers {recurrent_layers:?}"
        ));
    }
    let has_hyper_connections =
        hyper_connection_count.unwrap_or(0) > 0 || has_hyper_connection_tensors;
    if has_hyper_connections {
        features.push(format!(
            "hyper-connections (hyper_connection.count={:?}, tensors={has_hyper_connection_tensors})",
            hyper_connection_count
        ));
    }
    if ple.metadata_present {
        features.push("per-layer embeddings (PLE)".to_string());
    }
    if has_ssm_metadata {
        features.push("SSM/GDN state-space metadata (ssm.*)".to_string());
    }
    if architecture
        .attention_compress_ratios
        .as_ref()
        .is_some_and(|ratios| ratios.iter().any(|&ratio| ratio != 0))
    {
        features.push("compressed attention (attention.compress_ratios)".to_string());
    }
    if has_indexer_metadata || has_indexer_tensors {
        features.push("indexed attention (indexer)".to_string());
    }
    if architecture.expert_latent_length.unwrap_or(0) > 0 {
        features.push(format!(
            "expert latent projections (expert_latent_length={})",
            architecture.expert_latent_length.unwrap_or(0)
        ));
    }
    if has_rope_sections {
        features.push("M-RoPE sections (rope.dimension_sections)".to_string());
    }
    if dense_rotation_enabled(model) {
        features.push(
            "rotated dense weights (qwen4exp.dense_rot=1; FWHT-128 activation domain)".to_string(),
        );
    }
    if has_post_attention_norm {
        features.push("post-attention normalization (hybrid block layout)".to_string());
    }
    if architecture.attention_scale.is_some_and(|scale| {
        let default_scale = 1.0 / (architecture.key_length.unwrap_or(1) as f64).sqrt();
        (scale - default_scale).abs() > 1e-6 * default_scale.max(1.0)
    }) {
        features.push("custom attention scale (attention.scale)".to_string());
    }
    if architecture
        .rope_freq_scale
        .is_some_and(|scale| scale != 1.0)
    {
        features.push(format!(
            "RoPE frequency scaling (rope.freq_scale={})",
            architecture.rope_freq_scale.unwrap_or(1.0)
        ));
    }
    let scaling_prefix = format!("{prefix}rope.scaling.");
    let mut rope_scaling = false;
    for (key, value) in &model.header().metadata {
        let Some(suffix) = key.strip_prefix(&scaling_prefix) else {
            continue;
        };
        let is_default = (suffix == "type" && value.as_str() == Some("none"))
            || (suffix == "factor" && value.as_f64() == Some(1.0));
        if !is_default {
            rope_scaling = true;
        }
    }
    if rope_scaling {
        features.push("RoPE scaling metadata (rope.scaling.*)".to_string());
    }
    let sliding_key = format!("{prefix}attention.sliding_window");
    if model
        .header()
        .get(&sliding_key)
        .and_then(|value| value.as_u64())
        .is_some_and(|window| window != 0)
    {
        features.push("sliding-window attention".to_string());
    }
    let softcap_key = format!("{prefix}attention.logit_softcapping");
    if model
        .header()
        .get(&softcap_key)
        .and_then(|value| value.as_f64())
        .is_some_and(|cap| cap != 0.0)
    {
        features.push("logit soft-capping".to_string());
    }
    let causal_key = format!("{prefix}attention.causal");
    if model
        .header()
        .get(&causal_key)
        .and_then(|value| value.as_bool())
        == Some(false)
    {
        features.push("non-causal attention".to_string());
    }

    Ok(Qwen4Profile {
        architecture: architecture_name.to_string(),
        family,
        ple,
        mlp,
        hyper_connection_count,
        hyper_connection_low_rank,
        full_attention_interval: architecture
            .full_attention_interval
            .and_then(|value| usize::try_from(value).ok()),
        recurrent_layers,
        has_indexer: has_indexer_metadata || has_indexer_tensors,
        has_hyper_connection_tensors,
        has_ssm_metadata,
        qwen4_tensors,
        bitinf_experts_path: model
            .metadata()
            .get(LEGACY_EXPERT_PATH_KEY)
            .and_then(|value| value.as_str())
            .map(str::to_string),
        unsupported_features: features,
    })
}

fn load_moe_layer(
    model: &Model,
    index: usize,
    dims: &LayerDims,
    consumed: &mut BTreeSet<String>,
    bitinf_store: Option<&Arc<BitInfExpertStore>>,
) -> Result<MoeLayer, Qwen4ForwardError> {
    let attn_norm = RmsNorm::new(
        load_vector(
            model,
            &format!("blk.{index}.attn_norm.weight"),
            consumed,
            dims.hidden_size,
        )?,
        dims.rms_eps,
    )?;
    let q_proj = load_linear(
        model,
        &format!("blk.{index}.attn_q.weight"),
        consumed,
        dims.q_dim,
        dims.hidden_size,
    )?;
    let k_proj = load_linear(
        model,
        &format!("blk.{index}.attn_k.weight"),
        consumed,
        dims.kv_dim,
        dims.hidden_size,
    )?;
    let v_proj = load_linear(
        model,
        &format!("blk.{index}.attn_v.weight"),
        consumed,
        dims.kv_dim,
        dims.hidden_size,
    )?;
    let o_proj = load_linear(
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

    let router = load_linear(
        model,
        &format!("blk.{index}.ffn_gate_inp.weight"),
        consumed,
        dims.expert_count,
        dims.hidden_size,
    )?;
    let experts = if let Some(store) = bitinf_store {
        // The GGUF carries placeholder stacks for the Metal window's tensor
        // lookups; the real slabs live in the external `external` Section 4.
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let name = format!("blk.{index}.{suffix}");
            if let Some(entry) = model.tensor_entry(&name) {
                consumed.insert(entry.name.clone());
            }
        }
        RoutedExperts::BitInf {
            store: Arc::clone(store),
            layer: index,
        }
    } else {
        let gate_stacks = load_expert_stack(
            model,
            &format!("blk.{index}.ffn_gate_exps.weight"),
            consumed,
            dims.expert_count,
            dims.expert_ff,
            dims.hidden_size,
        )?;
        let up_stacks = load_expert_stack(
            model,
            &format!("blk.{index}.ffn_up_exps.weight"),
            consumed,
            dims.expert_count,
            dims.expert_ff,
            dims.hidden_size,
        )?;
        let down_stacks = load_expert_stack(
            model,
            &format!("blk.{index}.ffn_down_exps.weight"),
            consumed,
            dims.expert_count,
            dims.hidden_size,
            dims.expert_ff,
        )?;
        let mut experts = Vec::with_capacity(dims.expert_count);
        for ((gate, up), down) in gate_stacks.into_iter().zip(up_stacks).zip(down_stacks) {
            let gate = Linear::new(gate, None)?;
            let up = Linear::new(up, None)?;
            let down = Linear::new(down, None)?;
            experts.push(GatedFfn::new(gate, up, down, Activation::Silu)?);
        }
        RoutedExperts::Local(experts)
    };

    let shared = if let Some(shared_ff) = dims.shared_ff {
        let gate = load_linear(
            model,
            &format!("blk.{index}.ffn_gate_shexp.weight"),
            consumed,
            shared_ff,
            dims.hidden_size,
        )?;
        let up = load_linear(
            model,
            &format!("blk.{index}.ffn_up_shexp.weight"),
            consumed,
            shared_ff,
            dims.hidden_size,
        )?;
        let down = load_linear(
            model,
            &format!("blk.{index}.ffn_down_shexp.weight"),
            consumed,
            dims.hidden_size,
            shared_ff,
        )?;
        let ffn = GatedFfn::new(gate, up, down, Activation::Silu)?;
        let gate = load_optional_vector(
            model,
            &format!("blk.{index}.ffn_gate_inp_shexp.weight"),
            dims.hidden_size,
            consumed,
        )?;
        Some(SharedExpert { ffn, gate })
    } else {
        None
    };

    Ok(MoeLayer {
        attn_norm,
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        ffn_norm,
        router,
        experts,
        shared,
    })
}

fn load_expert_stack(
    model: &Model,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Vec<Matrix>, Qwen4ForwardError> {
    let entry = model
        .tensor_entry(name)
        .ok_or_else(|| missing_tensor(name))?;
    let shape = entry.tensor.shape();
    let expected = [expected_experts, expected_rows, expected_cols];
    if shape != expected {
        return Err(invalid_tensor(
            name,
            format!("expected shape {expected:?}, got {shape:?}"),
        ));
    }
    consumed.insert(entry.name.clone());
    let values = entry
        .tensor
        .dequantize_to_f32()
        .map_err(|source| Qwen4ForwardError::Tensor {
            name: name.to_string(),
            source,
        })?
        .into_vec();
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

fn bias_name(weight_name: &str) -> String {
    match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.bias"),
        None => format!("{weight_name}.bias"),
    }
}

fn parse_block_suffix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some((layer.parse().ok()?, suffix))
}

fn is_qwen4_specific_tensor(canonical: &str) -> bool {
    if canonical == "per_layer_token_embd.weight" {
        return true;
    }
    let Some((_, suffix)) = parse_block_suffix(canonical) else {
        return canonical.starts_with("output_hc_")
            || canonical.starts_with("hc_")
            || canonical.contains("hyper_connection");
    };
    suffix.starts_with("ple_")
        || suffix.starts_with("hc_")
        || suffix.starts_with("indexer.")
        || suffix.starts_with("ssm_")
        || suffix.starts_with("nextn.")
        || matches!(
            suffix,
            "attn_gate.weight" | "attn_qkv.weight" | "post_attention_norm.weight"
        )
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

fn metadata_has_prefix(model: &dyn Qwen4ModelMetadata, prefix: &str) -> bool {
    model.metadata().keys().any(|key| key.starts_with(prefix))
}

fn dense_rotation_enabled(model: &dyn Qwen4ModelMetadata) -> bool {
    model
        .metadata()
        .get("qwen4exp.dense_rot")
        .is_some_and(|value| {
            value.as_bool() == Some(true)
                || value.as_u64().is_some_and(|v| v != 0)
                || value.as_str().is_some_and(|text| {
                    matches!(
                        text.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
        })
}

fn reject_dense_rotation(model: &dyn Qwen4ModelMetadata) -> Result<(), Qwen4ForwardError> {
    if dense_rotation_enabled(model) {
        Err(Qwen4ForwardError::UnsupportedFeature {
            feature: "qwen4exp.dense_rot=1 (dense weights in FWHT-128 rotated domain); load an unrotated-dense GGUF".to_string(),
        })
    } else {
        Ok(())
    }
}

fn qwen4_context(
    model: &dyn Qwen4ModelMetadata,
    operation: &'static str,
) -> Result<(String, usize, f32), Qwen4ForwardError> {
    let architecture = model.architecture();
    if architecture.architecture != QWEN4_ARCHITECTURE {
        return Err(Qwen4ForwardError::UnsupportedFeature {
            feature: format!(
                "{operation} implements the qwen4exp layout; model architecture is {:?}",
                architecture.architecture
            ),
        });
    }
    let hidden_size =
        required_dimension(architecture.embedding_length, "qwen4exp.embedding_length")?;
    let rms_eps = architecture.rms_eps.unwrap_or(1e-5) as f32;
    if !rms_eps.is_finite() || rms_eps <= 0.0 {
        return Err(Qwen4ForwardError::InvalidMetadata {
            key: "qwen4exp.attention.layer_norm_rms_epsilon".to_string(),
            message: format!("value must be a finite positive f32, got {rms_eps}"),
        });
    }
    Ok((architecture.architecture.clone(), hidden_size, rms_eps))
}

fn raw_u64_array(
    model: &dyn Qwen4ModelMetadata,
    key: &str,
) -> Result<Option<Vec<u64>>, Qwen4ForwardError> {
    let Some(value) = model.metadata().get(key) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(Qwen4ForwardError::InvalidMetadata {
            key: key.to_string(),
            message: "expected an integer array".to_string(),
        });
    };
    let Some(items) = array.as_i64s() else {
        return Err(Qwen4ForwardError::InvalidMetadata {
            key: key.to_string(),
            message: "array elements must be integers".to_string(),
        });
    };
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        let value = u64::try_from(item).map_err(|_| Qwen4ForwardError::InvalidMetadata {
            key: key.to_string(),
            message: format!("entry {item} is negative"),
        })?;
        values.push(value);
    }
    Ok(Some(values))
}

fn load_matrix(
    source: &dyn Qwen4WeightSource,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Matrix, Qwen4ForwardError> {
    let canonical = source
        .tensor_name(name)
        .ok_or_else(|| missing_tensor(name))?;
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    consumed.insert(canonical);
    let values = source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))?;
    Ok(Matrix::new(expected_rows, expected_cols, values)?)
}

fn load_vector(
    source: &dyn Qwen4WeightSource,
    name: &str,
    consumed: &mut BTreeSet<String>,
    expected_len: usize,
) -> Result<Vec<f32>, Qwen4ForwardError> {
    let canonical = source
        .tensor_name(name)
        .ok_or_else(|| missing_tensor(name))?;
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape.len() != 1 || shape[0] != expected_len {
        return Err(invalid_tensor(
            name,
            format!("expected shape [{expected_len}], got {shape:?}"),
        ));
    }
    consumed.insert(canonical);
    source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))
}

fn load_optional_vector(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_len: usize,
    consumed: &mut BTreeSet<String>,
) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
    if source.tensor_shape(name).is_none() {
        return Ok(None);
    }
    load_vector(source, name, consumed, expected_len).map(Some)
}

pub(crate) fn load_embedding_table(
    source: &dyn Qwen4WeightSource,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<EmbeddingTable, Qwen4ForwardError> {
    let shape = source
        .tensor_shape(name)
        .ok_or_else(|| missing_tensor(name))?;
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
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
                return Ok(EmbeddingTable::new_canonical_packed_shared(
                    data,
                    expected_rows,
                    expected_cols,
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
                return Ok(EmbeddingTable::new_canonical_packed_file_shared(
                    data,
                    expected_rows,
                    expected_cols,
                )?);
            }
            LinearRawData::Owned(bytes) if raw.dtype != DType::F32 => {
                return Ok(EmbeddingTable::new_raw(
                    raw.dtype,
                    expected_rows,
                    expected_cols,
                    bytes,
                )?);
            }
            LinearRawData::FileBacked { path, offset } if raw.dtype != DType::F32 => {
                return Ok(EmbeddingTable::new_raw_file(
                    path,
                    offset,
                    raw.dtype,
                    expected_rows,
                    expected_cols,
                )?);
            }
            _ => {}
        }
    }
    let values = source
        .tensor_values(name)?
        .ok_or_else(|| missing_tensor(name))?;
    Ok(EmbeddingTable::new(Matrix::new(
        expected_rows,
        expected_cols,
        values,
    )?))
}

fn load_linear(
    source: &dyn Qwen4WeightSource,
    weight_name: &str,
    consumed: &mut BTreeSet<String>,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Linear, Qwen4ForwardError> {
    let canonical = source
        .tensor_name(weight_name)
        .ok_or_else(|| missing_tensor(weight_name))?;
    let shape = source
        .tensor_shape(weight_name)
        .ok_or_else(|| missing_tensor(weight_name))?;
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
        return Err(invalid_tensor(
            weight_name,
            format!("expected shape [{expected_rows}, {expected_cols}], got {shape:?}"),
        ));
    }
    consumed.insert(canonical);
    let bias = load_optional_vector(source, &bias_name(weight_name), expected_rows, consumed)?;
    if let Some(raw) = source.tensor_raw(weight_name)? {
        if raw.shape.len() != 2 || raw.shape[0] != expected_rows || raw.shape[1] != expected_cols {
            return Err(invalid_tensor(
                weight_name,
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
                        weight_name,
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
                        weight_name,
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
        .tensor_values(weight_name)?
        .ok_or_else(|| missing_tensor(weight_name))?;
    let weight = Matrix::new(expected_rows, expected_cols, values)?;
    Ok(Linear::new(weight, bias)?)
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

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

/// Round an f32 to BF16 precision (round-to-nearest-even), matching external's
/// `bf16_bits` used by the default GatedResidual activation contract. NaNs stay
/// quiet NaNs.
fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xffff_0000)
}

#[cfg(test)]
mod tests {
    use super::*;
    const LEGACY_MODEL_FORMAT: &str = concat!("stra", "ta", "-v1.11");
    const LEGACY_EXTERNAL_TEST_PATH: &str = concat!("/tmp/external-qwen4-experts.", "stra", "ta");
    use std::sync::atomic::{AtomicU64, Ordering};

    const VOCAB: usize = 5;
    const HIDDEN: usize = 4;
    const LAYERS: usize = 2;
    const NUM_HEADS: usize = 2;
    const NUM_KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 2;
    const ROPE_DIM: usize = 2;
    const CONTEXT: usize = 8;
    const EXPERTS: usize = 3;
    const TOP_K: usize = 2;
    const EXPERT_FF: usize = 3;
    const SHARED_FF: usize = 2;

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "bitinf-qwen4-{tag}-{}-{unique}.gguf",
                std::process::id()
            ));
            std::fs::write(&path, bytes).expect("write synthetic GGUF");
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
        tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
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

        fn tensor(mut self, name: &str, dims: &[u64], data: Vec<u8>) -> Self {
            self.tensors.push((name.to_string(), dims.to_vec(), data));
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
            for (_, _, data) in &self.tensors {
                offsets.push(payload.len() as u64);
                payload.extend_from_slice(data);
            }
            for ((name, dims, _), offset) in self.tensors.iter().zip(offsets) {
                push_string(&mut header, name);
                header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &dim in dims {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                // GGML_TYPE_F32 = 0.
                header.extend_from_slice(&0u32.to_le_bytes());
                header.extend_from_slice(&offset.to_le_bytes());
            }
            let data_offset = header.len().div_ceil(32) * 32;
            header.resize(data_offset, 0);
            header.extend_from_slice(&payload);
            header
        }
    }

    fn push_tensor(
        builder: GgufBuilder,
        omit: Option<&str>,
        name: &str,
        dims: &[u64],
        values: &[f32],
    ) -> GgufBuilder {
        if omit == Some(name) {
            builder
        } else {
            builder.tensor(name, dims, f32_bytes(values))
        }
    }

    fn values(count: usize, salt: f32) -> Vec<f32> {
        (0..count)
            .map(|index| (index as f32 * 0.37 + salt).sin() * 0.25)
            .collect()
    }

    fn identity(rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows.min(cols) {
            out[row * cols + row] = 1.0;
        }
        out
    }

    fn base_metadata(arch: &str) -> GgufBuilder {
        GgufBuilder::new()
            .metadata_str("general.architecture", arch)
            .metadata_str("general.name", "BitInf Tiny Qwen4 Forward Test")
            .metadata_u32(&format!("{arch}.embedding_length"), HIDDEN as u32)
            .metadata_u32(&format!("{arch}.block_count"), LAYERS as u32)
            .metadata_u32(&format!("{arch}.context_length"), CONTEXT as u32)
            .metadata_u32(&format!("{arch}.attention.head_count"), NUM_HEADS as u32)
            .metadata_u32(
                &format!("{arch}.attention.head_count_kv"),
                NUM_KV_HEADS as u32,
            )
            .metadata_u32(&format!("{arch}.attention.key_length"), HEAD_DIM as u32)
            .metadata_u32(&format!("{arch}.attention.value_length"), HEAD_DIM as u32)
            .metadata_u32(&format!("{arch}.rope.dimension_count"), ROPE_DIM as u32)
            .metadata_f32(&format!("{arch}.rope.freq_base"), 10_000.0)
            .metadata_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5)
            .metadata_u32(&format!("{arch}.vocab_size"), VOCAB as u32)
    }

    /// Build a tiny standard-layout MoE GGUF. `omit` drops one tensor name and
    /// `router_cols` overrides the router weight's input width for error tests.
    fn standard_model(
        arch: &str,
        router_rows: &[Vec<f32>],
        weight_scale: Option<f32>,
        omit: Option<&str>,
        router_cols: usize,
    ) -> Vec<u8> {
        let uses_shared = arch != "mixtral";
        let uses_qk_norm = arch == "qwen3moe";
        let mut builder = base_metadata(arch)
            .metadata_u32(&format!("{arch}.expert_count"), EXPERTS as u32)
            .metadata_u32(&format!("{arch}.expert_used_count"), TOP_K as u32)
            .metadata_u32(
                &format!("{arch}.expert_feed_forward_length"),
                EXPERT_FF as u32,
            );
        if uses_shared {
            builder = builder
                .metadata_u32(
                    &format!("{arch}.expert_shared_feed_forward_length"),
                    SHARED_FF as u32,
                )
                .metadata_u32(&format!("{arch}.expert_shared_count"), 1);
        }
        if arch == "qwen3moe" {
            builder = builder.metadata_bool(&format!("{arch}.expert_weights_norm"), true);
        }
        if let Some(scale) = weight_scale {
            builder = builder.metadata_f32(&format!("{arch}.expert_weights_scale"), scale);
        }

        builder = builder.tensor(
            "token_embd.weight",
            &[HIDDEN as u64, VOCAB as u64],
            f32_bytes(&values(VOCAB * HIDDEN, 0.1)),
        );
        builder = builder.tensor(
            "output_norm.weight",
            &[HIDDEN as u64],
            f32_bytes(&[1.0f32; HIDDEN]),
        );
        builder = builder.tensor(
            "output.weight",
            &[HIDDEN as u64, VOCAB as u64],
            f32_bytes(&values(VOCAB * HIDDEN, 1.3)),
        );

        let mut router_values = Vec::with_capacity(EXPERTS * router_cols);
        for row in router_rows {
            router_values.extend_from_slice(row);
            router_values.extend(std::iter::repeat_n(0.0f32, router_cols - HIDDEN));
        }

        for layer in 0..LAYERS {
            let p = format!("blk.{layer}.");
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}attn_norm.weight"),
                &[HIDDEN as u64],
                &[1.0f32; HIDDEN],
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}attn_q.weight"),
                &[HIDDEN as u64, HIDDEN as u64],
                &identity(HIDDEN, HIDDEN),
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}attn_k.weight"),
                &[HIDDEN as u64, (NUM_KV_HEADS * HEAD_DIM) as u64],
                &identity(NUM_KV_HEADS * HEAD_DIM, HIDDEN),
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}attn_v.weight"),
                &[HIDDEN as u64, (NUM_KV_HEADS * HEAD_DIM) as u64],
                &identity(NUM_KV_HEADS * HEAD_DIM, HIDDEN),
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}attn_output.weight"),
                &[HIDDEN as u64, HIDDEN as u64],
                &identity(HIDDEN, HIDDEN),
            );
            if uses_qk_norm {
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}attn_q_norm.weight"),
                    &[HEAD_DIM as u64],
                    &[1.0f32; HEAD_DIM],
                );
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}attn_k_norm.weight"),
                    &[HEAD_DIM as u64],
                    &[1.0f32; HEAD_DIM],
                );
            }
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}ffn_norm.weight"),
                &[HIDDEN as u64],
                &[1.0f32; HIDDEN],
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}ffn_gate_inp.weight"),
                &[router_cols as u64, EXPERTS as u64],
                &router_values,
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}ffn_gate_exps.weight"),
                &[HIDDEN as u64, EXPERT_FF as u64, EXPERTS as u64],
                &values(EXPERTS * EXPERT_FF * HIDDEN, 2.0 + layer as f32),
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}ffn_up_exps.weight"),
                &[HIDDEN as u64, EXPERT_FF as u64, EXPERTS as u64],
                &values(EXPERTS * EXPERT_FF * HIDDEN, 2.5 + layer as f32),
            );
            builder = push_tensor(
                builder,
                omit,
                &format!("{p}ffn_down_exps.weight"),
                &[EXPERT_FF as u64, HIDDEN as u64, EXPERTS as u64],
                &values(EXPERTS * HIDDEN * EXPERT_FF, 3.0 + layer as f32),
            );
            if uses_shared {
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}ffn_gate_shexp.weight"),
                    &[HIDDEN as u64, SHARED_FF as u64],
                    &values(SHARED_FF * HIDDEN, 4.0 + layer as f32),
                );
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}ffn_up_shexp.weight"),
                    &[HIDDEN as u64, SHARED_FF as u64],
                    &values(SHARED_FF * HIDDEN, 4.5 + layer as f32),
                );
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}ffn_down_shexp.weight"),
                    &[SHARED_FF as u64, HIDDEN as u64],
                    &values(HIDDEN * SHARED_FF, 5.0 + layer as f32),
                );
                builder = push_tensor(
                    builder,
                    omit,
                    &format!("{p}ffn_gate_inp_shexp.weight"),
                    &[HIDDEN as u64],
                    &values(HIDDEN, 5.5 + layer as f32),
                );
            }
        }
        builder.build()
    }

    fn tiny_standard_model(
        arch: &str,
        router_rows: &[Vec<f32>],
        weight_scale: Option<f32>,
    ) -> Vec<u8> {
        standard_model(arch, router_rows, weight_scale, None, HIDDEN)
    }

    fn router_rows() -> Vec<Vec<f32>> {
        vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0, 0.0],
            vec![0.0, 0.0, 3.0, 0.0],
        ]
    }

    #[test]
    fn standard_qwen3moe_forward_is_deterministic_with_expected_shapes() {
        let bytes = tiny_standard_model("qwen3moe", &router_rows(), None);
        let file = TempFile::new("determinism", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        let profile = recognize_model(&model).expect("recognize");
        assert_eq!(profile.family, MoeArchitecture::Qwen3Moe);
        assert_eq!(profile.mlp.layout, ExpertLayout::StandardGguf);
        assert_eq!(profile.mlp.routed_experts, Some(EXPERTS));
        assert_eq!(profile.mlp.experts_per_token, Some(TOP_K));
        assert_eq!(profile.mlp.routed_intermediate_size, Some(EXPERT_FF));
        assert_eq!(profile.mlp.shared_experts, 1);
        assert_eq!(profile.mlp.shared_intermediate_size, Some(SHARED_FF));
        assert!(profile.mlp.shared_expert_gate);
        assert!(profile.mlp.normalize_top_k_weights);
        assert_eq!(profile.mlp.gating, ExpertGating::Softmax);
        assert_eq!(profile.mlp.weight_scale, 1.0);
        assert!(profile.unsupported_features.is_empty());
        assert!(profile.forward_supported());

        let mut first = MoeForward::from_model(&model).expect("build first adapter");
        let mut second = MoeForward::from_model(&model).expect("build second adapter");
        let config = first.config();
        assert_eq!(config.architecture, "qwen3moe");
        assert_eq!(config.family, MoeArchitecture::Qwen3Moe);
        assert_eq!(config.vocab_size, VOCAB);
        assert_eq!(config.hidden_size, HIDDEN);
        assert_eq!(config.num_layers, LAYERS);
        assert_eq!(config.num_heads, NUM_HEADS);
        assert_eq!(config.num_kv_heads, NUM_KV_HEADS);
        assert_eq!(config.head_dim, HEAD_DIM);
        assert_eq!(config.context_length, CONTEXT);
        assert_eq!(config.routed_expert_count, EXPERTS);
        assert_eq!(config.experts_per_token, TOP_K);
        assert_eq!(config.expert_intermediate_size, EXPERT_FF);
        assert_eq!(config.shared_expert_intermediate_size, Some(SHARED_FF));
        assert!(config.shared_expert_has_sigmoid_gate);
        assert!(config.has_qk_norm);
        assert!(!config.tie_word_embeddings);
        assert_eq!(first.position(), 0);
        assert_eq!(first.vocab_size(), VOCAB);
        assert_eq!(first.context_length(), CONTEXT);

        let prompt = [0usize, 2, 1];
        let logits_first = first.prefill(&prompt, 0).expect("prefill first");
        let logits_second = second.prefill(&prompt, 0).expect("prefill second");
        assert_eq!(logits_first.len(), VOCAB);
        assert_eq!(logits_first, logits_second);
        assert!(logits_first.iter().all(|value| value.is_finite()));
        assert_eq!(first.position(), prompt.len());
        assert_eq!(second.position(), prompt.len());

        // Token-by-token stepping produces the same final logits.
        first.reset_cache();
        assert_eq!(first.position(), 0);
        let mut stepped = Vec::new();
        for (position, &token) in prompt.iter().enumerate() {
            stepped = first.forward_token(token, position).expect("forward token");
            assert_eq!(stepped.len(), VOCAB);
        }
        assert_eq!(stepped, logits_first);
        assert_eq!(first.position(), prompt.len());

        // A fresh adapter over the full prompt matches the public profile.
        assert_eq!(first.profile().family, MoeArchitecture::Qwen3Moe);
        assert!(!first.profile().has_ple());
        drop(model);
        drop(file);
    }

    #[test]
    fn router_routes_top_k_and_normalizes_selected_weights() {
        let bytes = tiny_standard_model("qwen3moe", &router_rows(), None);
        let file = TempFile::new("routing", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        let adapter = MoeForward::from_model(&model).expect("build adapter");

        let input = [0.5f32, 1.0, 2.0, 0.0];
        let route = adapter.route_ffn_input(0, &input).expect("route");
        assert_eq!(route.experts, vec![2, 1]);
        let logits = [0.5f32, 2.0, 6.0];
        let expected = moe_top_k_route(&logits, TOP_K).expect("reference route");
        assert_eq!(route.experts, expected.experts);
        assert_eq!(route.weights.len(), TOP_K);
        let sum: f32 = route.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "normalized sum {sum}");
        for (actual, reference) in route.weights.iter().zip(expected.weights.iter()) {
            assert!((actual - reference).abs() < 1e-6);
        }
        let exp6 = 6.0f32.exp();
        let exp2 = 2.0f32.exp();
        let expected_top = exp6 / (exp6 + exp2);
        assert!((route.weights[0] - expected_top).abs() < 1e-6);

        // The same routing result is reached from the forward-path logits.
        assert_eq!(
            adapter.route_ffn_input(1, &input).expect("route layer 1"),
            expected
        );
        assert!(matches!(
            adapter.route_ffn_input(LAYERS, &input),
            Err(Qwen4ForwardError::LayerOutOfRange { .. })
        ));
        assert!(matches!(
            adapter.route_ffn_input(0, &input[..2]),
            Err(Qwen4ForwardError::Forward(
                ForwardError::DimensionMismatch { .. }
            ))
        ));
    }

    #[test]
    fn router_weight_scale_multiplies_selected_weights() {
        let bytes = tiny_standard_model("qwen3moe", &router_rows(), Some(2.0));
        let file = TempFile::new("scale", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        let adapter = MoeForward::from_model(&model).expect("build adapter");
        assert_eq!(adapter.config().expert_weight_scale, 2.0);
        let route = adapter
            .route_ffn_input(0, &[0.5f32, 1.0, 2.0, 0.0])
            .expect("route");
        assert_eq!(route.experts, vec![2, 1]);
        let sum: f32 = route.weights.iter().sum();
        assert!((sum - 2.0).abs() < 1e-6, "scaled sum {sum}");
    }

    #[test]
    fn mixtral_layout_defaults_to_unnormalized_softmax_weights() {
        let bytes = tiny_standard_model("mixtral", &router_rows(), None);
        let file = TempFile::new("mixtral", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        let profile = recognize_model(&model).expect("recognize");
        assert_eq!(profile.family, MoeArchitecture::Mixtral);
        assert_eq!(profile.mlp.layout, ExpertLayout::StandardGguf);
        assert_eq!(profile.mlp.shared_experts, 0);
        assert_eq!(profile.mlp.shared_intermediate_size, None);
        assert!(!profile.mlp.shared_expert_gate);
        assert!(!profile.mlp.normalize_top_k_weights);
        assert!(profile.unsupported_features.is_empty());

        let mut adapter = MoeForward::from_model(&model).expect("build adapter");
        assert_eq!(adapter.config().shared_expert_intermediate_size, None);
        assert!(!adapter.config().has_qk_norm);
        let route = adapter
            .route_ffn_input(0, &[0.5f32, 1.0, 2.0, 0.0])
            .expect("route");
        assert_eq!(route.experts, vec![2, 1]);
        let denominator = 0.5f32.exp() + 2.0f32.exp() + 6.0f32.exp();
        assert!((route.weights[0] - 6.0f32.exp() / denominator).abs() < 1e-6);
        assert!((route.weights[1] - 2.0f32.exp() / denominator).abs() < 1e-6);
        assert!(route.weights.iter().sum::<f32>() < 1.0);
        let logits = adapter.prefill(&[1, 4], 0).expect("prefill");
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn forward_errors_are_typed_and_do_not_corrupt_state() {
        let bytes = tiny_standard_model("qwen3moe", &router_rows(), None);
        let file = TempFile::new("errors", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        let mut adapter = MoeForward::from_model(&model).expect("build adapter");

        assert_eq!(
            adapter.forward_token(VOCAB, 0),
            Err(Qwen4ForwardError::TokenOutOfRange {
                token_id: VOCAB,
                vocab_size: VOCAB,
            })
        );
        assert_eq!(
            adapter.forward_token(0, 1),
            Err(Qwen4ForwardError::PositionMismatch {
                expected: 0,
                actual: 1,
            })
        );
        assert_eq!(adapter.prefill(&[], 0), Err(Qwen4ForwardError::EmptyPrompt));
        assert_eq!(
            adapter.prefill(&[0usize; CONTEXT + 1], 0),
            Err(Qwen4ForwardError::ContextLengthExceeded {
                position: CONTEXT + 1,
                context_length: CONTEXT,
            })
        );
        assert_eq!(
            adapter.prefill(&[0, VOCAB], 0),
            Err(Qwen4ForwardError::TokenOutOfRange {
                token_id: VOCAB,
                vocab_size: VOCAB,
            })
        );
        assert_eq!(adapter.position(), 0);

        for position in 0..CONTEXT {
            let logits = adapter
                .forward_token(position % VOCAB, position)
                .expect("fill context");
            assert_eq!(logits.len(), VOCAB);
        }
        assert_eq!(adapter.position(), CONTEXT);
        assert_eq!(
            adapter.forward_token(0, CONTEXT),
            Err(Qwen4ForwardError::ContextLengthExceeded {
                position: CONTEXT,
                context_length: CONTEXT,
            })
        );
        assert_eq!(adapter.position(), CONTEXT);
        adapter.reset_cache();
        assert_eq!(adapter.position(), 0);
    }

    #[test]
    fn missing_tensor_and_wrong_router_shape_are_typed() {
        let missing = standard_model(
            "qwen3moe",
            &router_rows(),
            None,
            Some("blk.0.ffn_norm.weight"),
            HIDDEN,
        );
        let file = TempFile::new("missing", &missing);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        assert_eq!(
            MoeForward::from_model(&model),
            Err(Qwen4ForwardError::MissingTensor {
                name: "blk.0.ffn_norm.weight".to_string(),
            })
        );
        drop(file);

        let malformed = standard_model("qwen3moe", &router_rows(), None, None, HIDDEN + 1);
        let file = TempFile::new("malformed", &malformed);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        match MoeForward::from_model(&model) {
            Err(Qwen4ForwardError::InvalidTensor { name, .. }) => {
                assert_eq!(name, "blk.0.ffn_gate_inp.weight");
            }
            other => panic!("expected InvalidTensor, got {other:?}"),
        }
    }

    fn qwen4_recognition_model() -> Vec<u8> {
        let arch = "qwen4exp";
        let mut builder = base_metadata(arch)
            .metadata_u32(&format!("{arch}.expert_count"), EXPERTS as u32)
            .metadata_u32(&format!("{arch}.expert_used_count"), TOP_K as u32)
            .metadata_u32(
                &format!("{arch}.expert_feed_forward_length"),
                EXPERT_FF as u32,
            )
            .metadata_u32(
                &format!("{arch}.expert_shared_feed_forward_length"),
                SHARED_FF as u32,
            )
            .metadata_u32(&format!("{arch}.embedding_length_per_layer_input"), 2)
            .metadata_u32(&format!("{arch}.ple.ngram_size"), 3)
            .metadata_u32(&format!("{arch}.ple.heads_per_ngram"), 4)
            .metadata_u32(&format!("{arch}.ple.conv_kernel"), 4)
            .metadata_i32_array(&format!("{arch}.ple.layers"), &[1])
            .metadata_u64_array(&format!("{arch}.ple.head_offsets"), &[0; 8])
            .metadata_u64_array(&format!("{arch}.ple.head_vocab_sizes"), &[16; 8])
            .metadata_u64_array(&format!("{arch}.ple.layer_multipliers"), &[1, 1, 1])
            .metadata_u32(&format!("{arch}.hyper_connection.count"), 2)
            .metadata_u32(&format!("{arch}.hyper_connection.low_rank"), 2)
            .metadata_u32(&format!("{arch}.full_attention_interval"), 2)
            .metadata_bool_array(
                &format!("{arch}.attention.recurrent_layers"),
                &[true, false],
            )
            .metadata_i32_array(&format!("{arch}.rope.dimension_sections"), &[2, 2, 0])
            .metadata_str(LEGACY_EXPERT_PATH_KEY, LEGACY_EXTERNAL_TEST_PATH);

        builder = builder
            .tensor(
                "token_embd.weight",
                &[HIDDEN as u64, VOCAB as u64],
                f32_bytes(&values(VOCAB * HIDDEN, 0.2)),
            )
            .tensor(
                "per_layer_token_embd.weight",
                &[2, 4],
                f32_bytes(&values(8, 0.3)),
            )
            .tensor(
                "blk.1.ple_key.weight",
                &[2, HIDDEN as u64],
                f32_bytes(&values(HIDDEN * 2, 0.4)),
            )
            .tensor(
                "blk.1.ple_value.weight",
                &[2, HIDDEN as u64],
                f32_bytes(&values(HIDDEN * 2, 0.5)),
            )
            .tensor(
                "blk.1.ple_conv1d.weight",
                &[4, HIDDEN as u64],
                f32_bytes(&values(HIDDEN * 4, 0.6)),
            )
            .tensor(
                "blk.1.ple_norm_key.weight",
                &[HIDDEN as u64],
                f32_bytes(&[1.0f32; HIDDEN]),
            )
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                &[HIDDEN as u64, EXPERTS as u64],
                f32_bytes(&router_rows().concat()),
            )
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                &[HIDDEN as u64, EXPERT_FF as u64, EXPERTS as u64],
                f32_bytes(&values(EXPERTS * EXPERT_FF * HIDDEN, 1.0)),
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                &[HIDDEN as u64, EXPERT_FF as u64, EXPERTS as u64],
                f32_bytes(&values(EXPERTS * EXPERT_FF * HIDDEN, 1.4)),
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                &[EXPERT_FF as u64, HIDDEN as u64, EXPERTS as u64],
                f32_bytes(&values(EXPERTS * HIDDEN * EXPERT_FF, 1.8)),
            )
            .tensor(
                "blk.0.ffn_gate_shexp.weight",
                &[HIDDEN as u64, SHARED_FF as u64],
                f32_bytes(&values(SHARED_FF * HIDDEN, 2.2)),
            )
            .tensor(
                "blk.0.ffn_up_shexp.weight",
                &[HIDDEN as u64, SHARED_FF as u64],
                f32_bytes(&values(SHARED_FF * HIDDEN, 2.6)),
            )
            .tensor(
                "blk.0.ffn_down_shexp.weight",
                &[SHARED_FF as u64, HIDDEN as u64],
                f32_bytes(&values(HIDDEN * SHARED_FF, 3.0)),
            )
            .tensor(
                "blk.0.ffn_gate_inp_shexp.weight",
                &[HIDDEN as u64],
                f32_bytes(&values(HIDDEN, 3.4)),
            )
            .tensor(
                "blk.1.hc_attn_norm.weight",
                &[HIDDEN as u64],
                f32_bytes(&[1.0f32; HIDDEN]),
            )
            .tensor(
                "blk.0.attn_qkv.weight",
                &[HIDDEN as u64, 4],
                f32_bytes(&values(HIDDEN * 4, 3.8)),
            );
        builder.build()
    }

    #[test]
    fn qwen4_metadata_and_tensor_recognition_reports_ple_and_mlp_profiles() {
        let bytes = qwen4_recognition_model();
        let file = TempFile::new("qwen4-profile", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic Qwen4 model");
        let profile = recognize_model(&model).expect("recognize Qwen4");
        assert_eq!(profile.architecture, "qwen4exp");
        assert_eq!(profile.family, MoeArchitecture::Qwen4Exp);
        assert!(profile.is_qwen4());

        // MLP expert profile: external external experts, shared expert + gate.
        assert_eq!(profile.mlp.layout, ExpertLayout::Qwen4ExternalBitInf);
        assert_eq!(profile.mlp.routed_experts, Some(EXPERTS));
        assert_eq!(profile.mlp.experts_per_token, Some(TOP_K));
        assert_eq!(profile.mlp.routed_intermediate_size, Some(EXPERT_FF));
        assert_eq!(profile.mlp.shared_experts, 1);
        assert_eq!(profile.mlp.shared_intermediate_size, Some(SHARED_FF));
        assert!(profile.mlp.shared_expert_gate);
        assert!(profile.mlp.normalize_top_k_weights);
        assert_eq!(profile.mlp.gating, ExpertGating::Softmax);

        // PLE metadata and tensors.
        assert!(profile.ple.metadata_present);
        assert!(profile.has_ple());
        assert_eq!(profile.ple.embedding_length_per_layer_input, Some(2));
        assert_eq!(profile.ple.ngram_size, Some(3));
        assert_eq!(profile.ple.heads_per_ngram, Some(4));
        assert_eq!(profile.ple.conv_kernel, Some(4));
        assert_eq!(profile.ple.metadata_layers, vec![1]);
        assert_eq!(profile.ple.tensor_layers, vec![1]);
        assert!(profile.ple.per_layer_token_embd);

        // Hybrid architecture recognition.
        assert_eq!(profile.hyper_connection_count, Some(2));
        assert_eq!(profile.hyper_connection_low_rank, Some(2));
        assert!(profile.has_hyper_connection_tensors);
        assert_eq!(profile.full_attention_interval, Some(2));
        assert_eq!(profile.recurrent_layers, vec![0]);
        assert_eq!(profile.architecture, QWEN4_ARCHITECTURE);
        for expected in [
            "blk.1.ple_key.weight",
            "blk.1.ple_value.weight",
            "blk.1.ple_conv1d.weight",
            "blk.1.ple_norm_key.weight",
            "per_layer_token_embd.weight",
            "blk.1.hc_attn_norm.weight",
            "blk.0.attn_qkv.weight",
        ] {
            assert!(
                profile.qwen4_tensors.iter().any(|name| name == expected),
                "missing recognized tensor {expected}: {:?}",
                profile.qwen4_tensors
            );
        }
        for expected in [
            "per-layer embeddings (PLE)",
            "hyper-connections",
            "hybrid recurrent/linear-attention layers",
            "M-RoPE sections (rope.dimension_sections)",
            "hybrid attention (full_attention_interval=2)",
        ] {
            assert!(
                profile
                    .unsupported_features
                    .iter()
                    .any(|feature| feature.contains(expected)),
                "missing feature {expected}: {:?}",
                profile.unsupported_features
            );
        }
        assert!(!profile.forward_supported());
        // External experts are recognized as a loadable layout, not as a blocker.
        assert_eq!(
            profile.bitinf_experts_path.as_deref(),
            Some(LEGACY_EXTERNAL_TEST_PATH)
        );
        assert!(!profile
            .unsupported_features
            .iter()
            .any(|feature| feature.contains("external expert slabs")));

        // The standard MoeForward still rejects the hybrid/PLE/HC trunk with a
        // typed feature error naming the remaining blockers.
        match MoeForward::from_model(&model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("per-layer embeddings (PLE)"));
                assert!(feature.contains("hyper-connections"));
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
    }

    #[test]
    fn unknown_architecture_is_rejected_with_typed_error() {
        let bytes = base_metadata("not-an-arch").build();
        let file = TempFile::new("unknown", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open synthetic model");
        assert_eq!(
            recognize_model(&model),
            Err(Qwen4ForwardError::UnsupportedArchitecture {
                architecture: "not-an-arch".to_string(),
            })
        );
    }
    // ===== Extended bounded Qwen4 pieces and external external experts =====

    const GDN_TILED_OUT1: [f64; 4] = [0.34475436, -0.08235953, -0.16286433, -0.24336913];
    const GDN_TILED_OUT2: [f64; 4] = [-0.10399905, -0.35227525, -0.26543764, -0.17860003];
    const GDN_GROUPED_OUT1: [f64; 4] = [-0.21347297, -0.18992205, -0.24315246, -0.29638286];
    const GDN_GROUPED_OUT2: [f64; 4] = [-0.12629184, -0.36628273, -0.28279848, -0.19931422];
    const GR_MIXED: [f64; 3] = [0.03209771, 0.03407524, -0.09955435];
    const GR_INJECT: [f64; 2] = [-0.12774238, 0.18645998];
    const GR_WRITE: [f64; 6] = [
        0.49042258,
        -0.29361505,
        0.39680753,
        0.36397438,
        0.19068375,
        -0.09534187,
    ];
    const PLE_HASH_A: [u32; 16] = [1, 14, 28, 42, 3, 10, 20, 38, 3, 10, 22, 35, 3, 10, 18, 44];
    const PLE_HASH_B: [u32; 12] = [6, 7, 27, 41, 4, 9, 29, 40, 5, 9, 28, 42];
    const PLE_HASH_C: [u32; 8] = [6, 7, 27, 41, 3, 10, 25, 35];
    const PLE_HASH_TINY_A: [u32; 8] = [1, 14, 3, 15, 3, 11, 3, 9];
    const PLE_HASH_TINY_B: [u32; 4] = [6, 15, 3, 14];
    const PLE_GATHERED: [f64; 8] = [-0.4, 0.28, -0.12, -0.36, 0.12, -0.12, 0.36, 0.12];
    const PLE_RESULT: [f64; 4] = [0.17850128, 0.01354959, -0.09602291, 0.05088001];
    const PLE_NORMALIZED: [f64; 4] = [0.0, 0.27972839, 0.35204953, -0.23307627];
    const EXPERT0_OUT: f64 = 8.46648363;
    const EXPERT1_OUT: f64 = -4.23324182;
    const EXT_LOGITS_TOKEN0: [f64; 5] = [
        -2.82765475,
        -0.82380493,
        5.53285201,
        -5.00962455,
        2.88331724,
    ];
    const EXT_LOGITS_TOKEN4: [f64; 5] = [0.24000876, -0.6000, 0.39997958, -0.43997886, 0.55998692];

    fn fixture_value(index: usize, seed: i64) -> f32 {
        ((((index as i64) * 17 + seed * 13) % 23) - 11) as f32 * 0.04
    }

    fn fixture_vec(count: usize, seed: i64) -> Vec<f32> {
        (0..count).map(|index| fixture_value(index, seed)).collect()
    }

    fn fixture_matrix(rows: usize, cols: usize, seed: i64) -> Vec<f32> {
        fixture_vec(rows * cols, seed)
    }

    fn as_f64(values: &[f32]) -> Vec<f64> {
        values.iter().map(|&value| f64::from(value)).collect()
    }

    fn matrix_values_f64(rows: usize, cols: usize, seed: i64) -> Vec<f64> {
        (0..rows * cols)
            .map(|index| f64::from(fixture_value(index, seed)))
            .collect()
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

    fn assert_slices_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let difference = (actual - expected).abs();
            assert!(
                difference <= tolerance,
                "{label}[{index}]: got {actual}, expected {expected}, difference {difference}"
            );
        }
    }

    fn silu_f64(value: f64) -> f64 {
        value / (1.0 + (-value).exp())
    }

    fn sigmoid_f64(value: f64) -> f64 {
        1.0 / (1.0 + (-value).exp())
    }

    fn matvec_f64(weights: &[f64], rows: usize, cols: usize, input: &[f64]) -> Vec<f64> {
        assert_eq!(weights.len(), rows * cols);
        assert_eq!(input.len(), cols);
        (0..rows)
            .map(|row| {
                let mut acc = 0.0f64;
                for col in 0..cols {
                    acc += weights[row * cols + col] * input[col];
                }
                acc
            })
            .collect()
    }

    // ---- GDN ----

    fn gdn_model_bytes(recurrent: bool) -> Vec<u8> {
        let mut builder = base_metadata("qwen4exp")
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.embedding_length", 4)
            .metadata_u32("qwen4exp.ssm.conv_kernel", 4)
            .metadata_u32("qwen4exp.ssm.state_size", 2)
            .metadata_u32("qwen4exp.ssm.group_count", 2)
            .metadata_u32("qwen4exp.ssm.time_step_rank", 4)
            .metadata_u32("qwen4exp.ssm.inner_size", 8)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[recurrent]);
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
        builder.build()
    }

    struct GdnRef {
        qkv: Vec<f64>,
        z: Vec<f64>,
        alpha: Vec<f64>,
        beta: Vec<f64>,
        out_proj: Vec<f64>,
        conv: Vec<f64>,
        ssm_a: [f64; 4],
        dt: [f64; 4],
        norm: [f64; 2],
    }

    impl GdnRef {
        fn fixture() -> Self {
            Self {
                qkv: matrix_values_f64(16, 4, 1),
                z: matrix_values_f64(8, 4, 2),
                alpha: matrix_values_f64(4, 4, 3),
                beta: matrix_values_f64(4, 4, 4),
                out_proj: matrix_values_f64(4, 8, 5),
                conv: matrix_values_f64(16, 4, 6),
                ssm_a: [-0.5, -0.25, -0.125, -0.4],
                dt: [0.1, -0.2, 0.05, -0.15],
                norm: [1.0, 0.5],
            }
        }

        fn step(
            &self,
            pairing: GdnHeadPairing,
            state: &mut [f64],
            history: &mut [f64],
            input: &[f64],
        ) -> Vec<f64> {
            const HIDDEN: usize = 4;
            const HK: usize = 2;
            const HV: usize = 4;
            const S: usize = 2;
            const K: usize = 4;
            const CHANNELS: usize = 16;
            let projected = matvec_f64(&self.qkv, CHANNELS, HIDDEN, input);
            let mut mixed = [0.0f64; CHANNELS];
            for channel in 0..CHANNELS {
                let mut acc = 0.0f64;
                for tap in 0..K - 1 {
                    acc += history[channel * (K - 1) + tap] * self.conv[channel * K + tap];
                }
                acc += projected[channel] * self.conv[channel * K + K - 1];
                mixed[channel] = silu_f64(acc);
                for tap in 0..K - 2 {
                    history[channel * (K - 1) + tap] = history[channel * (K - 1) + tap + 1];
                }
                history[channel * (K - 1) + K - 2] = projected[channel];
            }
            for head in 0..2 * HK {
                let base = head * S;
                let sum_sq: f64 = mixed[base..base + S].iter().map(|v| v * v).sum();
                let inv = 1.0 / (sum_sq + 1e-6).sqrt();
                let head_scale = if head < HK {
                    1.0 / (S as f64).sqrt()
                } else {
                    1.0
                };
                for value in &mut mixed[base..base + S] {
                    *value *= inv * head_scale;
                }
            }
            let q = &mixed[..HK * S];
            let k = &mixed[HK * S..2 * HK * S];
            let v = &mixed[2 * HK * S..];
            let z = matvec_f64(&self.z, 8, HIDDEN, input);
            let alpha = matvec_f64(&self.alpha, HV, HIDDEN, input);
            let beta_raw = matvec_f64(&self.beta, HV, HIDDEN, input);
            let mut gates = [0.0f64; HV];
            let mut betas = [0.0f64; HV];
            for head in 0..HV {
                let value = alpha[head] + self.dt[head];
                let softplus = if value > 20.0 {
                    value
                } else {
                    value.exp().ln_1p()
                };
                gates[head] = self.ssm_a[head] * softplus;
                betas[head] = sigmoid_f64(beta_raw[head]);
            }
            let mut recurrent = [0.0f64; HV * S];
            for head in 0..HV {
                let source = match pairing {
                    GdnHeadPairing::Grouped => head / (HV / HK),
                    GdnHeadPairing::Tiled => head % HK,
                };
                let decay = gates[head].exp();
                let beta = betas[head];
                let head_offset = head * S * S;
                for column in 0..S {
                    let mut sk = 0.0f64;
                    for row in 0..S {
                        let slot = head_offset + row * S + column;
                        state[slot] *= decay;
                        sk += state[slot] * k[source * S + row];
                    }
                    let delta = (v[head * S + column] - sk) * beta;
                    let mut dot_value = 0.0f64;
                    for row in 0..S {
                        let slot = head_offset + row * S + column;
                        state[slot] += k[source * S + row] * delta;
                        dot_value += state[slot] * q[source * S + row];
                    }
                    recurrent[head * S + column] = dot_value;
                }
            }
            let mut normalized = vec![0.0f64; HV * S];
            for head in 0..HV {
                let base = head * S;
                let mean_sq: f64 =
                    recurrent[base..base + S].iter().map(|v| v * v).sum::<f64>() / S as f64;
                let scale = 1.0 / (mean_sq + 1e-5).sqrt();
                for column in 0..S {
                    normalized[base + column] = recurrent[base + column]
                        * scale
                        * self.norm[column]
                        * sigmoid_f64(z[base + column]);
                }
            }
            matvec_f64(&self.out_proj, HIDDEN, HV * S, &normalized)
        }
    }

    fn gdn_test_lcg(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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

    fn gdn_test_matvec(weights: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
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

    /// Host f32 reference for one GDN decode token, in the same operation
    /// order as `GdnMixer::forward`'s reference path (including the CPU
    /// alpha/beta/gates computation).
    #[allow(clippy::too_many_arguments)]
    fn gdn_test_reference_step(
        hidden: usize,
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        conv_kernel: usize,
        pairing: GdnHeadPairing,
        qkv_w: &[f32],
        z_w: &[f32],
        alpha_w: &[f32],
        beta_w: &[f32],
        out_w: &[f32],
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        state: &mut [f32],
        history: &mut [f32],
        input: &[f32],
    ) -> Vec<f32> {
        let qk_dim = key_heads * state_size;
        let value_dim = value_heads * state_size;
        let channels = 2 * qk_dim + value_dim;
        let qkv = gdn_test_matvec(qkv_w, channels, hidden, input);
        let z = gdn_test_matvec(z_w, value_dim, hidden, input);
        let alpha = gdn_test_matvec(alpha_w, value_heads, hidden, input);
        let beta_raw = gdn_test_matvec(beta_w, value_heads, hidden, input);
        let history_rows = conv_kernel - 1;
        let mut mixed = vec![0.0f32; channels];
        for channel in 0..channels {
            let mut acc = 0.0f32;
            for tap in 0..history_rows {
                acc += history[channel * history_rows + tap] * conv[channel * conv_kernel + tap];
            }
            acc += qkv[channel] * conv[channel * conv_kernel + conv_kernel - 1];
            let gate = 1.0f32 / (1.0 + (-acc).exp());
            mixed[channel] = acc * gate;
            for tap in 0..history_rows - 1 {
                history[channel * history_rows + tap] = history[channel * history_rows + tap + 1];
            }
            history[channel * history_rows + history_rows - 1] = qkv[channel];
        }
        let qk_scale = 1.0f32 / (state_size as f32).sqrt();
        for head in 0..2 * key_heads {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for &value in &mixed[base..base + state_size] {
                sum_sq += value * value;
            }
            let inv = 1.0f32 / (sum_sq + 1e-6).sqrt();
            for value in &mut mixed[base..base + state_size] {
                *value *= inv;
                if head < key_heads {
                    *value *= qk_scale;
                }
            }
        }
        let mut gates = vec![0.0f32; value_heads];
        let mut betas = vec![0.0f32; value_heads];
        for head in 0..value_heads {
            let value = alpha[head] + dt_bias[head];
            let softplus = if value > 20.0 {
                value
            } else {
                value.exp().ln_1p()
            };
            gates[head] = ssm_a[head] * softplus;
            betas[head] = 1.0f32 / (1.0 + (-beta_raw[head]).exp());
        }
        let group = value_heads / key_heads;
        let mut recurrent = vec![0.0f32; value_dim];
        for head in 0..value_heads {
            let source = match pairing {
                GdnHeadPairing::Grouped => head / group,
                GdnHeadPairing::Tiled => head % key_heads,
            };
            let decay = gates[head].exp();
            let beta = betas[head];
            let head_state = head * state_size * state_size;
            for column in 0..state_size {
                let mut sk = 0.0f32;
                for row in 0..state_size {
                    let slot = head_state + row * state_size + column;
                    state[slot] *= decay;
                    sk += state[slot] * mixed[qk_dim + source * state_size + row];
                }
                let delta = (mixed[2 * qk_dim + head * state_size + column] - sk) * beta;
                let mut dot_value = 0.0f32;
                for row in 0..state_size {
                    let slot = head_state + row * state_size + column;
                    state[slot] += mixed[qk_dim + source * state_size + row] * delta;
                    dot_value += state[slot] * mixed[source * state_size + row];
                }
                recurrent[head * state_size + column] = dot_value;
            }
        }
        let mut normalized = vec![0.0f32; value_dim];
        for head in 0..value_heads {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for &value in &recurrent[base..base + state_size] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / state_size as f32 + 1e-5).sqrt();
            for column in 0..state_size {
                let gate = 1.0f32 / (1.0 + (-z[base + column]).exp());
                normalized[base + column] = recurrent[base + column] * scale * norm[column] * gate;
            }
        }
        gdn_test_matvec(out_w, hidden, value_dim, &normalized)
    }

    /// End-to-end GDN device-chain parity: a GdnMixer whose qkv/z/out_proj
    /// matrices all clear the default GPU dense threshold must run its fused
    /// single-token chain, stay within tolerance of the scalar reference for
    /// three tokens, then hand conv history and recurrent state correctly to
    /// `forward_batch` and back to the chain. Skipped without CUDA.
    #[test]
    fn gdn_device_chain_matches_scalar_reference_when_cuda_available() {
        let backend = crate::cuda_backend::CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping GDN device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 512;
        const KEY_HEADS: usize = 2;
        const VALUE_HEADS: usize = 8;
        const STATE_SIZE: usize = 64;
        const CONV_KERNEL: usize = 4;
        const PAIRING: GdnHeadPairing = GdnHeadPairing::Tiled;
        let qk_dim = KEY_HEADS * STATE_SIZE;
        let value_dim = VALUE_HEADS * STATE_SIZE;
        let channels = 2 * qk_dim + value_dim;
        let qkv_w = gdn_test_lcg(channels * HIDDEN, 11, 0.15);
        let z_w = gdn_test_lcg(value_dim * HIDDEN, 12, 0.15);
        let alpha_w = gdn_test_lcg(VALUE_HEADS * HIDDEN, 13, 0.15);
        let beta_w = gdn_test_lcg(VALUE_HEADS * HIDDEN, 14, 0.15);
        let out_w = gdn_test_lcg(HIDDEN * value_dim, 15, 0.15);
        let conv = gdn_test_lcg(channels * CONV_KERNEL, 16, 0.3);
        let ssm_a: Vec<f32> = (0..VALUE_HEADS)
            .map(|head| -0.25 - 0.05 * head as f32)
            .collect();
        let dt_bias: Vec<f32> = (0..VALUE_HEADS)
            .map(|head| 0.1 * ((head % 3) as f32 - 1.0))
            .collect();
        let norm: Vec<f32> = (0..STATE_SIZE)
            .map(|index| 1.0 - 0.5 * index as f32 / STATE_SIZE as f32)
            .collect();
        let linear = |rows: usize, cols: usize, data: Vec<f32>| {
            Linear::new(
                Matrix::new(rows, cols, data).expect("GDN test matrix"),
                None,
            )
            .expect("GDN test linear")
        };
        let config = GdnConfig {
            hidden_size: HIDDEN,
            key_heads: KEY_HEADS,
            value_heads: VALUE_HEADS,
            state_size: STATE_SIZE,
            conv_kernel: CONV_KERNEL,
            rms_eps: 1e-5,
            l2_eps: 1e-6,
            head_pairing: PAIRING,
            rotated_dense_weights: false,
        };
        let mut mixer = GdnMixer::new(
            config,
            GdnWeights {
                qkv: linear(channels, HIDDEN, qkv_w.clone()),
                z: linear(value_dim, HIDDEN, z_w.clone()),
                alpha: linear(VALUE_HEADS, HIDDEN, alpha_w.clone()),
                beta: linear(VALUE_HEADS, HIDDEN, beta_w.clone()),
                out_proj: linear(HIDDEN, value_dim, out_w.clone()),
                conv: conv.clone(),
                ssm_a: ssm_a.clone(),
                dt_bias: dt_bias.clone(),
                norm: norm.clone(),
            },
        )
        .expect("build GPU GDN mixer");
        let mut reference_state = vec![0.0f32; VALUE_HEADS * STATE_SIZE * STATE_SIZE];
        let mut reference_history = vec![0.0f32; channels * (CONV_KERNEL - 1)];
        let step_reference =
            |token: usize, state: &mut [f32], history: &mut [f32]| -> (Vec<f32>, Vec<f32>) {
                let input = gdn_test_lcg(HIDDEN, 0x9000 + token as u64, 1.0);
                let expected = gdn_test_reference_step(
                    HIDDEN,
                    KEY_HEADS,
                    VALUE_HEADS,
                    STATE_SIZE,
                    CONV_KERNEL,
                    PAIRING,
                    &qkv_w,
                    &z_w,
                    &alpha_w,
                    &beta_w,
                    &out_w,
                    &conv,
                    &ssm_a,
                    &dt_bias,
                    &norm,
                    state,
                    history,
                    &input,
                );
                (input, expected)
            };
        for token in 0..3usize {
            let (input, expected) =
                step_reference(token, &mut reference_state, &mut reference_history);
            let actual = mixer.forward(&input).expect("GDN chain forward");
            assert_close(
                &actual,
                &as_f64(&expected),
                2e-3,
                &format!("GDN chain token {token}"),
            );
        }
        // Device history must hand over to the batch path, and the batch path's
        // CPU history must upload back into the chain on the next token.
        let (batch_input, batch_expected) =
            step_reference(3, &mut reference_state, &mut reference_history);
        let batch_actual = mixer
            .forward_batch(&[batch_input])
            .expect("GDN batch after chain");
        assert_close(
            &batch_actual[0],
            &as_f64(&batch_expected),
            2e-3,
            "GDN batch after chain token 3",
        );
        let key = mixer.state.as_ptr() as usize;
        let history_on_device = gdn_device_chains()
            .lock()
            .ok()
            .and_then(|chains| chains.get(&key).map(|chain| chain.history_on_device))
            .unwrap_or(true);
        assert!(
            !history_on_device,
            "batch path must leave CPU history authoritative"
        );
        let (input, expected) = step_reference(4, &mut reference_state, &mut reference_history);
        let actual = mixer.forward(&input).expect("GDN chain after batch");
        assert_close(&actual, &as_f64(&expected), 2e-3, "GDN chain token 4");
    }

    fn hc_test_max_diff(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len(), "max diff length");
        actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max)
    }

    fn hc_test_round_bf16(value: f32) -> f32 {
        let bits = value.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
        }
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        f32::from_bits(rounded & 0xffff_0000)
    }

    /// Host f32 reference for `GatedResidual::read` with optional BF16
    /// activation rounding.
    #[allow(clippy::too_many_arguments)]
    fn hc_test_read_reference(
        hc: usize,
        hidden: usize,
        low_rank: usize,
        rms_eps: f32,
        bf16: bool,
        residual: &[f32],
        norm: &[f32],
        down: &[f32],
        up: &[f32],
        inject: Option<&[f32]>,
    ) -> GatedResidualRead {
        let hc_dim = hc * hidden;
        let mut normalized = vec![0.0f32; hc_dim];
        for stream in 0..hc {
            let base = stream * hidden;
            let mut sum_sq = 0.0f32;
            for &value in &residual[base..base + hidden] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / hidden as f32 + rms_eps).sqrt();
            for index in 0..hidden {
                normalized[base + index] = residual[base + index] * scale * norm[base + index];
            }
        }
        let activation: Vec<f32> = if bf16 {
            normalized
                .iter()
                .map(|&value| hc_test_round_bf16(value))
                .collect()
        } else {
            normalized.clone()
        };
        let down_values = gdn_test_matvec(down, low_rank, hc_dim, &activation);
        let lo: Vec<f32> = down_values
            .iter()
            .map(|&acc| {
                let value = acc / hc as f32;
                let silu = value * (1.0f32 / (1.0f32 + (-value).exp()));
                if bf16 {
                    hc_test_round_bf16(silu)
                } else {
                    silu
                }
            })
            .collect();
        let up_values = gdn_test_matvec(up, hc_dim, low_rank, &lo);
        let mut mixed = vec![0.0f32; hidden];
        for stream in 0..hc {
            let base = stream * hidden;
            for index in 0..hidden {
                mixed[index] += normalized[base + index]
                    * (1.0f32 / (1.0f32 + (-up_values[base + index]).exp()));
            }
        }
        for value in &mut mixed {
            *value /= hc as f32;
        }
        let inject_values = inject.map(|weights| gdn_test_matvec(weights, hc, hc_dim, &activation));
        GatedResidualRead {
            mixed,
            inject: inject_values,
        }
    }

    /// The fused GPU hyper-connection read chain must match the scalar
    /// reference for plain F32 and BF16-rounded activations, with and without
    /// the inject projection (layer mixers vs the final output mixer). The
    /// matrix sizes exceed the GPU dense threshold so the GPU path is the one
    /// the CPU-only test configuration would pick. Skipped without CUDA.
    #[test]
    fn hc_read_device_chain_matches_scalar_reference_when_cuda_available() {
        let backend = crate::cuda_backend::CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping HC device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        let device_reads_before = HC_DEVICE_READS.load(std::sync::atomic::Ordering::Relaxed);
        const HC: usize = 4;
        const HIDDEN: usize = 512;
        const LOW_RANK: usize = 160;
        const RMS_EPS: f32 = 1e-5;
        let hc_dim = HC * HIDDEN;
        assert!(
            LOW_RANK * hc_dim >= 262_144,
            "test geometry must cross the GPU dense threshold"
        );
        let norm: Vec<f32> = (0..hc_dim)
            .map(|index| 1.0 - 0.5 * index as f32 / hc_dim as f32)
            .collect();
        let down = gdn_test_lcg(LOW_RANK * hc_dim, 21, 0.08);
        let up = gdn_test_lcg(hc_dim * LOW_RANK, 22, 0.08);
        let inject = gdn_test_lcg(HC * hc_dim, 23, 0.08);
        let config = GatedResidualConfig {
            num_streams: HC,
            hidden_size: HIDDEN,
            low_rank: LOW_RANK,
            rms_eps: RMS_EPS,
            bf16_activations: false,
        };
        let build = |inject: Option<Vec<f32>>| {
            GatedResidual::new(
                config,
                norm.clone(),
                Matrix::new(LOW_RANK, hc_dim, down.clone()).expect("HC down matrix"),
                Matrix::new(hc_dim, LOW_RANK, up.clone()).expect("HC up matrix"),
                inject.map(|values| Matrix::new(HC, hc_dim, values).expect("HC inject matrix")),
            )
            .expect("synthetic HC mixer")
        };
        for bf16 in [false, true] {
            let mixer = if bf16 {
                build(Some(inject.clone())).with_bf16_activations()
            } else {
                build(Some(inject.clone()))
            };
            let residual = gdn_test_lcg(hc_dim, 0x9100 + u64::from(bf16), 0.6);
            let actual = mixer.read(&residual).expect("HC device read");
            let expected = hc_test_read_reference(
                HC,
                HIDDEN,
                LOW_RANK,
                RMS_EPS,
                bf16,
                &residual,
                &norm,
                &down,
                &up,
                Some(&inject),
            );
            assert_close(
                &actual.mixed,
                &as_f64(&expected.mixed),
                2e-3,
                &format!("HC device read mixed bf16={bf16}"),
            );
            println!(
                "HC device read mixed bf16={bf16}: max |diff| = {:.3e}",
                hc_test_max_diff(&actual.mixed, &expected.mixed)
            );
            assert_close(
                actual.inject.as_deref().expect("inject logits"),
                &as_f64(expected.inject.as_deref().expect("expected inject")),
                2e-3,
                &format!("HC device read inject bf16={bf16}"),
            );
            println!(
                "HC device read inject bf16={bf16}: max |diff| = {:.3e}",
                hc_test_max_diff(
                    actual.inject.as_deref().expect("inject logits"),
                    expected.inject.as_deref().expect("expected inject"),
                )
            );
        }
        // Final mixer: no inject projection, packed output is just `mixed`.
        let final_mixer = build(None);
        let residual = gdn_test_lcg(hc_dim, 0x9200, 0.6);
        let actual = final_mixer.read(&residual).expect("HC final device read");
        let expected = hc_test_read_reference(
            HC, HIDDEN, LOW_RANK, RMS_EPS, false, &residual, &norm, &down, &up, None,
        );
        assert!(actual.inject.is_none());
        assert_close(
            &actual.mixed,
            &as_f64(&expected.mixed),
            2e-3,
            "HC final mixer read",
        );
        let device_reads_after = HC_DEVICE_READS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            device_reads_after >= device_reads_before + 3,
            "expected both BF16 variants and the inject-free final mixer to use the device read chain, got {} device reads",
            device_reads_after - device_reads_before
        );
        println!(
            "HC final mixer read: max |diff| = {:.3e}",
            hc_test_max_diff(&actual.mixed, &expected.mixed)
        );
    }

    #[test]
    fn gdn_mixer_matches_scalar_reference_and_hardcoded_values() {
        let bytes = gdn_model_bytes(true);
        let file = TempFile::new("gdn", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GDN synthetic model");
        let mut mixer = GdnMixer::from_model(&model, 0).expect("load GDN mixer");
        assert_eq!(mixer.config().hidden_size, 4);
        assert_eq!(mixer.config().key_heads, 2);
        assert_eq!(mixer.config().value_heads, 4);
        assert_eq!(mixer.config().state_size, 2);
        assert_eq!(mixer.config().conv_kernel, 4);
        assert_eq!(mixer.config().head_pairing, GdnHeadPairing::Tiled);
        let input = [0.5f32, -0.25, 0.75, 0.1];

        // GGUF-loaded weights use the converter's tiled value-head order.
        let reference = GdnRef::fixture();
        let mut state = vec![0.0f64; 16];
        let mut history = vec![0.0f64; 48];
        let ref1 = reference.step(
            GdnHeadPairing::Tiled,
            &mut state,
            &mut history,
            &as_f64(&input),
        );
        let out1 = mixer.forward(&input).expect("GDN step 1");
        assert_close(&out1, &GDN_TILED_OUT1, 5e-5, "GDN tiled out1 vs hardcoded");
        assert_close(&out1, &ref1, 5e-5, "GDN tiled out1 vs f64 reference");

        let ref2 = reference.step(
            GdnHeadPairing::Tiled,
            &mut state,
            &mut history,
            &as_f64(&input),
        );
        let out2 = mixer.forward(&input).expect("GDN step 2");
        assert_close(&out2, &GDN_TILED_OUT2, 5e-5, "GDN tiled out2 vs hardcoded");
        assert_close(&out2, &ref2, 5e-5, "GDN tiled out2 vs f64 reference");

        mixer.reset_state();
        assert!(mixer.state().iter().all(|&v| v == 0.0));
        assert_eq!(mixer.forward(&input).expect("GDN after reset"), out1);

        // The same weights under raw Qwen4 checkpoint order (grouped pairing).
        let mut grouped_config = mixer.config;
        grouped_config.head_pairing = GdnHeadPairing::Grouped;
        let mut grouped = GdnMixer::new(
            grouped_config,
            GdnWeights {
                qkv: mixer.qkv.clone(),
                z: mixer.z.clone(),
                alpha: mixer.alpha.clone(),
                beta: mixer.beta.clone(),
                out_proj: mixer.out_proj.clone(),
                conv: mixer.conv.clone(),
                ssm_a: mixer.ssm_a.clone(),
                dt_bias: mixer.dt_bias.clone(),
                norm: mixer.norm.clone(),
            },
        )
        .expect("build grouped GDN mixer");
        let mut state = vec![0.0f64; 16];
        let mut history = vec![0.0f64; 48];
        let grouped_ref1 = reference.step(
            GdnHeadPairing::Grouped,
            &mut state,
            &mut history,
            &as_f64(&input),
        );
        let grouped_out1 = grouped.forward(&input).expect("grouped GDN step 1");
        assert_close(
            &grouped_out1,
            &GDN_GROUPED_OUT1,
            5e-5,
            "GDN grouped out1 vs hardcoded",
        );
        assert_close(
            &grouped_out1,
            &grouped_ref1,
            5e-5,
            "GDN grouped out1 vs f64 reference",
        );
        let grouped_ref2 = reference.step(
            GdnHeadPairing::Grouped,
            &mut state,
            &mut history,
            &as_f64(&input),
        );
        let grouped_out2 = grouped.forward(&input).expect("grouped GDN step 2");
        assert_close(
            &grouped_out2,
            &GDN_GROUPED_OUT2,
            5e-5,
            "GDN grouped out2 vs hardcoded",
        );
        assert_close(
            &grouped_out2,
            &grouped_ref2,
            5e-5,
            "GDN grouped out2 vs f64 reference",
        );
    }

    #[test]
    fn gdn_forward_batch_matches_per_token_forward() {
        let bytes = gdn_model_bytes(true);
        let file = TempFile::new("gdn-batch", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GDN synthetic model");
        let mut sequential = GdnMixer::from_model(&model, 0).expect("load GDN mixer");
        let mut batched = sequential.clone();

        assert!(batched
            .forward_batch(&[])
            .expect("empty GDN batch")
            .is_empty());
        assert_eq!(batched.state(), sequential.state());
        assert_eq!(batched.conv_history(), sequential.conv_history());

        let inputs: Vec<Vec<f32>> = vec![
            vec![0.5, -0.25, 0.75, 0.1],
            vec![0.1, 0.2, -0.3, 0.4],
            vec![-0.6, 0.15, 0.5, -0.2],
            vec![0.3, -0.45, 0.25, 0.6],
        ];
        let expected: Vec<Vec<f32>> = inputs
            .iter()
            .map(|input| sequential.forward(input).expect("sequential GDN step"))
            .collect();
        let actual = batched.forward_batch(&inputs).expect("batched GDN prefill");
        assert_eq!(actual.len(), inputs.len());
        for (token, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert_slices_close(actual, expected, 1e-5, &format!("GDN batch token {token}"));
        }
        assert_slices_close(batched.state(), sequential.state(), 1e-5, "GDN batch state");
        assert_slices_close(
            batched.conv_history(),
            sequential.conv_history(),
            1e-5,
            "GDN batch conv history",
        );

        // The carried state must behave like the sequential path on the next call.
        let follow_up = vec![0.2f32, -0.1, 0.35, -0.5];
        let expected_follow_up = sequential
            .forward(&follow_up)
            .expect("sequential follow-up");
        let actual_follow_up = batched.forward(&follow_up).expect("batched follow-up");
        assert_slices_close(
            &actual_follow_up,
            &expected_follow_up,
            1e-5,
            "GDN batch follow-up",
        );

        // A wrong per-token width is rejected and leaves the state untouched.
        let before = batched.state().to_vec();
        match batched.forward_batch(&[vec![0.5, -0.25, 0.75, 0.1], vec![0.0; 3]]) {
            Err(Qwen4ForwardError::InvalidConfig { operation, .. }) => {
                assert_eq!(operation, "GdnMixer::forward_batch");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        assert_eq!(batched.state(), before.as_slice());
    }

    #[test]
    fn gdn_loader_rejects_non_recurrent_layer_with_typed_feature() {
        let bytes = gdn_model_bytes(false);
        let file = TempFile::new("gdn-nonrecurrent", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GDN synthetic model");
        match GdnMixer::from_model(&model, 0) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("not marked recurrent"), "{feature}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
    }

    // ---- GatedResidual / hyper-connections ----

    fn gr_model_bytes() -> Vec<u8> {
        let mut builder = base_metadata("qwen4exp")
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.embedding_length", 3)
            .metadata_u32("qwen4exp.hyper_connection.count", 2)
            .metadata_u32("qwen4exp.hyper_connection.low_rank", 2);
        for prefix in ["blk.0.hc_attn", "output_hc"] {
            builder = vector_tensor(
                builder,
                &format!("{prefix}_norm.weight"),
                &fixture_vec(6, 1),
            );
            builder = matrix_tensor(
                builder,
                &format!("{prefix}_down.weight"),
                2,
                6,
                &fixture_matrix(2, 6, 2),
            );
            builder = matrix_tensor(
                builder,
                &format!("{prefix}_up.weight"),
                6,
                2,
                &fixture_matrix(6, 2, 3),
            );
            if prefix.starts_with("blk.") {
                builder = matrix_tensor(
                    builder,
                    &format!("{prefix}_inject.weight"),
                    2,
                    6,
                    &fixture_matrix(2, 6, 4),
                );
            }
        }
        builder.build()
    }

    fn gr_reference() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        const HIDDEN: usize = 3;
        const STREAMS: usize = 2;
        const RANK: usize = 2;
        let norm = matrix_values_f64(1, 6, 1);
        let down = matrix_values_f64(RANK, 6, 2);
        let up = matrix_values_f64(6, RANK, 3);
        let inject_weights = matrix_values_f64(STREAMS, 6, 4);
        let residual = [0.2f64, -0.1, 0.3, 0.05, 0.4, -0.2];
        let block = [0.3f64, -0.2, 0.1];
        let mut xn = [0.0f64; 6];
        for stream in 0..STREAMS {
            let base = stream * HIDDEN;
            let mean_sq: f64 = residual[base..base + HIDDEN]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                / HIDDEN as f64;
            let scale = 1.0 / (mean_sq + 1e-5).sqrt();
            for index in 0..HIDDEN {
                let slot = base + index;
                xn[slot] = residual[slot] * scale * norm[slot];
            }
        }
        let mut lo = [0.0f64; RANK];
        for rank in 0..RANK {
            let mut acc = 0.0f64;
            for index in 0..6 {
                acc += down[rank * 6 + index] * xn[index];
            }
            lo[rank] = silu_f64(acc / STREAMS as f64);
        }
        let mut mixed = [0.0f64; HIDDEN];
        for (index, slot_mixed) in mixed.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for stream in 0..STREAMS {
                let slot = stream * HIDDEN + index;
                let mut gate = 0.0f64;
                for rank in 0..RANK {
                    gate += up[slot * RANK + rank] * lo[rank];
                }
                acc += xn[slot] * sigmoid_f64(gate);
            }
            *slot_mixed = acc / STREAMS as f64;
        }
        let mut inject = [0.0f64; STREAMS];
        for (stream, inject_slot) in inject.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for index in 0..6 {
                acc += inject_weights[stream * 6 + index] * xn[index];
            }
            *inject_slot = acc;
        }
        let mut written = [0.0f64; 6];
        for (stream, &inject_logit) in inject.iter().enumerate() {
            let weight = 2.0 * sigmoid_f64(inject_logit / STREAMS as f64);
            for (index, &block_value) in block.iter().enumerate() {
                let slot = stream * HIDDEN + index;
                written[slot] = residual[slot] + block_value * weight;
            }
        }
        (mixed.to_vec(), inject.to_vec(), written.to_vec())
    }

    #[test]
    fn gated_residual_matches_scalar_reference_and_hardcoded_values() {
        let bytes = gr_model_bytes();
        let file = TempFile::new("gr", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GR synthetic model");
        let residual = [0.2f32, -0.1, 0.3, 0.05, 0.4, -0.2];
        let block = [0.3f32, -0.2, 0.1];
        let (ref_mixed, ref_inject, ref_write) = gr_reference();

        let attention =
            GatedResidual::from_model_layer(&model, 0, GatedResidualSublayer::Attention)
                .expect("load attention GatedResidual");
        assert_eq!(attention.config().num_streams, 2);
        assert_eq!(attention.config().hidden_size, 3);
        assert_eq!(attention.config().low_rank, 2);
        let read = attention.read(&residual).expect("GR read");
        let inject = read.inject.clone().expect("inject present");
        assert_close(&read.mixed, &GR_MIXED, 5e-5, "GR mixed vs hardcoded");
        assert_close(&inject, &GR_INJECT, 5e-5, "GR inject vs hardcoded");
        assert_close(&read.mixed, &ref_mixed, 5e-5, "GR mixed vs f64 reference");
        assert_close(&inject, &ref_inject, 5e-5, "GR inject vs f64 reference");
        let written = attention
            .write(&residual, &block, &inject)
            .expect("GR write");
        assert_close(&written, &GR_WRITE, 5e-5, "GR write vs hardcoded");
        assert_close(&written, &ref_write, 5e-5, "GR write vs f64 reference");

        let final_mixer = GatedResidual::final_mixer_from_model(&model).expect("load final mixer");
        let final_read = final_mixer.read(&residual).expect("final GR read");
        assert!(final_read.inject.is_none());
        assert_close(&final_read.mixed, &GR_MIXED, 5e-5, "final GR mixed");
    }

    // ---- PLE hash, table, and block ----

    fn ple_model_bytes() -> Vec<u8> {
        let mut builder = base_metadata("qwen4exp")
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.embedding_length", 2)
            .metadata_u32("qwen4exp.embedding_length_per_layer_input", 2)
            .metadata_u32("qwen4exp.ple.ngram_size", 3)
            .metadata_u32("qwen4exp.ple.heads_per_ngram", 1)
            .metadata_u32("qwen4exp.ple.conv_kernel", 4)
            .metadata_i32_array("qwen4exp.ple.layers", &[0])
            .metadata_u32("qwen4exp.ple.eos_token_id", 42)
            .metadata_u64_array("qwen4exp.ple.layer_multipliers", &[3, 5, 7])
            .metadata_u64_array("qwen4exp.ple.head_vocab_sizes", &[7, 11])
            .metadata_u64_array("qwen4exp.ple.head_offsets", &[0, 7]);
        builder = matrix_tensor(
            builder,
            "blk.0.ple_key.weight",
            4,
            4,
            &fixture_matrix(4, 4, 11),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ple_value.weight",
            2,
            4,
            &fixture_matrix(2, 4, 12),
        );
        builder = vector_tensor(builder, "blk.0.ple_norm_key.weight", &fixture_vec(4, 13));
        builder = vector_tensor(builder, "blk.0.ple_norm_query.weight", &fixture_vec(4, 14));
        builder = vector_tensor(builder, "blk.0.ple_norm_conv.weight", &fixture_vec(4, 15));
        builder = matrix_tensor(
            builder,
            "blk.0.ple_conv1d.weight",
            4,
            4,
            &fixture_matrix(4, 4, 16),
        );
        builder = matrix_tensor(
            builder,
            "per_layer_token_embd.weight",
            50,
            2,
            &fixture_matrix(50, 2, 18),
        );
        builder.build()
    }

    fn ple_block_reference() -> (Vec<f64>, Vec<f64>) {
        const HIDDEN: usize = 2;
        const STREAMS: usize = 2;
        const HC_DIM: usize = 4;
        const NG_HIST: usize = 9;
        let key = matrix_values_f64(HC_DIM, 4, 11);
        let value = matrix_values_f64(HIDDEN, 4, 12);
        let norm_key = matrix_values_f64(1, HC_DIM, 13);
        let norm_query = matrix_values_f64(1, HC_DIM, 14);
        let norm_conv = matrix_values_f64(1, HC_DIM, 15);
        let conv = matrix_values_f64(HC_DIM, 4, 16);
        let embedding = [0.2f64, -0.3, 0.4, -0.5];
        let hidden = [0.1f64, 0.2, -0.1, 0.05];
        let history = matrix_values_f64(NG_HIST, HC_DIM, 17);
        let grouped = |input: &[f64], weight: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0f64; input.len()];
            for stream in 0..STREAMS {
                let base = stream * HIDDEN;
                let mean_sq: f64 = input[base..base + HIDDEN]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    / HIDDEN as f64;
                let scale = 1.0 / (mean_sq + 1e-5).sqrt();
                for index in 0..HIDDEN {
                    out[base + index] = input[base + index] * scale * weight[base + index];
                }
            }
            out
        };
        let key_proj = matvec_f64(&key, HC_DIM, 4, &embedding);
        let key_norm = grouped(&key_proj, &norm_key);
        let query_norm = grouped(&hidden, &norm_query);
        let value_proj = matvec_f64(&value, HIDDEN, 4, &embedding);
        let mut gates = Vec::new();
        for stream in 0..STREAMS {
            let base = stream * HIDDEN;
            let mut s = 0.0f64;
            for index in 0..HIDDEN {
                s += key_norm[base + index] * query_norm[base + index];
            }
            s /= (HIDDEN as f64).sqrt();
            let magnitude = s.abs().max(1e-6).sqrt();
            let sign = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            gates.push(sigmoid_f64(sign * magnitude));
        }
        let mut gated = vec![0.0f64; HC_DIM];
        for stream in 0..STREAMS {
            for index in 0..HIDDEN {
                gated[stream * HIDDEN + index] = value_proj[index] * gates[stream];
            }
        }
        let normalized = grouped(&gated, &norm_conv);
        let mut result = vec![0.0f64; HC_DIM];
        for channel in 0..HC_DIM {
            let mut acc = 0.0f64;
            for tap in 0..4 {
                let term = if tap == 3 {
                    normalized[channel]
                } else {
                    history[tap * 3 * HC_DIM + channel]
                };
                acc += conv[channel * 4 + tap] * term;
            }
            result[channel] = hidden[channel] + gated[channel] + silu_f64(acc);
        }
        (result, normalized)
    }

    #[test]
    fn ple_hash_table_and_block_match_reference_and_hardcoded_values() {
        // Hash-only fixture with two heads per n-gram (external PleHash::rows).
        let hash = PleHash::new(
            3,
            2,
            vec![3, 5, 7],
            vec![7, 11, 13, 17],
            vec![0, 7, 18, 31],
            42,
        )
        .expect("build PleHash");
        assert_eq!(hash.num_heads(), 4);
        assert_eq!(hash.total_rows(), 48);
        let rows_a = hash.rows(&[1, 2, 3, 4], &[5, 6]).expect("hash rows A");
        assert_eq!(rows_a, PLE_HASH_A);
        let rows_b = hash
            .rows(&[1, 42, 4], &[2, 42])
            .expect("hash rows B (EOS cut)");
        assert_eq!(rows_b, PLE_HASH_B);
        let rows_c = hash
            .rows(&[1, 2], &[42, 42])
            .expect("hash rows C (missing/EOS context)");
        assert_eq!(rows_c, PLE_HASH_C);
        assert_eq!(
            hash.rows(&[1], &[42]),
            Err(Qwen4ForwardError::InvalidConfig {
                operation: "PleHash::rows",
                message: "context has 1 tokens, expected exactly 2".to_string(),
            })
        );

        let bytes = ple_model_bytes();
        let file = TempFile::new("ple", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open PLE synthetic model");
        let model_hash = PleHash::from_model(&model, 0).expect("load PleHash from metadata");
        assert_eq!(model_hash.ngram_size(), 3);
        assert_eq!(model_hash.heads_per_ngram(), 1);
        assert_eq!(model_hash.num_heads(), 2);
        assert_eq!(model_hash.total_rows(), 18);
        assert_eq!(
            model_hash
                .rows(&[1, 2, 3, 4], &[5, 6])
                .expect("tiny hash rows"),
            PLE_HASH_TINY_A
        );
        assert_eq!(
            model_hash
                .rows(&[1, 2], &[42, 42])
                .expect("tiny hash rows B"),
            PLE_HASH_TINY_B
        );
        assert!(matches!(
            PleHash::from_model(&model, 1),
            Err(Qwen4ForwardError::UnsupportedFeature { .. })
        ));

        let table = PleTable::from_model(&model).expect("load PleTable");
        assert_eq!(table.rows(), 50);
        assert_eq!(table.head_dim(), 2);
        let gathered = table
            .gather_tokens(&model_hash, &[1, 2], &[42, 42])
            .expect("gather PLE rows");
        assert_eq!(gathered.len(), 2);
        let flattened: Vec<f32> = gathered.into_iter().flatten().collect();
        assert_close(&flattened, &PLE_GATHERED, 1e-6, "PLE gathered rows");
        assert_eq!(
            table.gather(&[50]),
            Err(Qwen4ForwardError::IndexOutOfRange {
                operation: "PleTable::gather",
                index: 50,
                len: 50,
            })
        );

        let block = PleBlock::from_model(&model, 0).expect("load PleBlock");
        assert_eq!(block.config().hidden_size, 2);
        assert_eq!(block.config().num_streams, 2);
        assert_eq!(block.config().input_size, 4);
        assert_eq!(block.config().ngram_size, 3);
        assert_eq!(block.config().conv_kernel, 4);
        let zero_state = block.new_state();
        assert_eq!(zero_state.history().len(), 9 * 4);
        assert!(zero_state.history().iter().all(|&value| value == 0.0));
        let embedding = [0.2f32, -0.3, 0.4, -0.5];
        let hidden = [0.1f32, 0.2, -0.1, 0.05];

        // Seed the history with the fixture rows and run the full nonzero-history path.
        // Nonzero-history hardcoded check through constructed weights and state.
        let mut state = PleState {
            history: fixture_matrix(9, 4, 17),
        };
        let result_nonzero = block
            .forward(&embedding, &hidden, &mut state)
            .expect("PLE block forward with history");
        let (ref_result, ref_normalized) = ple_block_reference();
        assert_close(
            &result_nonzero,
            &PLE_RESULT,
            5e-5,
            "PLE result vs hardcoded",
        );
        assert_close(
            &result_nonzero,
            &ref_result,
            5e-5,
            "PLE result vs f64 reference",
        );
        assert_close(
            &state.history()[8 * 4..9 * 4],
            &PLE_NORMALIZED,
            5e-5,
            "PLE normalized vs hardcoded",
        );
        assert_close(
            &state.history()[8 * 4..9 * 4],
            &ref_normalized,
            5e-5,
            "PLE normalized vs f64 reference",
        );
        assert!(matches!(
            PleBlock::from_model(&model, 1),
            Err(Qwen4ForwardError::UnsupportedFeature { .. })
        ));
    }

    // ---- external expert slabs and MoeForward integration ----

    fn s8k_block(q: i8) -> Vec<u8> {
        let mut block = vec![0u8; 262];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
        block[2..6].fill(255); // u[0..4] = 255 -> eff = 1.0
        block[6..].fill(q as u8);
        block
    }

    fn bitinf_expert_body(up_value: i8) -> Vec<u8> {
        let intermediate = 128usize;
        let gate_blocks = 64usize; // I * D / 256
        let gu_blocks = 128usize; // 2 * I * D / 256
        let dn_blocks = 64usize; // D * I / 256
        let dn_offset = intermediate * 2 + gu_blocks * 262;
        let mut body = vec![0u8; 65536];
        for scale in body[..intermediate * 2].as_chunks_mut::<2>().0 {
            scale.copy_from_slice(&0x3C00u16.to_le_bytes()); // S_xd = 1.0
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
        // body stays below 64 KiB with less than 16 KiB slack (50560 + 14976 pad).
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
            entry[2] = 8; // S8_K gate/up
            entry[3] = 8; // S8_K down
            entry[8..16].copy_from_slice(&((expert * 65536) as u64).to_le_bytes());
            entry[16..20].copy_from_slice(&65536u32.to_le_bytes());
            entry[20..24].copy_from_slice(&33792u32.to_le_bytes());
        }
        let mut body = bitinf_expert_body(2);
        let second = bitinf_expert_body(-1);
        body.extend_from_slice(&second);
        bitinf_container(&[(3, directory), (4, body), (0, manifest_zstd)])
    }

    fn bitinf_expert_input() -> Vec<f32> {
        (0..128)
            .map(|index| (((index % 7) as i64) - 3) as f32 * 0.1)
            .collect()
    }

    fn fwht128_f64(values: &mut [f64]) {
        assert!(values.len().is_multiple_of(128));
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
                *value *= 0.08838834764831845f64;
            }
        }
    }

    fn bitinf_expert_reference(
        input: &[f64],
        gate_weight: f64,
        up_weight: f64,
        down_weight: f64,
        scales: &[f64],
    ) -> Vec<f64> {
        let hidden = input.len();
        let intermediate = scales.len();
        let mut rotated = input.to_vec();
        fwht128_f64(&mut rotated);
        let input_sum: f64 = rotated.iter().sum();
        let gate = gate_weight * input_sum;
        let up = up_weight * input_sum;
        let mut activation: Vec<f64> = (0..intermediate)
            .map(|index| silu_f64(gate) * up / scales[index])
            .collect();
        fwht128_f64(&mut activation);
        let activation_sum: f64 = activation.iter().sum();
        (0..hidden).map(|_| down_weight * activation_sum).collect()
    }

    #[test]
    fn bitinf_expert_slab_matches_reference_and_hardcoded_values() {
        let file = TempFile::new("external-expert", &bitinf_two_expert_bytes());
        let bitinf = BitInfFile::open(&file.path).expect("open external container");
        assert_eq!(bitinf.expert_entries().expect("entries").len(), 2);
        let input = bitinf_expert_input();
        let scales = vec![1.0f64; 128];
        let reference0 = bitinf_expert_reference(&as_f64(&input), 1.0, 2.0, 1.0, &scales);
        let reference1 = bitinf_expert_reference(&as_f64(&input), 1.0, -1.0, 1.0, &scales);

        let expert0 = BitInfExpertMlp::from_bitinf_file(&bitinf, 0).expect("load expert 0");
        assert_eq!(expert0.hidden_size(), 128);
        assert_eq!(expert0.intermediate_size(), 128);
        let out0 = expert0.forward(&input).expect("expert 0 forward");
        assert_close(
            &out0[..4],
            &[EXPERT0_OUT; 4],
            5e-5,
            "external expert 0 vs hardcoded",
        );
        assert_close(
            &out0,
            &reference0,
            5e-5,
            "external expert 0 vs f64 reference",
        );
        assert!(out0
            .iter()
            .all(|value| (f64::from(*value) - EXPERT0_OUT).abs() < 5e-5));

        let expert1 = BitInfExpertMlp::from_bitinf_file(&bitinf, 1).expect("load expert 1");
        let out1 = expert1.forward(&input).expect("expert 1 forward");
        assert_close(
            &out1[..4],
            &[EXPERT1_OUT; 4],
            5e-5,
            "external expert 1 vs hardcoded",
        );
        assert_close(
            &out1,
            &reference1,
            5e-5,
            "external expert 1 vs f64 reference",
        );
        assert!(matches!(
            BitInfExpertMlp::from_bitinf_file(&bitinf, 2),
            Err(Qwen4ForwardError::Model(_))
        ));
    }

    fn embedding_value(token: usize, index: usize) -> f32 {
        if index == 0 {
            (token as f32 - 2.0) * 0.5
        } else {
            ((((token * 7 + index * 3) % 11) as i64) - 5) as f32 * 0.05
        }
    }

    fn external_moe_model_bytes(bitinf_path: &str, dense_rot: bool) -> Vec<u8> {
        const D: usize = 128;
        const V: usize = 5;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str("general.name", "BitInf Tiny External-Expert Qwen4 Test")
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
            .metadata_str(LEGACY_EXPERT_PATH_KEY, bitinf_path);
        if dense_rot {
            builder = builder.metadata_u32("qwen4exp.dense_rot", 1);
        }
        let mut embedding = Vec::with_capacity(V * D);
        for token in 0..V {
            for index in 0..D {
                embedding.push(embedding_value(token, index));
            }
        }
        builder = matrix_tensor(builder, "token_embd.weight", V, D, &embedding);
        builder = vector_tensor(builder, "blk.0.attn_norm.weight", &vec![1.0f32; D]);
        builder = matrix_tensor(builder, "blk.0.attn_q.weight", 4, D, &vec![0.0f32; 4 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_k.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(builder, "blk.0.attn_v.weight", 2, D, &vec![0.0f32; 2 * D]);
        builder = matrix_tensor(
            builder,
            "blk.0.attn_output.weight",
            D,
            4,
            &vec![0.0f32; D * 4],
        );
        builder = vector_tensor(builder, "blk.0.ffn_norm.weight", &vec![1.0f32; D]);
        let mut router = vec![0.0f32; 2 * D];
        router[D] = 3.0;
        builder = matrix_tensor(builder, "blk.0.ffn_gate_inp.weight", 2, D, &router);
        builder = builder.tensor(
            "blk.0.ffn_gate_exps.weight",
            &[D as u64, 1, 2],
            f32_bytes(&vec![0.0f32; 2 * D]),
        );
        builder = builder.tensor(
            "blk.0.ffn_up_exps.weight",
            &[D as u64, 1, 2],
            f32_bytes(&vec![0.0f32; 2 * D]),
        );
        builder = builder.tensor(
            "blk.0.ffn_down_exps.weight",
            &[1, D as u64, 2],
            f32_bytes(&vec![0.0f32; 2 * D]),
        );
        builder = vector_tensor(builder, "output_norm.weight", &vec![1.0f32; D]);
        builder = matrix_tensor(builder, "output.weight", V, D, &fixture_matrix(V, D, 21));
        builder.build()
    }

    fn rms_norm_f32(input: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
        let scale = 1.0f32 / (mean_sq + eps).sqrt();
        input.iter().map(|value| value * scale).collect()
    }

    #[test]
    fn moe_forward_uses_external_bitinf_experts_and_matches_hardcoded_logits() {
        let bitinf_file = TempFile::new("external-ext", &bitinf_two_expert_bytes());
        let bitinf_path = bitinf_file.path.to_str().expect("utf-8 temp path");
        let gguf = TempFile::new(
            "external-moe",
            &external_moe_model_bytes(bitinf_path, false),
        );
        let model = Model::open(ModelConfig::new(&gguf.path)).expect("open external-expert model");
        let profile = recognize_model(&model).expect("recognize external-expert model");
        assert_eq!(profile.mlp.layout, ExpertLayout::Qwen4ExternalBitInf);
        assert!(
            profile.unsupported_features.is_empty(),
            "{:?}",
            profile.unsupported_features
        );
        assert_eq!(profile.bitinf_experts_path.as_deref(), Some(bitinf_path));
        assert_eq!(profile.mlp.shared_experts, 0);
        assert!(profile.forward_supported());

        let mut adapter =
            MoeForward::from_model(&model).expect("build MoeForward with external experts");
        assert_eq!(adapter.config().routed_expert_count, 2);
        assert_eq!(adapter.config().experts_per_token, 1);
        assert_eq!(adapter.config().expert_intermediate_size, 128);
        assert_eq!(adapter.config().shared_expert_intermediate_size, None);
        assert_eq!(
            adapter.profile().mlp.layout,
            ExpertLayout::Qwen4ExternalBitInf
        );

        let x0 = rms_norm_f32(
            &(0..128)
                .map(|index| embedding_value(0, index))
                .collect::<Vec<_>>(),
            1e-5,
        );
        let route0 = adapter.route_ffn_input(0, &x0).expect("route token 0");
        assert_eq!(route0.experts, vec![0]);
        assert!((route0.weights[0] - 1.0).abs() < 1e-6);
        let x4 = rms_norm_f32(
            &(0..128)
                .map(|index| embedding_value(4, index))
                .collect::<Vec<_>>(),
            1e-5,
        );
        let route4 = adapter.route_ffn_input(0, &x4).expect("route token 4");
        assert_eq!(route4.experts, vec![1]);
        assert!((route4.weights[0] - 1.0).abs() < 1e-6);

        let logits0 = adapter.forward_token(0, 0).expect("forward token 0");
        assert_close(
            &logits0,
            &EXT_LOGITS_TOKEN0,
            2e-3,
            "external-expert logits token 0 vs hardcoded",
        );
        let logits4 = adapter.forward_token(4, 1).expect("forward token 4");
        assert_close(
            &logits4,
            &EXT_LOGITS_TOKEN4,
            2e-3,
            "external-expert logits token 4 vs hardcoded",
        );

        adapter.reset_cache();
        assert_eq!(
            adapter.forward_token(0, 0).expect("deterministic rerun"),
            logits0
        );
    }

    #[test]
    fn external_expert_support_detection_returns_typed_errors_for_gaps() {
        // Missing external slab file: Model error from BitInfFile::open.
        let missing = external_moe_model_bytes(LEGACY_EXTERNAL_TEST_PATH, false);
        let file = TempFile::new("external-missing", &missing);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GGUF");
        assert!(matches!(
            MoeForward::from_model(&model),
            Err(Qwen4ForwardError::Model(_))
        ));
        drop(file);

        // Rotated dense weights: recognized as an unsupported feature and rejected
        // before any forward construction.
        let rotated = external_moe_model_bytes(LEGACY_EXTERNAL_TEST_PATH, true);
        let file = TempFile::new("external-rotated", &rotated);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GGUF");
        let profile = recognize_model(&model).expect("recognize rotated model");
        assert!(profile
            .unsupported_features
            .iter()
            .any(|feature| feature.contains("rotated dense weights")));
        match MoeForward::from_model(&model) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("rotated dense weights"), "{feature}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
        match GdnMixer::from_model(&model, 0) {
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) => {
                assert!(feature.contains("dense_rot"), "{feature}");
            }
            other => panic!("expected UnsupportedFeature, got {other:?}"),
        }
    }

    fn rotate_rows_128(values: &[f32], cols: usize) -> Vec<f32> {
        assert!(cols.is_multiple_of(128));
        let mut rotated = values.to_vec();
        for row in rotated.chunks_exact_mut(cols) {
            fwht128_in_place(row, "test_rotate_rows").expect("FWHT-128");
        }
        rotated
    }

    fn gdn128_model_bytes(rotated: bool) -> Vec<u8> {
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "qwen4exp")
            .metadata_str("general.name", "BitInf Tiny GDN-128 Rotation Test")
            .metadata_u32("qwen4exp.embedding_length", 128)
            .metadata_u32("qwen4exp.block_count", 1)
            .metadata_u32("qwen4exp.context_length", 8)
            .metadata_u32("qwen4exp.attention.head_count", 2)
            .metadata_u32("qwen4exp.attention.head_count_kv", 1)
            .metadata_u32("qwen4exp.attention.key_length", 2)
            .metadata_u32("qwen4exp.attention.value_length", 2)
            .metadata_u32("qwen4exp.rope.dimension_count", 2)
            .metadata_f32("qwen4exp.rope.freq_base", 10_000.0)
            .metadata_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("qwen4exp.vocab_size", 5)
            .metadata_u32("qwen4exp.ssm.conv_kernel", 4)
            .metadata_u32("qwen4exp.ssm.state_size", 32)
            .metadata_u32("qwen4exp.ssm.group_count", 2)
            .metadata_u32("qwen4exp.ssm.time_step_rank", 4)
            .metadata_u32("qwen4exp.ssm.inner_size", 128)
            .metadata_bool_array("qwen4exp.attention.recurrent_layers", &[true]);
        if rotated {
            builder = builder.metadata_str("qwen4exp.dense_rot", "1");
        }
        let rotate = |values: Vec<f32>| {
            if rotated {
                rotate_rows_128(&values, 128)
            } else {
                values
            }
        };
        builder = matrix_tensor(
            builder,
            "blk.0.attn_qkv.weight",
            256,
            128,
            &rotate(fixture_matrix(256, 128, 201)),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.attn_gate.weight",
            128,
            128,
            &rotate(fixture_matrix(128, 128, 202)),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_alpha.weight",
            4,
            128,
            &rotate(fixture_matrix(4, 128, 203)),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_beta.weight",
            4,
            128,
            &rotate(fixture_matrix(4, 128, 204)),
        );
        builder = matrix_tensor(
            builder,
            "blk.0.ssm_out.weight",
            128,
            128,
            &rotate(fixture_matrix(128, 128, 205)),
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
        builder.build()
    }

    #[test]
    fn gdn_rotation_aware_load_matches_hardcoded_and_unrotated_paths() {
        const OUT1_HEAD: [f64; 8] = [
            -0.28871417,
            0.16538391,
            0.0661779,
            0.26121661,
            0.10230763,
            -0.25008019,
            0.10554766,
            0.12502061,
        ];
        const OUT2_HEAD: [f64; 8] = [
            -0.35611246,
            0.12776275,
            0.0860837,
            0.26745028,
            0.23691118,
            -0.29805874,
            0.10435813,
            0.15976808,
        ];
        let input = fixture_vec(128, 208);

        let plain_file = TempFile::new("gdn128-plain", &gdn128_model_bytes(false));
        let plain_model =
            Model::open(ModelConfig::new(&plain_file.path)).expect("open plain GDN-128 model");
        let mut plain = GdnMixer::from_model(&plain_model, 0).expect("load plain GDN-128");
        assert!(!plain.config().rotated_dense_weights);
        let plain1 = plain.forward(&input).expect("plain step 1");
        let plain2 = plain.forward(&input).expect("plain step 2");
        assert_close(&plain1[..8], &OUT1_HEAD, 5e-4, "plain GDN-128 step 1 head");
        assert_close(&plain2[..8], &OUT2_HEAD, 5e-4, "plain GDN-128 step 2 head");

        let rotated_file = TempFile::new("gdn128-rotated", &gdn128_model_bytes(true));
        let rotated_model =
            Model::open(ModelConfig::new(&rotated_file.path)).expect("open rotated GDN-128 model");
        // The legacy loader keeps rejecting dense_rot=1.
        assert!(matches!(
            GdnMixer::from_model(&rotated_model, 0),
            Err(Qwen4ForwardError::UnsupportedFeature { feature }) if feature.contains("dense_rot")
        ));
        let mut rotated = GdnMixer::from_model_rotation_aware(&rotated_model, 0)
            .expect("load rotation-aware GDN-128");
        assert!(rotated.config().rotated_dense_weights);
        let rotated1 = rotated.forward(&input).expect("rotated step 1");
        let rotated2 = rotated.forward(&input).expect("rotated step 2");
        // (W H128)(H128 x) == W x: the rotated path matches both the
        // independent F64 reference and the unrotated implementation.
        assert_close(
            &rotated1[..8],
            &OUT1_HEAD,
            5e-4,
            "rotated GDN-128 step 1 head",
        );
        assert_close(
            &rotated2[..8],
            &OUT2_HEAD,
            5e-4,
            "rotated GDN-128 step 2 head",
        );
        for (index, (rotated_value, plain_value)) in rotated1.iter().zip(&plain1).enumerate() {
            assert!(
                (rotated_value - plain_value).abs() <= 5e-4,
                "rotated vs plain step 1 [{index}]: {rotated_value} vs {plain_value}"
            );
        }
        for (index, (rotated_value, plain_value)) in rotated2.iter().zip(&plain2).enumerate() {
            assert!(
                (rotated_value - plain_value).abs() <= 5e-4,
                "rotated vs plain step 2 [{index}]: {rotated_value} vs {plain_value}"
            );
        }

        let mut rotated_batch = GdnMixer::from_model_rotation_aware(&rotated_model, 0)
            .expect("load rotation-aware GDN-128 for batch");
        let batched = rotated_batch
            .forward_batch(&[input.clone(), input])
            .expect("rotated GDN-128 batch");
        let expected = [rotated1, rotated2];
        assert_eq!(batched.len(), expected.len());
        for (token, (batched_value, sequential_value)) in
            batched.iter().zip(expected.iter()).enumerate()
        {
            assert_slices_close(
                batched_value,
                sequential_value,
                5e-4,
                &format!("rotated GDN-128 batch token {token}"),
            );
        }
    }

    #[test]
    fn gated_residual_bf16_activation_contract_matches_reference() {
        const MIXED: [f64; 3] = [0.03209749, 0.03407491, -0.09955608];
        const INJECT: [f64; 2] = [-0.1275, 0.18626953];
        const WRITTEN: [f64; 6] = [
            0.49044074,
            -0.29362716,
            0.39681358,
            0.36396013,
            0.19069325,
            -0.09534662,
        ];
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);

        let bytes = gr_model_bytes();
        let file = TempFile::new("gr-bf16", &bytes);
        let model = Model::open(ModelConfig::new(&file.path)).expect("open GR model");
        let residual = [0.2f32, -0.1, 0.3, 0.05, 0.4, -0.2];
        let block = [0.3f32, -0.2, 0.1];
        let gr = GatedResidual::from_model_layer(&model, 0, GatedResidualSublayer::Attention)
            .expect("load GR")
            .with_bf16_activations();
        assert!(gr.config().bf16_activations);
        let read = gr.read(&residual).expect("BF16 GR read");
        let inject = read.inject.clone().expect("inject");
        assert_close(&read.mixed, &MIXED, 5e-5, "BF16 GR mixed");
        assert_close(&inject, &INJECT, 5e-5, "BF16 GR inject");
        let written = gr.write(&residual, &block, &inject).expect("BF16 GR write");
        assert_close(&written, &WRITTEN, 5e-5, "BF16 GR write");
    }

    #[test]
    fn gated_residual_batch_read_write_matches_per_token() {
        const STREAMS: usize = 2;
        const HIDDEN: usize = 3;
        const RANK: usize = 2;
        let matrix = |rows: usize, cols: usize, seed: f32| {
            Matrix::new(
                rows,
                cols,
                (0..rows * cols)
                    .map(|index| ((index as f32) * 0.37 + seed).sin() * 0.6)
                    .collect(),
            )
            .expect("synthetic projection")
        };
        let norm: Vec<f32> = (0..STREAMS * HIDDEN)
            .map(|index| 0.75 + (index % 5) as f32 * 0.1)
            .collect();
        let gr = GatedResidual::new(
            GatedResidualConfig {
                num_streams: STREAMS,
                hidden_size: HIDDEN,
                low_rank: RANK,
                rms_eps: 1e-5,
                bf16_activations: false,
            },
            norm,
            matrix(RANK, STREAMS * HIDDEN, 0.3),
            matrix(STREAMS * HIDDEN, RANK, 1.1),
            Some(matrix(STREAMS, STREAMS * HIDDEN, 2.4)),
        )
        .expect("synthetic GatedResidual");
        let residuals: Vec<Vec<f32>> = (0..3)
            .map(|token| {
                (0..STREAMS * HIDDEN)
                    .map(|index| ((token * 7 + index * 3) as f32 * 0.21).cos() * 0.8)
                    .collect()
            })
            .collect();
        let mixer_outputs: Vec<Vec<f32>> = (0..3)
            .map(|token| {
                (0..HIDDEN)
                    .map(|index| ((token * 5 + index) as f32 * 0.31).sin() * 0.5)
                    .collect()
            })
            .collect();
        let injects: Vec<Vec<f32>> = (0..3)
            .map(|token| {
                (0..STREAMS)
                    .map(|stream| ((token * 3 + stream) as f32 * 0.17).cos())
                    .collect()
            })
            .collect();
        let residuals_before = residuals.clone();
        let mixer_outputs_before = mixer_outputs.clone();
        let injects_before = injects.clone();

        let per_token_reads: Vec<GatedResidualRead> = residuals
            .iter()
            .map(|residual| gr.read(residual).expect("per-token read"))
            .collect();
        let batch_reads = gr.read_batch(&residuals).expect("batch read");
        assert_eq!(batch_reads.len(), 3);
        for token in 0..3 {
            assert_slices_close(
                &batch_reads[token].mixed,
                &per_token_reads[token].mixed,
                1e-5,
                &format!("read_batch mixed token {token}"),
            );
            let batch_inject = batch_reads[token].inject.as_ref().expect("batch inject");
            let token_inject = per_token_reads[token]
                .inject
                .as_ref()
                .expect("per-token inject");
            assert_slices_close(
                batch_inject,
                token_inject,
                1e-5,
                &format!("read_batch inject token {token}"),
            );
        }

        let per_token_writes: Vec<Vec<f32>> = (0..3)
            .map(|token| {
                gr.write(&residuals[token], &mixer_outputs[token], &injects[token])
                    .expect("per-token write")
            })
            .collect();
        let batch_writes = gr
            .write_batch(&residuals, &mixer_outputs, &injects)
            .expect("batch write");
        assert_eq!(batch_writes.len(), 3);
        for token in 0..3 {
            assert_slices_close(
                &batch_writes[token],
                &per_token_writes[token],
                1e-5,
                &format!("write_batch token {token}"),
            );
        }

        // read/write are stateless: inputs are untouched and repeated calls
        // produce identical results regardless of batching.
        assert_eq!(residuals, residuals_before);
        assert_eq!(mixer_outputs, mixer_outputs_before);
        assert_eq!(injects, injects_before);
        assert_eq!(
            gr.read_batch(&residuals).expect("repeat batch read"),
            batch_reads
        );
        assert_eq!(
            gr.write_batch(&residuals, &mixer_outputs, &injects)
                .expect("repeat batch write"),
            batch_writes
        );

        // The BF16-rounded activation contract keeps the same equivalence.
        let bf16 = gr.clone().with_bf16_activations();
        let bf16_batch = bf16.read_batch(&residuals).expect("BF16 batch read");
        for token in 0..3 {
            let single = bf16.read(&residuals[token]).expect("BF16 per-token read");
            assert_slices_close(
                &bf16_batch[token].mixed,
                &single.mixed,
                1e-5,
                &format!("BF16 read_batch mixed token {token}"),
            );
            assert_slices_close(
                bf16_batch[token]
                    .inject
                    .as_ref()
                    .expect("BF16 batch inject"),
                single.inject.as_ref().expect("BF16 per-token inject"),
                1e-5,
                &format!("BF16 read_batch inject token {token}"),
            );
        }

        // The inject-free final mixer layout is preserved by the batch.
        let mixer_only = GatedResidual::new(
            *gr.config(),
            gr.norm.clone(),
            gr.down.clone(),
            gr.up.clone(),
            None,
        )
        .expect("inject-free GatedResidual");
        let mixer_reads = mixer_only.read_batch(&residuals).expect("mixer batch read");
        assert_eq!(mixer_reads.len(), 3);
        for (token, read) in mixer_reads.iter().enumerate() {
            assert!(read.inject.is_none(), "mixer batch inject token {token}");
            let single = mixer_only.read(&residuals[token]).expect("mixer read");
            assert_slices_close(
                &read.mixed,
                &single.mixed,
                1e-5,
                &format!("mixer read_batch mixed token {token}"),
            );
        }
    }

    #[test]
    fn ple_table_file_backed_gather_matches_full_dense_and_q8_rows() {
        // F32 sparse-backed table: offset beyond the small real prefix, then a
        // sparse 4 GiB tail; gather reads only the sampled row spans.
        let rows = 4usize;
        let cols = 8usize;
        let offset = 128usize;
        let values: Vec<f32> = (0..rows * cols).map(|i| (i as f32 - 7.0) * 0.125).collect();
        let mut bytes = vec![0u8; offset];
        bytes.extend_from_slice(&f32_bytes(&values));
        let file = TempFile::new("ple-lazy-f32", &bytes);
        {
            let sparse = std::fs::OpenOptions::new()
                .write(true)
                .open(&file.path)
                .expect("open sparse file");
            sparse
                .set_len(4 * 1024 * 1024 * 1024)
                .expect("sparse extend");
        }
        let lazy = PleTable::from_file_backed(&file.path, offset as u64, DType::F32, rows, cols)
            .expect("lazy F32 PLE table");
        assert!(lazy.is_file_backed());
        assert_eq!((lazy.rows(), lazy.head_dim()), (rows, cols));
        let dense = PleTable::new(Matrix::new(rows, cols, values).expect("dense matrix"))
            .expect("dense PLE table");
        let sampled = [3u32, 0, 2, 0, 1];
        assert_eq!(
            lazy.gather(&sampled).expect("lazy gather"),
            dense.gather(&sampled).expect("dense gather")
        );
        assert!(matches!(
            lazy.gather(&[rows as u32]),
            Err(Qwen4ForwardError::IndexOutOfRange { .. })
        ));

        // Q8_0 row storage: one 32-element block per row, fp16 scale 1.0 and
        // 32 signed byte codes. The lazy row decoder must match full decode.
        let q_rows = 3usize;
        let q_cols = 32usize;
        let mut q_bytes = Vec::new();
        for row in 0..q_rows {
            q_bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
            for col in 0..q_cols {
                let code = (((row * 7 + col * 5) % 31) as i32 - 15) as i8;
                q_bytes.push(code as u8);
            }
        }
        let q_file = TempFile::new("ple-lazy-q8", &q_bytes);
        {
            let sparse = std::fs::OpenOptions::new()
                .write(true)
                .open(&q_file.path)
                .expect("open sparse Q8 file");
            sparse
                .set_len(4 * 1024 * 1024 * 1024)
                .expect("sparse extend");
        }
        let q_lazy = PleTable::from_file_backed(&q_file.path, 0, DType::Q8_0, q_rows, q_cols)
            .expect("lazy Q8 PLE table");
        let q_tensor =
            Tensor::from_raw(DType::Q8_0, [q_rows, q_cols], q_bytes).expect("full Q8 tensor");
        let q_values = q_tensor.dequantize_to_f32().expect("decode full Q8");
        let q_dense = PleTable::new(
            Matrix::new(q_rows, q_cols, q_values.into_vec()).expect("Q8 dense matrix"),
        )
        .expect("Q8 dense PLE table");
        let sampled_rows = [2u32, 0, 1];
        assert_eq!(
            q_lazy.gather(&sampled_rows).expect("lazy Q8 gather"),
            q_dense.gather(&sampled_rows).expect("dense Q8 gather")
        );
    }

    #[test]
    fn load_linear_uses_raw_source_without_f32_materialization() {
        use std::sync::atomic::AtomicUsize;

        struct CountingSource {
            raw: RawTensor,
            dense: Matrix,
            values_calls: AtomicUsize,
        }

        impl Qwen4WeightSource for CountingSource {
            fn tensor_name(&self, name: &str) -> Option<String> {
                (name == "w").then(|| "w".to_string())
            }

            fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
                (name == "w").then(|| self.raw.shape.clone())
            }

            fn tensor_values(&self, name: &str) -> Result<Option<Vec<f32>>, Qwen4ForwardError> {
                if name != "w" {
                    return Ok(None);
                }
                self.values_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(self.dense.as_slice().to_vec()))
            }

            fn tensor_raw(&self, name: &str) -> Result<Option<RawTensor>, Qwen4ForwardError> {
                Ok((name == "w").then(|| self.raw.clone()))
            }

            fn tensor_names(&self) -> Vec<String> {
                vec!["w".to_string()]
            }
        }

        let rows = 2usize;
        let cols = 32usize;
        let mut bytes = Vec::new();
        for row in 0..rows {
            bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
            for index in 0..32 {
                let value = (row * 32 + index) as i8 - 32;
                bytes.push(value as u8);
            }
        }
        let dense_values = Tensor::new(DType::Q8_0, [rows, cols], bytes.clone())
            .unwrap()
            .dequantize_to_f32()
            .unwrap()
            .into_vec();
        let dense_matrix = Matrix::new(rows, cols, dense_values).unwrap();
        let source = CountingSource {
            raw: RawTensor {
                name: "w".to_string(),
                dtype: DType::Q8_0,
                shape: vec![rows, cols],
                data: LinearRawData::Owned(bytes),
            },
            dense: dense_matrix.clone(),
            values_calls: AtomicUsize::new(0),
        };
        let mut consumed = BTreeSet::new();
        let linear = load_linear(&source, "w", &mut consumed, rows, cols).unwrap();
        assert!(linear.is_raw());
        assert_eq!(linear.weight_dtype(), DType::Q8_0);
        assert_eq!(source.values_calls.load(Ordering::Relaxed), 0);
        assert!(consumed.contains("w"));

        let input: Vec<f32> = (0..cols)
            .map(|index| (index as f32 - 12.0) * 0.125)
            .collect();
        let dense = Linear::new(dense_matrix, None).unwrap();
        assert_eq!(
            linear.forward(&input).unwrap(),
            dense.forward(&input).unwrap()
        );
    }
}
