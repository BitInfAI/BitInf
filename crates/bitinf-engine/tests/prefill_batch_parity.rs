//! Parity between `BITINF_PREFILL_BATCH=0` (sequential reference) and
//! `BITINF_PREFILL_BATCH=1` (batched prefill) on the same tiny Qwen4 model.
//!
//! The tiny GGUF fixture is intentionally a verbatim copy of the "Normal"
//! hybrid fixture from `qwen4_engine.rs`'s unit tests; integration tests only
//! see the public API, so the fixture builder lives here with no edits to the
//! engine crate.
//!
//! `BITINF_PREFILL_BATCH` is process-global. This test binary has a single
//! test and holds a mutex across the two runs; if more tests are added here,
//! keep them behind the same mutex or run with `--test-threads=1`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use bitinf_engine::model::{Model, ModelConfig};
use bitinf_engine::qwen4_engine::Qwen4Engine;

/// Absolute tolerance for f32 logits. Sequential and batched paths perform the
/// same math with a different accumulation order, so ULP-level drift is
/// expected; 1e-3 is far above that drift for this fixture's O(0.1) logits and
/// still tight enough to reject wrong tokens/gather/scatter results.
const LOGIT_ABS_TOLERANCE: f32 = 1e-3;

/// Environment variable access is process-global; serialize it.
static ENV_LOCK: Mutex<()> = Mutex::new(());

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let unique = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "bitinf-prefill-parity-{tag}-{}-{unique}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write synthetic GGUF file");
        Self { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct PrefillBatchEnv {
    previous: Option<String>,
}

impl PrefillBatchEnv {
    fn set(value: &str) -> Self {
        let previous = std::env::var("BITINF_PREFILL_BATCH").ok();
        // Caller holds `ENV_LOCK`; this test binary only has this test.
        std::env::set_var("BITINF_PREFILL_BATCH", value);
        Self { previous }
    }
}

impl Drop for PrefillBatchEnv {
    fn drop(&mut self) {
        // Caller still holds `ENV_LOCK` for the whole test body.
        match &self.previous {
            Some(value) => std::env::set_var("BITINF_PREFILL_BATCH", value),
            None => std::env::remove_var("BITINF_PREFILL_BATCH"),
        }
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

/// Tiny 2-layer hybrid Qwen4 ("Normal" variant) in-memory GGUF, matching the
/// unit-test fixture in `qwen4_engine.rs`.
fn tiny_hybrid_model_bytes() -> Vec<u8> {
    const TABLE: usize = 50;
    let mut builder = GgufBuilder::new()
        .metadata_str("general.architecture", "qwen4exp")
        .metadata_str(
            "general.name",
            "BitInf Tiny Hybrid Qwen4 Prefill Parity Test",
        )
        .metadata_u32("qwen4exp.embedding_length", 4)
        .metadata_u32("qwen4exp.block_count", 2)
        .metadata_u32("qwen4exp.context_length", 8)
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

    builder = matrix_tensor(
        builder,
        "token_embd.weight",
        5,
        4,
        &fixture_matrix(5, 4, 60),
    );
    builder = matrix_tensor(builder, "output.weight", 5, 4, &fixture_matrix(5, 4, 61));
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
    builder = matrix_tensor(
        builder,
        "per_layer_token_embd.weight",
        TABLE,
        2,
        &fixture_matrix(TABLE, 2, 18),
    );
    builder.build()
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| {
            a.partial_cmp(b)
                .unwrap_or_else(|| panic!("non-finite logits at {i} / {j}: {a}, {b}"))
                .then(i.cmp(j))
        })
        .map(|(index, _)| index)
        .expect("logits must be non-empty")
}

fn build_engine(model: &Model) -> Qwen4Engine {
    Qwen4Engine::from_model(model).expect("build Qwen4Engine from tiny hybrid GGUF")
}

#[test]
fn prefill_batch_matches_sequential_reference() {
    let _env_guard = ENV_LOCK.lock().expect("env mutex poisoned");
    let prompt = [1usize, 2, 3];

    let file = TempFile::new("tiny-hybrid", &tiny_hybrid_model_bytes());
    let model = Model::open(ModelConfig::new(&file.path)).expect("open tiny hybrid model");

    let sequential_logits = {
        let _env = PrefillBatchEnv::set("0");
        let mut engine = build_engine(&model);
        let logits = engine
            .prefill(&prompt, 0)
            .expect("sequential prefill (BITINF_PREFILL_BATCH=0)");
        assert_eq!(engine.position(), prompt.len());
        logits
    };

    // A fresh engine over the same loaded model is the "rebuild/reset" state.
    let batched_logits = {
        let _env = PrefillBatchEnv::set("1");
        let mut engine = build_engine(&model);
        let logits = engine
            .prefill(&prompt, 0)
            .expect("batched prefill (BITINF_PREFILL_BATCH=1)");
        assert_eq!(engine.position(), prompt.len());
        logits
    };

    assert_eq!(
        batched_logits.len(),
        sequential_logits.len(),
        "logit count must match"
    );
    assert_eq!(batched_logits.len(), 5, "tiny fixture vocab size");

    let mut max_abs_diff = 0.0f32;
    for (index, (&sequential, &batched)) in sequential_logits
        .iter()
        .zip(batched_logits.iter())
        .enumerate()
    {
        assert!(
            sequential.is_finite() && batched.is_finite(),
            "logit[{index}] must be finite: sequential={sequential}, batched={batched}"
        );
        let difference = (batched - sequential).abs();
        max_abs_diff = max_abs_diff.max(difference);
        assert!(
            difference <= LOGIT_ABS_TOLERANCE,
            "logit[{index}] differs: sequential={sequential}, batched={batched}, \
             abs diff={difference} > tolerance {LOGIT_ABS_TOLERANCE}"
        );
    }

    let sequential_argmax = argmax(&sequential_logits);
    let batched_argmax = argmax(&batched_logits);
    assert_eq!(
        batched_argmax, sequential_argmax,
        "argmax token must match: sequential={sequential_argmax}, batched={batched_argmax}"
    );

    println!(
        "prefill parity ok: prompt={prompt:?}, tolerance={LOGIT_ABS_TOLERANCE:e}, \
         max_abs_diff={max_abs_diff:e}, argmax={sequential_argmax}, \
         sequential={sequential_logits:?}, batched={batched_logits:?}"
    );
}
