//! End-to-end HTTP tests against an in-process tiny local GGUF model.
//!
//! A synthetic one-layer Llama GGUF + byte-level tokenizer is built in a temp
//! directory. A test-only local engine runs `ModelInferenceEngine` on a
//! blocking task, streams real engine events, and is wired into the server
//! exactly like `bitinf serve --model PATH --tokenizer-dir DIR`: streaming
//! provider on `AppState`, a `LifecycleController` for the lifecycle routes,
//! and optionally the API-key auth middleware. Requests use real TCP/HTTP/1.1
//! against an ephemeral localhost port.

use std::collections::HashSet;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

use bitinf_control::tokenizer::{byte_to_unicode, Tokenizer};
use bitinf_engine::inference::CancelFlag;
use bitinf_engine::model_inference::{
    ModelFinishReason, ModelGenerateParams, ModelInferenceEngine, ModelInferenceError,
};
use bitinf_engine::sampler::SamplerConfig;
use bitinf_serve::engine_bridge::{EngineEvent, EngineRequest};
use bitinf_serve::engine_service::{CancellationToken, EngineServiceError, IncrementalDetokenizer};
use bitinf_serve::lifecycle_routes::{EngineStatus, LifecycleController, LifecycleError};
use bitinf_serve::middleware::AuthState;
use bitinf_serve::monitor::{
    EngineSnapshot, ExpertResidency, GpuSnapshot, HardwareSnapshot, MonitorSnapshot, RamSnapshot,
    RecentRequest,
};
use bitinf_serve::server::legacy_providers::{
    LegacyProviderError, VramDeviceStatus, VramProvider, VramStatus,
};
use bitinf_serve::server::router;
use bitinf_serve::server::streaming_bridge::EngineEventStream;
use bitinf_serve::server::{AppState, ModelMetadata};
use bitinf_serve::tools::{ToolDefinition, ToolRegistry};
use bitinf_serve::web_api_routes::{
    ConfigKeyView, ExpertHeatProfile, ImageGenerationStatus, RuntimeConfigView, SettingsView,
    WebApiError, WebApiProvider,
};

const MODEL: &str = "unknown";
const API_KEY: &str = "test-key";

// ---------------------------------------------------------------------------
// Tiny scripted GGUF + tokenizer fixture
// ---------------------------------------------------------------------------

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

    fn metadata_string_array(mut self, key: &str, values: &[String]) -> Self {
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

    fn tensor_f32(mut self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
        assert_eq!(values.len(), rows * cols);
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

/// Split `script` into unique, at-least-two-byte tokens so the model can spell
/// repeated characters with distinct token ids (its state is the last token).
fn unique_chunks(script: &str, max_chunk: usize) -> Vec<Vec<u8>> {
    let bytes = script.as_bytes();
    assert!(bytes.len() >= 2, "script must have at least two bytes");
    assert!(max_chunk >= 2, "max_chunk must be at least two");
    let mut used: HashSet<Vec<u8>> = HashSet::new();
    let mut chunks = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        let remaining = bytes.len() - index;
        let mut chosen = None;
        for len in (2..=max_chunk.min(remaining)).rev() {
            if remaining - len == 1 {
                continue;
            }
            let chunk = bytes[index..index + len].to_vec();
            if !used.contains(&chunk) {
                chosen = Some((len, chunk));
                break;
            }
        }
        if chosen.is_none() {
            for len in (2..=remaining).rev() {
                let chunk = bytes[index..index + len].to_vec();
                if !used.contains(&chunk) {
                    chosen = Some((len, chunk));
                    break;
                }
            }
        }
        let (len, chunk) = chosen
            .unwrap_or_else(|| panic!("could not split script {script:?} into unique chunks"));
        used.insert(chunk.clone());
        chunks.push(chunk);
        index += len;
    }
    chunks
}

fn base_bytes() -> Vec<u8> {
    let mut bytes = vec![0u8, 10u8];
    bytes.extend(32u8..=126u8);
    bytes
}

fn token_string(bytes: &[u8]) -> String {
    bytes.iter().map(|b| byte_to_unicode(*b)).collect()
}

struct Fixture {
    dir: PathBuf,
    gguf_path: PathBuf,
    tokenizer_dir: PathBuf,
    chunk_ids: Vec<u32>,
    stop_id: u32,
    reasoning_prefix: usize,
}

impl Fixture {
    fn new(tag: &str, script: &str, max_chunk: usize) -> Self {
        Self::build(tag, script, max_chunk, false, 1024, 0)
    }

    /// A model whose first `reasoning_prefix` generated tokens are emitted as
    /// engine reasoning events (thinking/reasoning tokens).
    fn new_with_reasoning(
        tag: &str,
        script: &str,
        max_chunk: usize,
        reasoning_prefix: usize,
    ) -> Self {
        Self::build(tag, script, max_chunk, false, 1024, reasoning_prefix)
    }

    /// A model that emits one chunk forever (until max tokens or cancellation).
    fn new_loop(tag: &str, chunk: &str) -> Self {
        Self::build(tag, chunk, chunk.len().max(2), true, 16384, 0)
    }

    fn build(
        tag: &str,
        script: &str,
        max_chunk: usize,
        loop_forever: bool,
        context_length: u32,
        reasoning_prefix: usize,
    ) -> Self {
        static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
        let unique = NEXT_FIXTURE.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "bitinf-local-api-{tag}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create fixture dir");
        let gguf_path = dir.join("tiny.gguf");
        let tokenizer_dir = dir.join("tokenizer");
        fs::create_dir_all(&tokenizer_dir).expect("create tokenizer dir");

        let base = base_bytes();
        let mut token_keys: Vec<String> = base.iter().map(|b| token_string(&[*b])).collect();
        let stop_id = 0u32;
        let chunks = unique_chunks(script, max_chunk);
        let mut chunk_ids = Vec::new();
        for chunk in &chunks {
            let key = token_string(chunk);
            assert!(!token_keys.contains(&key), "duplicate chunk key {key:?}");
            token_keys.push(key);
            chunk_ids.push(token_keys.len() as u32 - 1);
        }
        let vocab = token_keys.len();
        let d_model = vocab;

        let base_id = |byte: u8| -> u32 {
            base.iter()
                .position(|candidate| *candidate == byte)
                .expect("byte in base vocabulary") as u32
        };
        let start_id = base_id(b'\n');

        // `want[state]` is the next token id produced after `state`.
        let mut want = vec![stop_id; vocab];
        want[start_id as usize] = chunk_ids[0];
        for pair in chunk_ids.windows(2) {
            want[pair[0] as usize] = pair[1];
        }
        let last = *chunk_ids.last().expect("chunk");
        want[last as usize] = if loop_forever { last } else { stop_id };

        // One-hot token embeddings and an LM head that maps each state's
        // one-hot embedding to the script's next token.
        let mut embeddings = vec![0.0f32; vocab * d_model];
        for state in 0..vocab {
            embeddings[state * d_model + state] = 1.0;
        }
        let mut output = vec![0.0f32; vocab * d_model];
        for state in 0..vocab {
            let next = want[state] as usize;
            output[next * d_model + state] = 1.0;
        }

        let zeros = vec![0.0f32; d_model * d_model];
        let ones = vec![1.0f32; d_model];
        let rope_dimensions = (d_model / 2 * 2).max(2);
        let gguf = GgufBuilder::new()
            .metadata_str("general.architecture", "llama")
            .metadata_str("general.name", "tiny local api fixture")
            .metadata_u32("llama.embedding_length", d_model as u32)
            .metadata_u32("llama.block_count", 1)
            .metadata_u32("llama.context_length", context_length)
            .metadata_u32("llama.attention.head_count", 1)
            .metadata_u32("llama.attention.head_count_kv", 1)
            .metadata_u32("llama.attention.key_length", d_model as u32)
            .metadata_u32("llama.attention.value_length", d_model as u32)
            .metadata_u32("llama.rope.dimension_count", rope_dimensions as u32)
            .metadata_f32("llama.rope.freq_base", 10_000.0)
            .metadata_u32("llama.feed_forward_length", d_model as u32)
            .metadata_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("llama.vocab_size", vocab as u32)
            .metadata_string_array("tokenizer.ggml.tokens", &token_keys)
            .tensor_f32("token_embd.weight", vocab, d_model, &embeddings)
            .tensor_f32_1d("blk.0.attn_norm.weight", &ones)
            .tensor_f32("blk.0.attn_q.weight", d_model, d_model, &zeros)
            .tensor_f32("blk.0.attn_k.weight", d_model, d_model, &zeros)
            .tensor_f32("blk.0.attn_v.weight", d_model, d_model, &zeros)
            .tensor_f32("blk.0.attn_output.weight", d_model, d_model, &zeros)
            .tensor_f32_1d("blk.0.ffn_norm.weight", &ones)
            .tensor_f32("blk.0.ffn_gate.weight", d_model, d_model, &zeros)
            .tensor_f32("blk.0.ffn_up.weight", d_model, d_model, &zeros)
            .tensor_f32("blk.0.ffn_down.weight", d_model, d_model, &zeros)
            .tensor_f32_1d("output_norm.weight", &ones)
            .tensor_f32("output.weight", vocab, d_model, &output)
            .build();
        fs::write(&gguf_path, gguf).expect("write tiny gguf");

        let vocab_json: serde_json::Map<String, Value> = token_keys
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), json!(id)))
            .collect();
        fs::write(
            tokenizer_dir.join("vocab.json"),
            serde_json::to_string(&vocab_json).expect("serialize vocab"),
        )
        .expect("write vocab");
        fs::write(tokenizer_dir.join("merges.txt"), "").expect("write merges");
        fs::write(
            tokenizer_dir.join("token_type.json"),
            serde_json::to_string(&vec![0_i64; vocab]).expect("serialize token types"),
        )
        .expect("write token types");

        Self {
            dir,
            gguf_path,
            tokenizer_dir,
            chunk_ids,
            stop_id,
            reasoning_prefix,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

// ---------------------------------------------------------------------------
// Test-only local engine wired through the real streaming provider
// ---------------------------------------------------------------------------

struct LoadedModel {
    engine: ModelInferenceEngine,
    tokenizer: Arc<Tokenizer>,
}

struct Shared {
    model: Mutex<Option<LoadedModel>>,
    loaded: AtomicBool,
    busy: AtomicBool,
    queued: AtomicUsize,
}

struct TestEngine {
    shared: Arc<Shared>,
    stop_id: u32,
    reasoning_prefix: usize,
    seen_seeds: Mutex<Vec<Option<u64>>>,
}

impl TestEngine {
    fn start(fixture: &Fixture) -> Self {
        let tokenizer =
            Arc::new(Tokenizer::from_dir(&fixture.tokenizer_dir).expect("load fixture tokenizer"));
        let engine = ModelInferenceEngine::load(&fixture.gguf_path).expect("load fixture gguf");
        Self {
            shared: Arc::new(Shared {
                model: Mutex::new(Some(LoadedModel { engine, tokenizer })),
                loaded: AtomicBool::new(true),
                busy: AtomicBool::new(false),
                queued: AtomicUsize::new(0),
            }),
            stop_id: fixture.stop_id,
            reasoning_prefix: fixture.reasoning_prefix,
            seen_seeds: Mutex::new(Vec::new()),
        }
    }

    fn status(&self) -> (bool, bool, usize) {
        (
            self.shared.loaded.load(Ordering::SeqCst),
            self.shared.busy.load(Ordering::SeqCst),
            self.shared.queued.load(Ordering::SeqCst),
        )
    }

    fn complete_stream(
        self: &Arc<Self>,
        request: EngineRequest,
        cancel: CancellationToken,
    ) -> EngineEventStream {
        self.seen_seeds.lock().unwrap().push(request.seed);
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        let shared = Arc::clone(&self.shared);
        let cancel_flag = CancelFlag::new();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let watch_cancel = cancel.clone();
        let watch_flag = cancel_flag.clone();
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::spawn(async move {
                tokio::select! {
                    _ = watch_cancel.cancelled() => watch_flag.cancel(),
                    _ = done_rx => {}
                }
            });
        }
        let stop_id = self.stop_id;
        let reasoning_prefix = self.reasoning_prefix;
        shared.queued.fetch_add(1, Ordering::SeqCst);
        tokio::task::spawn_blocking(move || {
            let mut guard = shared
                .model
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            shared.queued.fetch_sub(1, Ordering::SeqCst);
            let Some(loaded) = guard.as_mut() else {
                let _ = sender.send(Ok(EngineEvent::Error {
                    message: "local engine has been unloaded".to_string(),
                    code: None,
                }));
                return;
            };
            shared.busy.store(true, Ordering::SeqCst);
            generate_local(
                loaded,
                &request,
                Some(cancel_flag),
                stop_id,
                reasoning_prefix,
                &sender,
            );
            shared.busy.store(false, Ordering::SeqCst);
            drop(done_tx);
        });
        EngineEventStream::from_receiver(receiver, cancel)
    }
}

fn emit_error(
    sender: &tokio::sync::mpsc::UnboundedSender<Result<EngineEvent, EngineServiceError>>,
    message: String,
) {
    let _ = sender.send(Ok(EngineEvent::Error {
        message,
        code: None,
    }));
}

fn generate_local(
    loaded: &mut LoadedModel,
    request: &EngineRequest,
    cancel: Option<CancelFlag>,
    stop_id: u32,
    reasoning_prefix: usize,
    sender: &tokio::sync::mpsc::UnboundedSender<Result<EngineEvent, EngineServiceError>>,
) {
    let prompt = request.prompt.as_str();
    let tokenizer = &loaded.tokenizer;
    let prompt_ids = match tokenizer.encode(prompt, true) {
        Ok(ids) => ids,
        Err(error) => {
            emit_error(sender, format!("prompt tokenization failed: {error}"));
            return;
        }
    };
    if prompt_ids.is_empty() {
        emit_error(sender, "prompt tokenized to zero tokens".to_string());
        return;
    }
    let context = loaded.engine.context_length();
    if prompt_ids.len() >= context {
        emit_error(
            sender,
            format!(
                "prompt is too long: {} tokens for a {}-token context",
                prompt_ids.len(),
                context
            ),
        );
        return;
    }
    let remaining = context - prompt_ids.len();
    let max_new_tokens = match request.max_new_tokens {
        Some(limit) if limit < 0 => remaining,
        Some(limit) => (limit as usize).clamp(1, remaining),
        None => 64usize.min(remaining),
    };
    let temperature = request.temperature.unwrap_or(0.0);
    let temperature = if temperature.is_finite() && temperature > 0.0 {
        temperature as f32
    } else {
        0.0
    };
    let params = ModelGenerateParams {
        max_new_tokens,
        stop_token_ids: vec![stop_id],
        stop_strings: Vec::new(),
        sampling: SamplerConfig {
            temperature,
            seed: request.seed.unwrap_or(0),
            ..SamplerConfig::default()
        },
        cancel: cancel.clone(),
        max_context_tokens: Some(context),
    };

    let mut detokenizer = IncrementalDetokenizer::new(Arc::clone(tokenizer));
    let mut emitted_bytes = 0usize;
    let mut emitted_tokens = 0usize;
    let cancel_for_callback = cancel.clone();
    let result = loaded.engine.generate_from_token_ids(
        &prompt_ids,
        &params,
        |token_id| {
            detokenizer.push(i64::from(token_id)).map_err(|error| {
                ModelInferenceError::Detokenization {
                    token_id,
                    message: error.to_string(),
                }
            })
        },
        |_token_id, delta| {
            if !delta.is_empty() {
                emitted_bytes += delta.len();
                let event = if emitted_tokens < reasoning_prefix {
                    EngineEvent::Reasoning {
                        text: delta.to_owned(),
                    }
                } else {
                    EngineEvent::Token {
                        text: delta.to_owned(),
                    }
                };
                emitted_tokens += 1;
                let _ = sender.send(Ok(event));
            }
            !cancel_for_callback
                .as_ref()
                .is_some_and(CancelFlag::is_cancelled)
        },
    );
    let output = match result {
        Ok(output) => output,
        Err(error) => {
            emit_error(sender, format!("local engine failed: {error}"));
            return;
        }
    };
    if let Some(tail) = output.text.get(emitted_bytes..) {
        if !tail.is_empty() {
            let _ = sender.send(Ok(EngineEvent::Token {
                text: tail.to_owned(),
            }));
        }
    }
    let finish = match output.finish_reason {
        ModelFinishReason::StopToken { .. } | ModelFinishReason::StopString { .. } => "stop",
        ModelFinishReason::MaxNew | ModelFinishReason::ContextLength => "length",
        ModelFinishReason::Cancelled => "cancel",
    };
    let reasoning_tokens = reasoning_prefix.min(output.generated_tokens) as u64;
    let _ = sender.send(Ok(EngineEvent::Done {
        finish: finish.to_string(),
        prompt_tokens: output.prompt_tokens as u64,
        completion_tokens: output.generated_tokens as u64,
        cached_tokens: 0,
        reasoning_tokens,
    }));
}

struct TestLifecycle {
    engine: Arc<TestEngine>,
    model: String,
}

impl TestLifecycle {
    fn new(engine: Arc<TestEngine>, model: impl Into<String>) -> Self {
        Self {
            engine,
            model: model.into(),
        }
    }

    fn check_model(&self, model: Option<&str>) -> Result<(), LifecycleError> {
        match model {
            Some(requested) if requested != self.model => {
                Err(LifecycleError::model_not_found(requested))
            }
            _ => Ok(()),
        }
    }

    fn snapshot(&self) -> EngineStatus {
        let (loaded, busy, queued) = self.engine.status();
        EngineStatus {
            loaded,
            busy,
            queued: u32::try_from(queued).unwrap_or(u32::MAX),
            model: Some(self.model.clone()),
            engine: Some("bitinf-local".to_string()),
        }
    }
}

impl LifecycleController for TestLifecycle {
    fn status(&self) -> Result<EngineStatus, LifecycleError> {
        Ok(self.snapshot())
    }

    fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        if self.engine.shared.loaded.load(Ordering::SeqCst) {
            return Ok(self.snapshot());
        }
        Err(LifecycleError::conflict(
            "local engine was stopped by unload and cannot be started again in place; restart bitinf serve",
        ))
    }

    fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        if !self.engine.shared.loaded.load(Ordering::SeqCst) {
            return Ok(self.snapshot());
        }
        if self.engine.shared.busy.load(Ordering::SeqCst)
            || self.engine.shared.queued.load(Ordering::SeqCst) > 0
        {
            return Err(LifecycleError::conflict("a request is running or queued"));
        }
        let mut guard = self
            .engine
            .shared
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
        self.engine.shared.loaded.store(false, Ordering::SeqCst);
        drop(guard);
        Ok(self.snapshot())
    }
}

fn build_state(engine: Arc<TestEngine>, with_auth: bool) -> AppState {
    let provider_engine = Arc::clone(&engine);
    let mut state = AppState::starting_now("bitinf", MODEL, env!("CARGO_PKG_VERSION"))
        .with_engine_stream(move |request, cancel| provider_engine.complete_stream(request, cancel))
        .with_lifecycle_controller(TestLifecycle::new(engine, MODEL));
    if with_auth {
        state = state.with_auth(AuthState::from_keys([API_KEY]));
    }
    state
}

struct TestServer {
    addr: SocketAddr,
    handle: JoinHandle<()>,
    #[allow(dead_code)]
    engine: Arc<TestEngine>,
    #[allow(dead_code)]
    fixture: Fixture,
}

impl TestServer {
    async fn start(script: &str, max_chunk: usize, with_auth: bool) -> Self {
        let fixture = Fixture::new("http", script, max_chunk);
        Self::from_fixture(fixture, with_auth).await
    }

    async fn start_loop(chunk: &str, with_auth: bool) -> Self {
        let fixture = Fixture::new_loop("loop", chunk);
        Self::from_fixture(fixture, with_auth).await
    }

    async fn start_reasoning(
        script: &str,
        max_chunk: usize,
        reasoning_prefix: usize,
        with_auth: bool,
    ) -> Self {
        let fixture = Fixture::new_with_reasoning("reasoning", script, max_chunk, reasoning_prefix);
        Self::from_fixture(fixture, with_auth).await
    }

    async fn from_fixture(fixture: Fixture, with_auth: bool) -> Self {
        let engine = Arc::new(TestEngine::start(&fixture));
        let state = build_state(Arc::clone(&engine), with_auth);
        serve_test_state(fixture, engine, state).await
    }

    async fn stop(self) {
        self.handle.abort();
        let _ = self.handle.await;
    }
}

async fn serve_test_state(
    fixture: Fixture,
    engine: Arc<TestEngine>,
    state: AppState,
) -> TestServer {
    let app = router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    TestServer {
        addr,
        handle,
        engine,
        fixture,
    }
}

struct TestWebApi;

impl WebApiProvider for TestWebApi {
    fn config(&self) -> Result<RuntimeConfigView, WebApiError> {
        Ok(RuntimeConfigView {
            file: "run.json".to_owned(),
            keys: vec![ConfigKeyView {
                key: "temperature".to_owned(),
                value: json!(0.6),
                help: "sampling temperature".to_owned(),
                kind: "number".to_owned(),
                choices: None,
            }],
            note: "Saved to the run config; used from the next start of the model.".to_owned(),
        })
    }

    fn settings(&self) -> SettingsView {
        SettingsView {
            shared: true,
            defaults: json!({"temperature": 0.6}),
        }
    }

    fn expert_profile(&self) -> Option<ExpertHeatProfile> {
        Some(ExpertHeatProfile {
            every_min: Some(5.0),
            saved_at: Some(1_700_000_000.0),
            layers: 2,
            experts: 4,
            ranked: 3,
            rank: vec![0, -1, 1, -1, 2, -1, -1, -1],
        })
    }

    fn monitor(&self) -> MonitorSnapshot {
        MonitorSnapshot {
            sampled_at: Some(1_700_000_001.5),
            state_raw: "idle".to_owned(),
            speed_tok_s: Some(20.0),
            speed_history: vec![Some(10.0), Some(30.0)],
            hardware: HardwareSnapshot {
                gpu: GpuSnapshot {
                    name: Some("Fake GPU".to_owned()),
                    vram_used_gib: Some(1.0),
                    vram_total_gib: Some(8.0),
                    util_pct: Some(50.0),
                    temp_c: Some(60.0),
                    power_w: Some(100.0),
                    power_limit_w: Some(200.0),
                    ..Default::default()
                },
                ram: RamSnapshot {
                    used_gib: Some(4.0),
                    total_gib: Some(8.0),
                },
                ..Default::default()
            },
            engine: EngineSnapshot {
                expert_slots: Some(2.0),
                experts: Some(8.0),
                expert_cache_mib: Some(64.0),
                expert_cache_gib: Some(0.0625),
                expert_residency: ExpertResidency::from_counts(Some(2.0), Some(8.0)),
                ..Default::default()
            },
            recent: vec![RecentRequest {
                time: Some(1_700_000_001.0),
                state: "Done".to_owned(),
                prompt_tokens: Some(10.0),
                reused_tokens: Some(2.0),
                output_tokens: Some(5.0),
                tps: Some(20.0),
                duration_s: Some(0.25),
            }],
            ..Default::default()
        }
    }

    fn images_status(&self) -> ImageGenerationStatus {
        ImageGenerationStatus {
            enabled: true,
            model: Some("image-test".to_owned()),
            backend: Some("fake".to_owned()),
            ..Default::default()
        }
    }
}

type VramControl = Option<(Option<u64>, Option<u64>)>;

#[derive(Clone, Default)]
struct FakeVramProvider {
    last_control: Arc<Mutex<VramControl>>,
    queries: Arc<Mutex<Vec<Option<u64>>>>,
}

impl FakeVramProvider {
    fn status(reserve_mib: Option<u64>, free_mib: u64) -> VramStatus {
        let mut per_device = std::collections::BTreeMap::new();
        per_device.insert(
            "0".to_owned(),
            VramDeviceStatus {
                mapped_mib: 1024,
                free_mib,
            },
        );
        VramStatus {
            reserve_mib,
            vram_free_mib: Some(free_mib),
            expert_slots: Some(6),
            expert_cache_mib: Some(512),
            per_device,
        }
    }
}

impl VramProvider for FakeVramProvider {
    fn query(&self, device: Option<u64>) -> Result<VramStatus, LegacyProviderError> {
        self.queries.lock().unwrap().push(device);
        Ok(Self::status(Some(1024), 2048))
    }

    fn reserve(
        &self,
        reserve_mib: Option<u64>,
        device: Option<u64>,
    ) -> Result<VramStatus, LegacyProviderError> {
        *self.last_control.lock().unwrap() = Some((reserve_mib, device));
        let free = reserve_mib
            .map(|reserve| 4096u64.saturating_sub(reserve))
            .unwrap_or(3072);
        Ok(Self::status(reserve_mib, free))
    }
}

struct LegacyConfigProvider;

impl WebApiProvider for LegacyConfigProvider {
    // config()/update_config() inherit the default
    // 503 runtime_config_unavailable, which the server maps to reference's
    // 404 "started without a run config" envelope.
    fn settings(&self) -> SettingsView {
        SettingsView {
            shared: true,
            defaults: json!({
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "penalty_last_n": 64,
                "max_tokens": 128,
                "seed": 7
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Raw HTTP/1.1 test client
// ---------------------------------------------------------------------------

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|error| panic!("body is not JSON ({error}): {:?}", self.body))
    }
}

fn decode_chunked(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((size_line, tail)) = rest.split_once("\r\n") {
        let size_text = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).unwrap_or(0);
        if size == 0 {
            break;
        }
        if tail.len() < size + 2 {
            out.push_str(tail);
            break;
        }
        out.push_str(&tail[..size]);
        rest = &tail[size + 2..];
    }
    out
}

fn parse_http_response(raw: &str) -> HttpResponse {
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("malformed HTTP response: {raw:?}"));
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("malformed status line in {head:?}"));
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| {
            line.split_once(':')
                .map(|(key, value)| (key.trim().to_ascii_lowercase(), value.trim().to_string()))
        })
        .collect();
    let chunked = headers.iter().any(|(key, value)| {
        key == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked")
    });
    let body = if chunked {
        decode_chunked(body)
    } else {
        body.to_string()
    };
    HttpResponse {
        status,
        headers,
        body,
    }
}

async fn http_call_extra(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("\r\n");
    request.push_str(body);
    stream.write_all(request.as_bytes()).await.expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read");
    parse_http_response(&String::from_utf8_lossy(&raw))
}

async fn http_call(
    addr: SocketAddr,
    method: &str,
    path: &str,
    api_key: Option<&str>,
    body: &str,
) -> HttpResponse {
    match api_key {
        Some(key) => http_call_extra(addr, method, path, &[("x-api-key", key)], body).await,
        None => http_call_extra(addr, method, path, &[], body).await,
    }
}

fn openai_sse_chunks(body: &str) -> (Vec<Value>, bool) {
    let mut chunks = Vec::new();
    let mut done = false;
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload.trim() == "[DONE]" {
            done = true;
            continue;
        }
        chunks.push(serde_json::from_str(payload).expect("SSE JSON chunk"));
    }
    (chunks, done)
}

fn named_sse_events(body: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    for block in body.split("\n\n") {
        let mut name = None;
        let mut data = None;
        for line in block.lines() {
            if let Some(value) = line.strip_prefix("event: ") {
                name = Some(value.to_string());
            } else if let Some(value) = line.strip_prefix("data: ") {
                data = Some(serde_json::from_str::<Value>(value).expect("event JSON"));
            }
        }
        if let (Some(name), Some(data)) = (name, data) {
            events.push((name, data));
        }
    }
    events
}

fn chat_body(stream: bool) -> String {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "stream": stream,
        "stream_options": {"include_usage": true},
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_json_success_for_all_api_shapes_and_models_list() {
    let server = TestServer::start("World", 2, false).await;

    let models = http_call(server.addr, "GET", "/v1/models", None, "").await;
    assert_eq!(models.status, 200, "models body: {}", models.body);
    assert_eq!(models.header("content-type"), Some("application/json"));
    let models_body = models.json();
    assert_eq!(models_body["object"], "list");
    assert_eq!(models_body["data"][0]["id"], MODEL);
    assert_eq!(models_body["data"][0]["object"], "model");

    // OpenAI chat JSON.
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
        })
        .to_string(),
    )
    .await;
    assert_eq!(chat.status, 200, "chat body: {}", chat.body);
    let chat_body = chat.json();
    assert_eq!(chat_body["object"], "chat.completion");
    assert_eq!(chat_body["choices"][0]["message"]["content"], "World");
    assert_eq!(chat_body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        chat_body["usage"]["completion_tokens"],
        server.fixture.chunk_ids.len() as u64
    );
    let prompt_tokens = chat_body["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt");
    assert!(prompt_tokens > 0);
    assert_eq!(
        chat_body["usage"]["total_tokens"],
        prompt_tokens + server.fixture.chunk_ids.len() as u64
    );

    // Anthropic Messages JSON.
    let messages = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_eq!(messages.status, 200, "messages body: {}", messages.body);
    let messages_body = messages.json();
    assert_eq!(messages_body["type"], "message");
    assert_eq!(messages_body["role"], "assistant");
    assert_eq!(messages_body["content"][0]["type"], "text");
    assert_eq!(messages_body["content"][0]["text"], "World");
    assert_eq!(messages_body["stop_reason"], "end_turn");
    assert_eq!(
        messages_body["usage"]["output_tokens"],
        server.fixture.chunk_ids.len() as u64
    );

    // OpenAI Responses JSON.
    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": 64,
        })
        .to_string(),
    )
    .await;
    assert_eq!(responses.status, 200, "responses body: {}", responses.body);
    let responses_body = responses.json();
    assert_eq!(responses_body["object"], "response");
    assert_eq!(responses_body["status"], "completed");
    assert_eq!(responses_body["output"][0]["type"], "message");
    assert_eq!(
        responses_body["output"][0]["content"][0]["type"],
        "output_text"
    );
    assert_eq!(responses_body["output"][0]["content"][0]["text"], "World");
    assert_eq!(
        responses_body["usage"]["output_tokens"],
        server.fixture.chunk_ids.len() as u64
    );
    let input_tokens = responses_body["usage"]["input_tokens"]
        .as_u64()
        .expect("input tokens");
    assert!(input_tokens > 0);
    assert_eq!(
        responses_body["usage"]["total_tokens"],
        input_tokens + server.fixture.chunk_ids.len() as u64
    );

    // Existing routes stay healthy.
    let health = http_call(server.addr, "GET", "/health", None, "").await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["status"], "ok");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_stream_event_sequences_usage_and_finish() {
    let server = TestServer::start("World", 2, false).await;

    // OpenAI chat SSE.
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_body(true),
    )
    .await;
    assert_eq!(chat.status, 200, "chat stream body: {}", chat.body);
    assert_eq!(chat.header("content-type"), Some("text/event-stream"));
    assert_eq!(chat.header("cache-control"), Some("no-cache"));
    assert_eq!(chat.header("x-accel-buffering"), Some("no"));
    let (chunks, done) = openai_sse_chunks(&chat.body);
    assert!(done, "stream must end with [DONE]: {}", chat.body);
    let role = chunks
        .iter()
        .find(|chunk| chunk["choices"][0]["delta"]["role"] == "assistant")
        .expect("assistant role chunk");
    assert_eq!(role["choices"][0]["delta"]["content"], "");
    let mut content = String::new();
    let mut finish = None;
    let mut usage = None;
    for chunk in &chunks {
        if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(text);
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            finish = Some(reason.to_string());
        }
        if chunk.get("usage").is_some_and(Value::is_object) {
            usage = Some(chunk["usage"].clone());
        }
    }
    assert_eq!(content, "World");
    assert_eq!(finish.as_deref(), Some("stop"));
    let usage = usage.expect("streamed usage");
    assert_eq!(
        usage["completion_tokens"],
        server.fixture.chunk_ids.len() as u64
    );
    assert!(usage["prompt_tokens"].as_u64().expect("prompt") > 0);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap()
    );

    // Anthropic Messages SSE.
    let messages = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        messages.status, 200,
        "messages stream body: {}",
        messages.body
    );
    assert_eq!(messages.header("content-type"), Some("text/event-stream"));
    let events = named_sse_events(&messages.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    assert!(names.contains(&"content_block_start"));
    assert!(names.contains(&"content_block_delta"));
    assert!(names.contains(&"content_block_stop"));
    assert!(names.contains(&"message_delta"));
    let mut text = String::new();
    let mut stop_reason = None;
    let mut output_tokens = None;
    for (name, data) in &events {
        if name == "content_block_delta" {
            if let Some(delta) = data["delta"]["text"].as_str() {
                text.push_str(delta);
            }
        }
        if name == "message_delta" {
            stop_reason = data["delta"]["stop_reason"].as_str().map(str::to_string);
            output_tokens = data["usage"]["output_tokens"].as_u64();
        }
    }
    assert_eq!(text, "World");
    assert_eq!(stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(output_tokens, Some(server.fixture.chunk_ids.len() as u64));

    // OpenAI Responses SSE.
    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": 64,
            "stream": true,
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        responses.status, 200,
        "responses stream body: {}",
        responses.body
    );
    let events = named_sse_events(&responses.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"response.created"));
    assert_eq!(names.last(), Some(&"response.completed"));
    for required in [
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
    ] {
        assert!(names.contains(&required), "missing {required}: {names:?}");
    }
    let mut text = String::new();
    let mut chatty = true;
    let mut previous_sequence = None;
    for (name, data) in &events {
        if let Some(sequence) = data["sequence_number"].as_u64() {
            if let Some(previous) = previous_sequence {
                assert_eq!(
                    sequence,
                    previous + 1,
                    "sequence numbers must be contiguous"
                );
            }
            previous_sequence = Some(sequence);
        }
        if name == "response.output_text.delta" {
            text.push_str(data["delta"].as_str().unwrap());
        }
        if name == "response.completed" {
            let response = &data["response"];
            assert_eq!(response["status"], "completed");
            assert_eq!(response["output"][0]["content"][0]["text"], "World");
            assert_eq!(
                response["usage"]["output_tokens"],
                server.fixture.chunk_ids.len() as u64
            );
            let input = response["usage"]["input_tokens"].as_u64().unwrap();
            assert_eq!(
                response["usage"]["total_tokens"],
                input + server.fixture.chunk_ids.len() as u64
            );
            chatty = false;
        }
    }
    assert!(!chatty, "response.completed must carry the final response");
    assert_eq!(text, "World");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_tools_parsing_and_structured_output() {
    let tool_script =
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let server = TestServer::start(tool_script, 12, false).await;
    let response = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "look it up"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look a value up",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"]
                    }
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status, 200, "tool body: {}", response.body);
    let body = response.json();
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    let arguments: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({"q": "x"}));
    server.stop().await;

    // Structured JSON output: response_format json_schema requires a valid
    // object and a normal finish reason.
    let structured = TestServer::start(r#"{"answer":"ok"}"#, 6, false).await;
    let response = http_call(
        structured.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "answer"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                        "additionalProperties": false
                    }
                }
            }
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status, 200, "structured body: {}", response.body);
    let body = response.json();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        r#"{"answer":"ok"}"#
    );
    structured.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_lifecycle_routes_and_auth_middleware() {
    let server = TestServer::start("World", 2, true).await;

    // Auth middleware protects models/chat/lifecycle, exempts health.
    let unauthorized = http_call(server.addr, "GET", "/v1/models", None, "").await;
    assert_eq!(unauthorized.status, 401, "body: {}", unauthorized.body);
    assert_eq!(unauthorized.json()["error"]["type"], "authentication_error");
    let unauthorized_chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_body(false),
    )
    .await;
    assert_eq!(unauthorized_chat.status, 401);
    let health = http_call(server.addr, "GET", "/health", None, "").await;
    assert_eq!(health.status, 200);

    let models = http_call(server.addr, "GET", "/v1/models", Some(API_KEY), "").await;
    assert_eq!(models.status, 200, "body: {}", models.body);
    assert_eq!(models.json()["data"][0]["id"], MODEL);

    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        Some(API_KEY),
        &chat_body(false),
    )
    .await;
    assert_eq!(chat.status, 200, "body: {}", chat.body);
    assert_eq!(chat.json()["choices"][0]["message"]["content"], "World");

    // Status and idempotent load.
    let status = http_call(server.addr, "GET", "/v1/engine/status", Some(API_KEY), "").await;
    assert_eq!(status.status, 200, "body: {}", status.body);
    let status_body = status.json();
    assert_eq!(status_body["loaded"], true);
    assert_eq!(status_body["busy"], false);
    assert_eq!(status_body["model"], MODEL);
    assert_eq!(status_body["engine"], "bitinf-local");

    let load = http_call(server.addr, "POST", "/v1/models/load", Some(API_KEY), "{}").await;
    assert_eq!(load.status, 200, "body: {}", load.body);
    let load_body = load.json();
    assert_eq!(load_body["status"], "loaded");
    assert_eq!(load_body["loaded"], true);

    let mismatch = http_call(
        server.addr,
        "POST",
        "/v1/models/load",
        Some(API_KEY),
        r#"{"model":"other"}"#,
    )
    .await;
    assert_eq!(mismatch.status, 404, "body: {}", mismatch.body);
    assert_eq!(mismatch.json()["error"]["code"], "model_not_found");

    // Unload stops the local engine; status reflects it, second unload is
    // idempotent, and load afterwards is the typed conflict.
    let unload = http_call(
        server.addr,
        "POST",
        "/v1/models/unload",
        Some(API_KEY),
        "{}",
    )
    .await;
    assert_eq!(unload.status, 200, "body: {}", unload.body);
    let unload_body = unload.json();
    assert_eq!(unload_body["status"], "unloaded");
    assert_eq!(unload_body["loaded"], false);

    let status = http_call(server.addr, "GET", "/api/engine/status", Some(API_KEY), "").await;
    assert_eq!(status.status, 200, "body: {}", status.body);
    assert_eq!(status.json()["loaded"], false);

    let unload_again = http_call(server.addr, "POST", "/v1/models/unload", Some(API_KEY), "").await;
    assert_eq!(unload_again.status, 200, "body: {}", unload_again.body);
    assert_eq!(unload_again.json()["status"], "unloaded");

    let load_after = http_call(server.addr, "POST", "/v1/models/load", Some(API_KEY), "{}").await;
    assert_eq!(load_after.status, 409, "body: {}", load_after.body);
    assert_eq!(load_after.json()["error"]["type"], "model_busy");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_prompt_error_is_reported_in_json_and_sse() {
    let server = TestServer::start("World", 2, false).await;
    let huge = "a".repeat(2000);
    let request = json!({
        "model": MODEL,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": huge}],
    })
    .to_string();
    let response = http_call(server.addr, "POST", "/v1/chat/completions", None, &request).await;
    assert_eq!(response.status, 500, "body: {}", response.body);
    let body = response.json();
    assert_eq!(body["error"]["type"], "server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));

    let stream_request = json!({
        "model": MODEL,
        "max_tokens": 8,
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "a".repeat(2000)}],
    })
    .to_string();
    let response = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &stream_request,
    )
    .await;
    assert_eq!(response.status, 200, "stream body: {}", response.body);
    assert!(
        response.body.contains("\"error\""),
        "body: {}",
        response.body
    );
    assert!(
        response.body.contains("prompt is too long"),
        "body: {}",
        response.body
    );
    assert!(response.body.contains("[DONE]"), "body: {}", response.body);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_stream_drop_cancels_generation_and_releases_busy() {
    let server = TestServer::start_loop("xy", false).await;
    let mut stream = TcpStream::connect(server.addr).await.expect("connect");
    let body = json!({
        "model": MODEL,
        "max_tokens": 9000,
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        server.addr,
        body.len(),
        body
    );
    stream
        .write_all(request.as_bytes())
        .await
        .expect("write request");
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let read = tokio::time::timeout_at(deadline, stream.read(&mut chunk))
            .await
            .expect("first streamed bytes")
            .expect("read");
        assert!(
            read > 0,
            "server closed before streaming started; received: {:?}",
            String::from_utf8_lossy(&buffer)
        );
        buffer.extend_from_slice(&chunk[..read]);
        if String::from_utf8_lossy(&buffer).contains("\"content\":\"xy") {
            break;
        }
    }

    // The client goes away mid-stream; the server body drop cancels the engine
    // turn, so the worker is released (busy false) and still serving.
    drop(stream);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let status = http_call(server.addr, "GET", "/v1/engine/status", None, "").await;
        assert_eq!(status.status, 200, "body: {}", status.body);
        let body = status.json();
        if body["busy"] == false && body["queued"] == 0 {
            assert_eq!(body["loaded"], true);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "engine stayed busy after client disconnect: {body}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // The engine still serves a normal request after the cancelled turn.
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
        })
        .to_string(),
    )
    .await;
    assert_eq!(chat.status, 200, "body: {}", chat.body);
    assert_eq!(chat.json()["choices"][0]["message"]["content"], "xyxy");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_anthropic_tools_json_and_streaming() {
    let tool_script =
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let server = TestServer::start(tool_script, 12, false).await;

    let request = json!({
        "model": MODEL,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "look it up"}],
        "tools": [{
            "name": "lookup",
            "description": "Look a value up",
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"]
            }
        }]
    });
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "anthropic tools body: {}",
        response.body
    );
    let body = response.json();
    assert_eq!(body["type"], "message");
    assert_eq!(body["stop_reason"], "tool_use");
    let blocks = body["content"].as_array().expect("content blocks");
    let tool = blocks
        .iter()
        .find(|block| block["type"] == "tool_use")
        .unwrap_or_else(|| panic!("missing tool_use block: {body}"));
    assert_eq!(tool["name"], "lookup");
    assert_eq!(tool["input"], json!({"q": "x"}));
    assert!(tool["id"].as_str().is_some_and(|id| !id.is_empty()));

    let mut stream_request = request.clone();
    stream_request["stream"] = json!(true);
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &stream_request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "anthropic tools stream: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    let start = events
        .iter()
        .find(|(name, data)| {
            name == "content_block_start" && data["content_block"]["type"] == "tool_use"
        })
        .unwrap_or_else(|| panic!("missing tool_use block start in {events:?}"));
    assert_eq!(start.1["content_block"]["name"], "lookup");
    let partial_chunks: Vec<&str> = events
        .iter()
        .filter(|(name, data)| {
            name == "content_block_delta" && data["delta"]["type"] == "input_json_delta"
        })
        .filter_map(|(_, data)| data["delta"]["partial_json"].as_str())
        .collect();
    assert!(
        partial_chunks.len() > 1,
        "expected incremental input_json_delta chunks: {partial_chunks:?}"
    );
    let partial: String = partial_chunks.concat();
    assert_eq!(
        serde_json::from_str::<Value>(&partial).expect("partial_json"),
        json!({"q": "x"})
    );
    assert!(
        !response.body.contains("<tool_call>") && !response.body.contains("</function>"),
        "tool markup leaked: {}",
        response.body
    );
    let message_delta = events
        .iter()
        .find(|(name, _)| name == "message_delta")
        .expect("message_delta");
    assert_eq!(message_delta.1["delta"]["stop_reason"], "tool_use");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_responses_tools_and_structured_output() {
    let tool_script =
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let server = TestServer::start(tool_script, 12, false).await;
    let request = json!({
        "model": MODEL,
        "input": "look it up",
        "max_output_tokens": 256,
        "tools": [{
            "type": "function",
            "name": "lookup",
            "description": "Look a value up",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"]
            }
        }]
    });
    let response = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "responses tools body: {}",
        response.body
    );
    let body = response.json();
    assert_eq!(body["status"], "completed");
    let call = body["output"]
        .as_array()
        .expect("output")
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap_or_else(|| panic!("missing function_call: {body}"));
    assert_eq!(call["name"], "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
        json!({"q": "x"})
    );
    assert!(call["call_id"].as_str().is_some_and(|id| !id.is_empty()));

    let mut stream_request = request.clone();
    stream_request["stream"] = json!(true);
    let response = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &stream_request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "responses tools stream: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert!(
        names.contains(&"response.output_item.added"),
        "names: {names:?}"
    );
    assert!(
        names.contains(&"response.function_call_arguments.delta"),
        "names: {names:?}"
    );
    assert!(
        names.contains(&"response.function_call_arguments.done"),
        "names: {names:?}"
    );
    let added = events
        .iter()
        .find(|(name, data)| {
            name == "response.output_item.added" && data["item"]["type"] == "function_call"
        })
        .unwrap_or_else(|| panic!("missing function_call added: {events:?}"));
    assert_eq!(added.1["item"]["name"], "lookup");
    let arguments_done = events
        .iter()
        .find(|(name, _)| name == "response.function_call_arguments.done")
        .expect("arguments done");
    let streamed_arguments: Vec<&str> = events
        .iter()
        .filter(|(name, _)| name == "response.function_call_arguments.delta")
        .filter_map(|(_, data)| data["delta"].as_str())
        .collect();
    assert!(
        streamed_arguments.len() > 1,
        "expected incremental argument deltas: {streamed_arguments:?}"
    );
    assert_eq!(
        streamed_arguments.concat(),
        arguments_done.1["arguments"].as_str().unwrap()
    );
    assert_eq!(
        serde_json::from_str::<Value>(arguments_done.1["arguments"].as_str().unwrap()).unwrap(),
        json!({"q": "x"})
    );
    let first_delta = names
        .iter()
        .position(|name| *name == "response.function_call_arguments.delta")
        .unwrap();
    let completed_position = names
        .iter()
        .position(|name| *name == "response.completed")
        .unwrap();
    assert!(first_delta < completed_position);
    assert!(
        !response.body.contains("<tool_call>") && !response.body.contains("</function>"),
        "tool markup leaked: {}",
        response.body
    );
    let completed = events
        .iter()
        .find(|(name, _)| name == "response.completed")
        .expect("response.completed");
    let items = completed.1["response"]["output"].as_array().unwrap();
    assert!(items.iter().any(|item| item["type"] == "function_call"));
    server.stop().await;

    // Responses structured output (text.format json_schema).
    let structured = TestServer::start(r#"{"answer":"ok"}"#, 6, false).await;
    let request = json!({
        "model": MODEL,
        "input": "answer",
        "max_output_tokens": 256,
        "text": {"format": {
            "type": "json_schema",
            "name": "answer",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": false
            }
        }}
    });
    let response = http_call(
        structured.addr,
        "POST",
        "/v1/responses",
        None,
        &request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "responses structured: {}",
        response.body
    );
    let body = response.json();
    assert_eq!(body["status"], "completed");
    let text = body["output"][0]["content"][0]["text"]
        .as_str()
        .expect("structured output text");
    assert_eq!(
        serde_json::from_str::<Value>(text).unwrap(),
        json!({"answer": "ok"})
    );

    let mut stream_request = request.clone();
    stream_request["stream"] = json!(true);
    let response = http_call(
        structured.addr,
        "POST",
        "/v1/responses",
        None,
        &stream_request.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "responses structured stream: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let completed = events
        .iter()
        .find(|(name, _)| name == "response.completed")
        .expect("structured response.completed");
    let text = completed.1["response"]["output"][0]["content"][0]["text"]
        .as_str()
        .expect("structured streamed text");
    assert_eq!(
        serde_json::from_str::<Value>(text).unwrap(),
        json!({"answer": "ok"})
    );
    structured.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_anthropic_responses_stream_errors_and_cancellation() {
    // Prompt-too-long errors on both dialects, JSON and SSE.
    let server = TestServer::start("World", 2, false).await;
    let huge = "a".repeat(2000);
    let anthropic = json!({
        "model": MODEL,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": huge}],
    });
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &anthropic.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 500,
        "anthropic error body: {}",
        response.body
    );
    let body = response.json();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "api_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));
    assert!(response.header("request-id").is_some());

    let mut anthropic_stream = anthropic.clone();
    anthropic_stream["stream"] = json!(true);
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &anthropic_stream.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "anthropic stream error: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let (_, error) = events
        .iter()
        .find(|(name, _)| name == "error")
        .unwrap_or_else(|| panic!("missing anthropic error event: {events:?}"));
    assert!(error["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));

    let responses = json!({
        "model": MODEL,
        "input": huge,
        "max_output_tokens": 8,
    });
    let response = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 500,
        "responses error body: {}",
        response.body
    );
    let body = response.json();
    assert_eq!(body["error"]["type"], "server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));

    let mut responses_stream = responses.clone();
    responses_stream["stream"] = json!(true);
    let response = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses_stream.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "responses stream error: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let (_, failed) = events
        .iter()
        .find(|(name, _)| name == "response.failed")
        .unwrap_or_else(|| panic!("missing response.failed: {events:?}"));
    assert!(failed["response"]["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));
    server.stop().await;

    // Client disconnect cancels long generations on both dialect routes.
    let server = TestServer::start_loop("xy", false).await;
    for (path, needle) in [
        ("/v1/messages", "\"text\":\"xy"),
        ("/v1/responses", "\"delta\":\"xy"),
    ] {
        let mut stream = TcpStream::connect(server.addr).await.expect("connect");
        let body = if path == "/v1/messages" {
            json!({
                "model": MODEL,
                "max_tokens": 9000,
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            })
        } else {
            json!({
                "model": MODEL,
                "max_output_tokens": 9000,
                "stream": true,
                "input": "hi",
            })
        }
        .to_string();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            server.addr,
            body.len(),
            body
        );
        stream.write_all(request.as_bytes()).await.expect("write");
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let read = tokio::time::timeout_at(deadline, stream.read(&mut chunk))
                .await
                .expect("first streamed bytes")
                .expect("read");
            assert!(read > 0, "server closed before streaming {path}");
            buffer.extend_from_slice(&chunk[..read]);
            if String::from_utf8_lossy(&buffer).contains(needle) {
                break;
            }
        }
        drop(stream);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let status = http_call(server.addr, "GET", "/v1/engine/status", None, "").await;
            assert_eq!(status.status, 200, "path {path}: {}", status.body);
            let body = status.json();
            if body["busy"] == false && body["queued"] == 0 {
                assert_eq!(body["loaded"], true);
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "engine stayed busy after {path} disconnect: {body}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
        })
        .to_string(),
    )
    .await;
    assert_eq!(chat.status, 200, "body: {}", chat.body);
    assert_eq!(chat.json()["choices"][0]["message"]["content"], "xyxy");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_web_api_routes_with_injected_provider_and_auth() {
    let fixture = Fixture::new("http", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let mut registry = ToolRegistry::new().with_handler(Box::new(|server, tool, arguments| {
        assert_eq!(server, "demo");
        assert_eq!(tool, "echo");
        Ok(json!(format!(
            "echo {}",
            arguments["q"].as_str().unwrap_or("")
        )))
    }));
    registry
        .register_server_tool(
            "demo",
            ToolDefinition::new(
                "echo",
                "Echo a value",
                json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            )
            .unwrap(),
        )
        .unwrap();
    let state = build_state(Arc::clone(&engine), true)
        .with_web_api(TestWebApi)
        .with_tool_registry(Arc::new(registry));
    let server = serve_test_state(fixture, engine, state).await;

    // Auth middleware protects all API routes (including the web UI routes).
    for (method, path, body) in [
        ("GET", "/config", ""),
        ("GET", "/settings", ""),
        ("GET", "/mcp", ""),
        ("GET", "/api/expert-heat", ""),
        ("GET", "/stats", ""),
        ("POST", "/v1/messages", "{}"),
        ("POST", "/v1/responses", "{}"),
        ("POST", "/v1/messages/count_tokens", "{}"),
    ] {
        let response = http_call(server.addr, method, path, None, body).await;
        assert_eq!(response.status, 401, "{method} {path}");
    }
    let count_tokens = http_call(
        server.addr,
        "POST",
        "/v1/messages/count_tokens",
        Some(API_KEY),
        r#"{"model":"unknown","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(count_tokens.status, 200, "body: {}", count_tokens.body);
    assert!(count_tokens.json()["input_tokens"].as_u64().unwrap() > 0);

    let config = http_call(server.addr, "GET", "/config", Some(API_KEY), "").await;
    assert_eq!(config.status, 200, "body: {}", config.body);
    let body = config.json();
    assert_eq!(body["file"], "run.json");
    assert_eq!(body["keys"][0]["key"], "temperature");
    assert_eq!(body["keys"][0]["value"], 0.6);

    let settings = http_call(server.addr, "GET", "/settings", Some(API_KEY), "").await;
    assert_eq!(settings.status, 200, "body: {}", settings.body);
    assert_eq!(
        settings.json(),
        json!({"shared": true, "defaults": {"temperature": 0.6}})
    );

    let mcp = http_call(server.addr, "GET", "/mcp", Some(API_KEY), "").await;
    assert_eq!(mcp.status, 200, "body: {}", mcp.body);
    let body = mcp.json();
    assert_eq!(body["tools"], 1);
    assert_eq!(body["servers"][0]["name"], "demo");
    assert_eq!(body["servers"][0]["tools"][0]["name"], "demo__echo");

    let call = http_call(
        server.addr,
        "POST",
        "/mcp/call",
        Some(API_KEY),
        r#"{"name":"demo__echo","arguments":{"q":"world"}}"#,
    )
    .await;
    assert_eq!(call.status, 200, "body: {}", call.body);
    let body = call.json();
    assert_eq!(body["content"], "echo world");
    assert_eq!(body["is_error"], false);

    let heat = http_call(server.addr, "GET", "/api/expert-heat", Some(API_KEY), "").await;
    assert_eq!(heat.status, 200, "body: {}", heat.body);
    let body = heat.json();
    assert_eq!(body["configured"], true);
    assert_eq!(body["layers"], 2);
    assert_eq!(body["experts"], 4);
    assert_eq!(body["ranked"], 3);
    assert_eq!(body["cache"]["percent"], 25.0);
    assert_eq!(body["cache"]["percent_text"], "25%");
    assert_eq!(body["cache"]["cache_mib"], 64.0);

    let stats = http_call(server.addr, "GET", "/stats", Some(API_KEY), "").await;
    assert_eq!(stats.status, 200, "body: {}", stats.body);
    let body = stats.json();
    assert_eq!(body["service"], "bitinf");
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["engine_attached"], true);
    assert_eq!(body["loaded"], true);
    assert_eq!(body["monitor"]["recent"].as_array().unwrap().len(), 1);
    assert_eq!(body["monitor"]["engine"]["experts"], 8.0);

    // The local model still serves both dialects behind the same key.
    for (path, body, needle) in [
        (
            "/v1/messages",
            json!({"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            "World",
        ),
        (
            "/v1/responses",
            json!({"model": MODEL, "input": "hi", "max_output_tokens": 64}).to_string(),
            "World",
        ),
    ] {
        let without_key = http_call(server.addr, "POST", path, None, &body).await;
        assert_eq!(without_key.status, 401, "{path}");
        let response = http_call(server.addr, "POST", path, Some(API_KEY), &body).await;
        assert_eq!(response.status, 200, "{path}: {}", response.body);
        assert!(response.body.contains(needle), "{path}: {}", response.body);
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_reasoning_blocks_across_dialects() {
    let server = TestServer::start_reasoning("ThinkWorld", 5, 1, false).await;

    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
        })
        .to_string(),
    )
    .await;
    assert_eq!(chat.status, 200, "chat reasoning body: {}", chat.body);
    let body = chat.json();
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "Think");
    assert_eq!(body["choices"][0]["message"]["content"], "World");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens"], 2);
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        1
    );

    let chat_stream = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_body(true),
    )
    .await;
    let (chunks, done) = openai_sse_chunks(&chat_stream.body);
    assert!(done);
    let reasoning: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(reasoning, "Think");
    assert_eq!(content, "World");

    let anthropic = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        anthropic.status, 200,
        "anthropic thinking body: {}",
        anthropic.body
    );
    let body = anthropic.json();
    let blocks = body["content"].as_array().expect("content blocks");
    let thinking = blocks
        .iter()
        .find(|block| block["type"] == "thinking")
        .unwrap_or_else(|| panic!("missing thinking block: {body}"));
    assert_eq!(thinking["thinking"], "Think");
    let text = blocks
        .iter()
        .find(|block| block["type"] == "text")
        .unwrap_or_else(|| panic!("missing text block: {body}"));
    assert_eq!(text["text"], "World");
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["usage"]["output_tokens"], 2);

    let anthropic_stream_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &anthropic_stream_req.to_string(),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "anthropic thinking stream: {}",
        response.body
    );
    let events = named_sse_events(&response.body);
    let thinking_delta: String = events
        .iter()
        .filter(|(name, data)| {
            name == "content_block_delta" && data["delta"]["type"] == "thinking_delta"
        })
        .filter_map(|(_, data)| data["delta"]["thinking"].as_str())
        .collect();
    assert_eq!(thinking_delta, "Think");
    let text_delta: String = events
        .iter()
        .filter(|(name, data)| {
            name == "content_block_delta" && data["delta"]["type"] == "text_delta"
        })
        .filter_map(|(_, data)| data["delta"]["text"].as_str())
        .collect();
    assert_eq!(text_delta, "World");
    let stop_reason = events
        .iter()
        .find(|(name, _)| name == "message_delta")
        .map(|(_, data)| data["delta"]["stop_reason"].clone())
        .unwrap();
    assert_eq!(stop_reason, "end_turn");

    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": 64,
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        responses.status, 200,
        "responses reasoning body: {}",
        responses.body
    );
    let body = responses.json();
    let items = body["output"].as_array().expect("output items");
    let reasoning_item = items
        .iter()
        .find(|item| item["type"] == "reasoning")
        .unwrap_or_else(|| panic!("missing reasoning item: {body}"));
    assert_eq!(reasoning_item["content"][0]["type"], "reasoning_text");
    assert_eq!(reasoning_item["content"][0]["text"], "Think");
    let message_item = items
        .iter()
        .find(|item| item["type"] == "message")
        .unwrap_or_else(|| panic!("missing message item: {body}"));
    assert_eq!(message_item["content"][0]["text"], "World");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["usage"]["output_tokens"], 2);
    assert_eq!(
        body["usage"]["output_tokens_details"]["reasoning_tokens"],
        1
    );

    let responses_stream = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": 64,
            "stream": true,
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        responses_stream.status, 200,
        "responses reasoning stream: {}",
        responses_stream.body
    );
    let events = named_sse_events(&responses_stream.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert!(
        names.contains(&"response.reasoning_text.delta"),
        "names: {names:?}"
    );
    assert!(
        names.contains(&"response.reasoning_text.done"),
        "names: {names:?}"
    );
    let reasoning_delta: String = events
        .iter()
        .filter(|(name, _)| name == "response.reasoning_text.delta")
        .filter_map(|(_, data)| data["delta"].as_str())
        .collect();
    assert_eq!(reasoning_delta, "Think");
    let completed = events
        .iter()
        .find(|(name, _)| name == "response.completed")
        .expect("response.completed");
    let output = completed.1["response"]["output"].as_array().unwrap();
    assert!(output.iter().any(|item| item["type"] == "reasoning"));
    assert!(output.iter().any(|item| item["type"] == "message"));

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_finish_reason_usage_parity_and_count_tokens() {
    let server = TestServer::start("World", 2, false).await;
    let chat_req = |max_tokens: u64| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": max_tokens,
        })
        .to_string()
    };
    let anthropic_req = |max_tokens: u64| {
        json!({
            "model": MODEL,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string()
    };
    let responses_req = |max_output: u64| {
        json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": max_output,
        })
        .to_string()
    };

    // Truncated turn: finish/usage parity across the three dialects.
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_req(1),
    )
    .await;
    assert_eq!(chat.status, 200, "chat body: {}", chat.body);
    let chat_body = chat.json();
    assert_eq!(chat_body["choices"][0]["message"]["content"], "Wo");
    assert_eq!(chat_body["choices"][0]["finish_reason"], "length");
    assert_eq!(chat_body["usage"]["completion_tokens"], 1);
    let prompt_tokens = chat_body["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt_tokens > 0);
    assert_eq!(chat_body["usage"]["total_tokens"], prompt_tokens + 1);

    let anthropic = http_call(server.addr, "POST", "/v1/messages", None, &anthropic_req(1)).await;
    assert_eq!(anthropic.status, 200, "anthropic body: {}", anthropic.body);
    let anthropic_body = anthropic.json();
    assert_eq!(anthropic_body["content"][0]["text"], "Wo");
    assert_eq!(anthropic_body["stop_reason"], "max_tokens");
    assert_eq!(anthropic_body["usage"]["output_tokens"], 1);
    let usage = &anthropic_body["usage"];
    let input_total = usage["input_tokens"].as_u64().unwrap()
        + usage["cache_creation_input_tokens"].as_u64().unwrap()
        + usage["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!(input_total, prompt_tokens);

    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses_req(1),
    )
    .await;
    assert_eq!(responses.status, 200, "responses body: {}", responses.body);
    let responses_body = responses.json();
    assert_eq!(responses_body["output"][0]["content"][0]["text"], "Wo");
    assert_eq!(responses_body["status"], "incomplete");
    assert_eq!(
        responses_body["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(responses_body["usage"]["output_tokens"], 1);
    assert_eq!(responses_body["usage"]["input_tokens"], prompt_tokens);
    assert_eq!(responses_body["usage"]["total_tokens"], prompt_tokens + 1);

    // Complete turn: stop/end_turn/completed plus the same token accounting.
    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_req(64),
    )
    .await;
    let chat_body = chat.json();
    assert_eq!(chat_body["choices"][0]["message"]["content"], "World");
    assert_eq!(chat_body["choices"][0]["finish_reason"], "stop");
    assert_eq!(chat_body["usage"]["completion_tokens"], 2);
    assert_eq!(chat_body["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(chat_body["usage"]["total_tokens"], prompt_tokens + 2);

    let anthropic = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &anthropic_req(64),
    )
    .await;
    let anthropic_body = anthropic.json();
    assert_eq!(anthropic_body["content"][0]["text"], "World");
    assert_eq!(anthropic_body["stop_reason"], "end_turn");
    assert_eq!(anthropic_body["usage"]["output_tokens"], 2);

    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses_req(64),
    )
    .await;
    let responses_body = responses.json();
    assert_eq!(responses_body["output"][0]["content"][0]["text"], "World");
    assert_eq!(responses_body["status"], "completed");
    assert_eq!(responses_body["usage"]["output_tokens"], 2);
    assert_eq!(responses_body["usage"]["input_tokens"], prompt_tokens);
    assert_eq!(responses_body["usage"]["total_tokens"], prompt_tokens + 2);

    // Anthropic count_tokens reports a non-zero estimate and scales with input.
    let count = http_call(
        server.addr,
        "POST",
        "/v1/messages/count_tokens",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string(),
    )
    .await;
    assert_eq!(count.status, 200, "count_tokens body: {}", count.body);
    let short_tokens = count.json()["input_tokens"].as_u64().unwrap();
    assert!(short_tokens > 0, "count_tokens must not be 0");

    let count_long = http_call(
        server.addr,
        "POST",
        "/v1/messages/count_tokens",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "a much longer message with many more words"}],
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        count_long.status, 200,
        "count_tokens long: {}",
        count_long.body
    );
    let long_tokens = count_long.json()["input_tokens"].as_u64().unwrap();
    assert!(
        long_tokens > short_tokens,
        "{long_tokens} <= {short_tokens}"
    );

    let count_tools = http_call(
        server.addr,
        "POST",
        "/v1/messages/count_tokens",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "name": "lookup",
                "description": "Look a value up",
                "input_schema": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }],
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        count_tools.status, 200,
        "count_tokens tools: {}",
        count_tools.body
    );
    let tool_tokens = count_tools.json()["input_tokens"].as_u64().unwrap();
    assert!(
        tool_tokens > short_tokens,
        "{tool_tokens} <= {short_tokens}"
    );

    for raw in ["{", r#"{"messages":[]}"#] {
        let response = http_call(server.addr, "POST", "/v1/messages/count_tokens", None, raw).await;
        assert_eq!(response.status, 400, "body {raw}: {}", response.body);
        assert_eq!(response.json()["type"], "error");
        assert_eq!(response.json()["error"]["type"], "invalid_request_error");
        assert!(response.header("request-id").is_some());
    }

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_structured_output_error_envelopes() {
    let server = TestServer::start("NotJson", 3, false).await;
    let chat_req = |stream: bool| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "answer"}],
            "max_tokens": 64,
            "stream": stream,
            "response_format": {"type": "json_object"},
        })
        .to_string()
    };
    let responses_req = |stream: bool| {
        json!({
            "model": MODEL,
            "input": "answer",
            "max_output_tokens": 64,
            "stream": stream,
            "text": {"format": {"type": "json_object"}},
        })
        .to_string()
    };

    let chat = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_req(false),
    )
    .await;
    assert_eq!(chat.status, 502, "chat structured error: {}", chat.body);
    let body = chat.json();
    assert_eq!(body["error"]["type"], "structured_output_failed");
    assert_eq!(body["error"]["code"], "structured_output_failed");
    assert!(body["error"]["message"].is_string());

    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses_req(false),
    )
    .await;
    assert_eq!(
        responses.status, 502,
        "responses structured error: {}",
        responses.body
    );
    let body = responses.json();
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "structured_output_failed");
    assert!(body["error"]["param"].is_null());
    assert!(body["error"]["message"].is_string());

    let chat_stream = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &chat_req(true),
    )
    .await;
    assert_eq!(
        chat_stream.status, 200,
        "chat stream error: {}",
        chat_stream.body
    );
    assert!(chat_stream.body.contains("structured_output_failed"));
    assert!(chat_stream.body.ends_with("data: [DONE]\n\n"));

    let responses_stream = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &responses_req(true),
    )
    .await;
    assert_eq!(
        responses_stream.status, 200,
        "responses stream error: {}",
        responses_stream.body
    );
    let events = named_sse_events(&responses_stream.body);
    let (_, failed) = events
        .iter()
        .find(|(name, _)| name == "response.failed")
        .unwrap_or_else(|| panic!("missing response.failed: {events:?}"));
    assert_eq!(
        failed["response"]["error"]["code"],
        "structured_output_failed"
    );
    server.stop().await;

    // Incomplete structured output (finish_reason=length) is an error too.
    let structured = TestServer::start(r#"{"answer":"ok"}"#, 6, false).await;
    let chat = http_call(
        structured.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "answer"}],
            "max_tokens": 1,
            "response_format": {"type": "json_object"},
        })
        .to_string(),
    )
    .await;
    assert_eq!(chat.status, 502, "incomplete chat: {}", chat.body);
    let body = chat.json();
    assert_eq!(body["error"]["code"], "structured_output_failed");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("incomplete"));

    let responses = http_call(
        structured.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "answer",
            "max_output_tokens": 1,
            "text": {"format": {"type": "json_object"}},
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        responses.status, 502,
        "incomplete responses: {}",
        responses.body
    );
    let body = responses.json();
    assert_eq!(body["error"]["code"], "structured_output_failed");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("incomplete"));
    structured.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_http_cors_options_and_head() {
    let fixture = Fixture::new("http", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let state = build_state(Arc::clone(&engine), true).with_cors_origins(["https://ui.example"]);
    let server = serve_test_state(fixture, engine, state).await;

    let preflight = http_call_extra(
        server.addr,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("Origin", "https://ui.example"),
            ("Access-Control-Request-Method", "POST"),
            ("Access-Control-Request-Headers", "content-type,x-api-key"),
        ],
        "",
    )
    .await;
    assert_eq!(preflight.status, 204, "body: {}", preflight.body);
    assert_eq!(
        preflight.header("access-control-allow-origin"),
        Some("https://ui.example")
    );
    assert_eq!(
        preflight.header("access-control-allow-methods"),
        Some("GET, POST, OPTIONS")
    );
    assert_eq!(
        preflight.header("access-control-allow-headers"),
        Some("content-type,x-api-key")
    );
    assert_eq!(preflight.header("access-control-max-age"), Some("600"));
    assert_eq!(preflight.header("vary"), Some("Origin"));

    let disallowed = http_call_extra(
        server.addr,
        "OPTIONS",
        "/v1/models",
        &[("Origin", "https://evil.example")],
        "",
    )
    .await;
    assert_eq!(disallowed.status, 204);
    assert!(disallowed.header("access-control-allow-origin").is_none());

    // OPTIONS is not behind the API key gate; an actual request still is.
    let options_without_key = http_call_extra(
        server.addr,
        "OPTIONS",
        "/v1/messages",
        &[("Origin", "https://ui.example")],
        "",
    )
    .await;
    assert_eq!(options_without_key.status, 204);
    let unauthorized = http_call(server.addr, "POST", "/v1/messages", None, "{}").await;
    assert_eq!(unauthorized.status, 401);
    assert_eq!(
        unauthorized.header("access-control-allow-origin"),
        None,
        "no Origin header means no CORS headers even when configured"
    );

    let with_origin = http_call_extra(
        server.addr,
        "POST",
        "/v1/chat/completions",
        &[("x-api-key", API_KEY), ("Origin", "https://ui.example")],
        &chat_body(false),
    )
    .await;
    assert_eq!(with_origin.status, 200, "body: {}", with_origin.body);
    assert_eq!(
        with_origin.header("access-control-allow-origin"),
        Some("https://ui.example")
    );
    assert_eq!(with_origin.header("vary"), Some("Origin"));

    // Non-/v1 paths answer OPTIONS 204 without CORS headers.
    let non_api = http_call_extra(
        server.addr,
        "OPTIONS",
        "/health",
        &[("Origin", "https://ui.example")],
        "",
    )
    .await;
    assert_eq!(non_api.status, 204);
    assert!(non_api.header("access-control-allow-origin").is_none());

    // HEAD is served by axum's GET routes with an empty body.
    let head = http_call(server.addr, "HEAD", "/health", None, "").await;
    assert_eq!(head.status, 200);
    assert!(head.body.is_empty(), "HEAD body: {:?}", head.body);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_openai_streaming_tool_delta_matches_non_streaming() {
    let tool_script =
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let server = TestServer::start(tool_script, 12, false).await;
    let base = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "look it up"}],
        "max_tokens": 256,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look a value up",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }
        }]
    });
    let one_shot = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &base.to_string(),
    )
    .await;
    assert_eq!(one_shot.status, 200, "body: {}", one_shot.body);
    let one_shot_body = one_shot.json();
    assert_eq!(one_shot_body["choices"][0]["finish_reason"], "tool_calls");
    let expected_call = &one_shot_body["choices"][0]["message"]["tool_calls"][0];
    let expected_name = expected_call["function"]["name"].as_str().unwrap();
    let expected_arguments: Value =
        serde_json::from_str(expected_call["function"]["arguments"].as_str().unwrap()).unwrap();

    let mut stream_body = base.clone();
    stream_body["stream"] = json!(true);
    let streamed = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &stream_body.to_string(),
    )
    .await;
    assert_eq!(streamed.status, 200, "body: {}", streamed.body);
    let (chunks, done) = openai_sse_chunks(&streamed.body);
    assert!(done);
    let mut name = String::new();
    let mut arguments = String::new();
    let mut finish_reason = None;
    let mut tool_chunks = 0usize;
    for chunk in &chunks {
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            finish_reason = Some(reason.to_owned());
        }
        if let Some(calls) = chunk["choices"][0]["delta"]["tool_calls"].as_array() {
            tool_chunks += 1;
            for call in calls {
                if let Some(part) = call["function"]["name"].as_str() {
                    name.push_str(part);
                }
                if let Some(part) = call["function"]["arguments"].as_str() {
                    arguments.push_str(part);
                }
            }
        }
    }
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(name, expected_name);
    assert_eq!(
        serde_json::from_str::<Value>(&arguments).unwrap(),
        expected_arguments
    );
    // The streaming parser emits start, argument fragment and closing brace
    // as separate tool-call deltas; the assembled result matches non-streaming.
    assert!(
        tool_chunks > 1,
        "expected incremental tool deltas, got {tool_chunks}"
    );
    assert!(
        !streamed.body.contains("<tool_call>"),
        "tool tag leaked: {}",
        streamed.body
    );
    assert!(
        !streamed.body.contains("</function>"),
        "tool tag leaked: {}",
        streamed.body
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_streaming_tool_loop_executes_registry_for_all_dialects() {
    let tool_script =
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
    let first_fixture = Fixture::new("loop-first", tool_script, 12);
    let final_fixture = Fixture::new("loop-final", "Done", 2);
    let expected_completion =
        (first_fixture.chunk_ids.len() + final_fixture.chunk_ids.len()) as u64;
    let first_engine = Arc::new(TestEngine::start(&first_fixture));
    let second_engine = Arc::new(TestEngine::start(&final_fixture));

    let tool_calls = Arc::new(AtomicUsize::new(0));
    let handler_calls = Arc::clone(&tool_calls);
    let mut registry = ToolRegistry::new()
        .with_max_rounds(4)
        .with_handler(Box::new(move |server, tool, arguments| {
            assert_eq!(server, "");
            assert_eq!(tool, "lookup");
            assert_eq!(arguments["q"], "x");
            handler_calls.fetch_add(1, Ordering::SeqCst);
            Ok(json!("42"))
        }));
    registry
        .register(
            ToolDefinition::new(
                "lookup",
                "Look a value up",
                json!({
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }),
            )
            .unwrap(),
        )
        .unwrap();
    let registry = Arc::new(registry);

    let first_provider = Arc::clone(&first_engine);
    let second_provider = Arc::clone(&second_engine);
    let state = AppState::starting_now("bitinf", MODEL, env!("CARGO_PKG_VERSION"))
        .with_engine_stream(move |request, cancel| {
            if request
                .messages
                .iter()
                .any(|message| message.role == "tool")
            {
                second_provider.complete_stream(request, cancel)
            } else {
                first_provider.complete_stream(request, cancel)
            }
        })
        .with_lifecycle_controller(TestLifecycle::new(Arc::clone(&first_engine), MODEL))
        .with_tool_registry(Arc::clone(&registry));
    let server = serve_test_state(first_fixture, first_engine, state).await;

    // OpenAI Chat Completions SSE: tool call deltas then final answer.
    let openai = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "look it up"}],
            "max_tokens": 256,
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look a value up",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"]
                    }
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(openai.status, 200, "openai loop body: {}", openai.body);
    let (chunks, done) = openai_sse_chunks(&openai.body);
    assert!(done);
    let mut openai_content = String::new();
    let mut openai_arguments = String::new();
    let mut openai_name = String::new();
    let mut openai_finish = None;
    let mut openai_usage = None;
    for chunk in &chunks {
        if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
            openai_content.push_str(text);
        }
        if let Some(calls) = chunk["choices"][0]["delta"]["tool_calls"].as_array() {
            for call in calls {
                if let Some(name) = call["function"]["name"].as_str() {
                    openai_name.push_str(name);
                }
                if let Some(args) = call["function"]["arguments"].as_str() {
                    openai_arguments.push_str(args);
                }
            }
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            openai_finish = Some(reason.to_string());
        }
        if chunk.get("usage").is_some_and(Value::is_object) {
            openai_usage = Some(chunk["usage"].clone());
        }
    }
    assert_eq!(openai_name, "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(&openai_arguments).unwrap(),
        json!({"q": "x"})
    );
    assert_eq!(openai_content, "Done");
    assert_eq!(openai_finish.as_deref(), Some("stop"));
    let usage = openai_usage.expect("openai aggregate usage");
    assert_eq!(usage["completion_tokens"], expected_completion);
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + expected_completion
    );
    assert!(!openai.body.contains("<tool_call>"));

    // Anthropic Messages SSE.
    let anthropic = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 256,
            "stream": true,
            "messages": [{"role": "user", "content": "look it up"}],
            "tools": [{
                "name": "lookup",
                "description": "Look a value up",
                "input_schema": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        anthropic.status, 200,
        "anthropic loop body: {}",
        anthropic.body
    );
    let events = named_sse_events(&anthropic.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "message_start")
            .count(),
        1
    );
    assert_eq!(
        names.iter().filter(|name| **name == "message_stop").count(),
        1
    );
    let mut anthropic_text = String::new();
    let mut anthropic_partials = String::new();
    let mut anthropic_tool_name = None;
    let mut anthropic_stop = None;
    let mut anthropic_output_tokens = None;
    for (name, data) in &events {
        match name.as_str() {
            "content_block_start" if data["content_block"]["type"] == "tool_use" => {
                anthropic_tool_name = data["content_block"]["name"].as_str().map(str::to_owned);
            }
            "content_block_delta" => {
                if let Some(text) = data["delta"]["text"].as_str() {
                    anthropic_text.push_str(text);
                }
                if let Some(partial) = data["delta"]["partial_json"].as_str() {
                    anthropic_partials.push_str(partial);
                }
            }
            "message_delta" => {
                anthropic_stop = data["delta"]["stop_reason"].as_str().map(str::to_owned);
                anthropic_output_tokens = data["usage"]["output_tokens"].as_u64();
            }
            _ => {}
        }
    }
    assert_eq!(anthropic_tool_name.as_deref(), Some("lookup"));
    assert_eq!(
        serde_json::from_str::<Value>(&anthropic_partials).unwrap(),
        json!({"q": "x"})
    );
    assert_eq!(anthropic_text, "Done");
    assert_eq!(anthropic_stop.as_deref(), Some("end_turn"));
    assert_eq!(anthropic_output_tokens, Some(expected_completion));
    assert!(!anthropic.body.contains("<tool_call>"));

    // Responses SSE.
    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "look it up",
            "max_output_tokens": 256,
            "stream": true,
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look a value up",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(
        responses.status, 200,
        "responses loop body: {}",
        responses.body
    );
    let events = named_sse_events(&responses.body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "response.created")
            .count(),
        1
    );
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "response.completed")
            .count(),
        1
    );
    let mut responses_text = String::new();
    let mut responses_partials = String::new();
    let mut responses_tool_name = None;
    let mut responses_completed = None;
    for (name, data) in &events {
        match name.as_str() {
            "response.output_item.added" if data["item"]["type"] == "function_call" => {
                responses_tool_name = data["item"]["name"].as_str().map(str::to_owned);
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = data["delta"].as_str() {
                    responses_partials.push_str(delta);
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = data["delta"].as_str() {
                    responses_text.push_str(delta);
                }
            }
            "response.completed" => responses_completed = Some(data["response"].clone()),
            _ => {}
        }
    }
    assert_eq!(responses_tool_name.as_deref(), Some("lookup"));
    assert_eq!(
        serde_json::from_str::<Value>(&responses_partials).unwrap(),
        json!({"q": "x"})
    );
    assert_eq!(responses_text, "Done");
    let completed = responses_completed.expect("response.completed");
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["usage"]["output_tokens"], expected_completion);
    let output = completed["output"].as_array().unwrap();
    assert!(output.iter().any(|item| item["type"] == "function_call"));
    assert!(output
        .iter()
        .any(|item| item["type"] == "message" && item["content"][0]["text"] == "Done"));
    assert!(!responses.body.contains("<tool_call>"));

    assert_eq!(tool_calls.load(Ordering::SeqCst), 3);
    let _keep = (&final_fixture, &second_engine);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_models_status_metrics_report_injected_metadata() {
    let fixture = Fixture::new("metadata", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let metadata = ModelMetadata {
        context_length: Some(1024),
        max_context_length: Some(1024),
        max_output_tokens: Some(512),
        quantization: Some("f32".to_owned()),
        architecture: Some("llama".to_owned()),
        input_modalities: vec!["text".to_owned()],
        output_modalities: vec!["text".to_owned()],
        status: None,
        loaded: None,
        owned_by: Some("bitinf-local".to_owned()),
        created: Some(1_700_000_000),
        engine: Some("bitinf-local".to_owned()),
        aliases: vec!["tiny-alias".to_owned()],
    };
    let provider_metadata = metadata.clone();
    let state = build_state(Arc::clone(&engine), false)
        .with_model_metadata(move |id| (id == MODEL).then(|| provider_metadata.clone()));
    let server_started = state.started_at;
    let server = serve_test_state(fixture, engine, state).await;

    let models = http_call(server.addr, "GET", "/v1/models", None, "").await;
    assert_eq!(models.status, 200, "body: {}", models.body);
    let body = models.json();
    assert_eq!(body["object"], "list");
    let model = &body["data"][0];
    assert_eq!(model["id"], MODEL);
    assert_eq!(model["object"], "model");
    assert_eq!(model["created"], 1_700_000_000_u64);
    assert_eq!(model["owned_by"], "bitinf-local");
    assert_eq!(model["status"]["value"], "loaded");
    assert_eq!(model["loaded"], true);
    assert_eq!(model["max_model_len"], 1024);
    assert_eq!(model["context_length"], 1024);
    assert_eq!(model["max_context_length"], 1024);
    assert_eq!(model["limit"]["context"], 1024);
    assert_eq!(model["limit"]["output"], 512);
    assert_eq!(model["meta"]["n_ctx"], 1024);
    assert_eq!(model["meta"]["llamaswap"]["max_output_tokens"], 512);
    assert_eq!(model["architecture"]["input_modalities"], json!(["text"]));
    assert_eq!(model["architecture"]["output_modalities"], json!(["text"]));
    assert_eq!(model["architecture"]["name"], "llama");
    assert_eq!(model["architecture_name"], "llama");
    assert_eq!(model["quantization"], "f32");
    assert_eq!(model["aliases"], json!(["tiny-alias"]));
    assert_eq!(body["data"].as_array().unwrap().len(), 2);
    let alias = &body["data"][1];
    assert_eq!(alias["id"], "tiny-alias");
    assert_eq!(alias["alias_of"], MODEL);
    assert_eq!(alias["owned_by"], "bitinf-local");
    assert_eq!(alias["context_length"], 1024);
    assert_eq!(alias["status"]["value"], "loaded");

    let retrieved = http_call(server.addr, "GET", "/v1/models/unknown", None, "").await;
    assert_eq!(retrieved.status, 200, "body: {}", retrieved.body);
    assert_eq!(retrieved.json(), model.clone());
    let retrieved_alias = http_call(server.addr, "GET", "/v1/models/tiny-alias", None, "").await;
    assert_eq!(
        retrieved_alias.status, 200,
        "body: {}",
        retrieved_alias.body
    );
    assert_eq!(retrieved_alias.json(), alias.clone());

    let missing = http_call(server.addr, "GET", "/v1/models/missing", None, "").await;
    assert_eq!(missing.status, 404, "body: {}", missing.body);
    let error = missing.json();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["param"], "model");
    assert_eq!(error["error"]["code"], "model_not_found");

    let status = http_call(server.addr, "GET", "/v1/status", None, "").await;
    assert_eq!(status.status, 200, "body: {}", status.body);
    let body = status.json();
    assert_eq!(body["service"], "bitinf");
    assert_eq!(body["model"], MODEL);
    assert!(body["version"].is_string());
    assert_eq!(body["started"], server_started);
    assert!(body["uptime_s"].is_u64());
    assert_eq!(body["loaded"], true);
    assert_eq!(body["busy"], false);
    assert_eq!(body["queued"], 0);
    assert_eq!(body["engine"], "bitinf-local");
    assert_eq!(body["max_model_len"], 1024);
    assert_eq!(body["context_length"], 1024);
    assert_eq!(body["max_context_length"], 1024);
    assert_eq!(body["architecture"]["input_modalities"], json!(["text"]));
    assert_eq!(body["architecture"]["name"], "llama");
    assert_eq!(body["architecture_name"], "llama");
    assert_eq!(body["quantization"], "f32");

    let metrics = http_call(server.addr, "GET", "/metrics", None, "").await;
    assert_eq!(metrics.status, 200, "body: {}", metrics.body);
    assert_eq!(
        metrics.header("content-type"),
        Some("text/plain; version=0.0.4; charset=utf-8")
    );
    let version = env!("CARGO_PKG_VERSION");
    let labels = format!("service=\"bitinf\",model=\"unknown\",version=\"{version}\"");
    assert!(metrics
        .body
        .contains(&format!("bitinf_engine_loaded{{{labels}}} 1\n")));
    assert!(metrics
        .body
        .contains(&format!("bitinf_engine_busy{{{labels}}} 0\n")));
    assert!(metrics
        .body
        .contains(&format!("bitinf_engine_queued{{{labels}}} 0\n")));
    assert!(metrics
        .body
        .contains(&format!("bitinf_model_context_length{{{labels}}} 1024\n")));
    assert!(metrics.body.contains(&format!(
        "bitinf_model_max_context_length{{{labels}}} 1024\n"
    )));
    assert!(metrics.body.contains(&format!(
        "bitinf_engine_info{{{labels},engine=\"bitinf-local\"}} 1\n"
    )));
    assert!(metrics.body.contains(&format!(
        "bitinf_model_quantization_info{{{labels},quantization=\"f32\"}} 1\n"
    )));
    assert!(metrics.body.contains(&format!(
        "bitinf_model_architecture_info{{{labels},architecture=\"llama\"}} 1\n"
    )));

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_json_tool_call_streams_incrementally_all_dialects() {
    let script = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>";
    let server = TestServer::start(script, 16, false).await;
    let openai = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "look"}],
            "max_tokens": 256,
            "stream": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"]
                    }
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(openai.status, 200, "body: {}", openai.body);
    let (chunks, done) = openai_sse_chunks(&openai.body);
    assert!(done);
    let mut name = String::new();
    let mut arguments = String::new();
    let mut finish = None;
    for chunk in &chunks {
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            finish = Some(reason.to_string());
        }
        if let Some(calls) = chunk["choices"][0]["delta"]["tool_calls"].as_array() {
            for call in calls {
                if let Some(part) = call["function"]["name"].as_str() {
                    name.push_str(part);
                }
                if let Some(part) = call["function"]["arguments"].as_str() {
                    arguments.push_str(part);
                }
            }
        }
    }
    assert_eq!(name, "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(&arguments).unwrap(),
        json!({"q":"x"})
    );
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    assert!(!openai.body.contains("<tool_call>"));

    let anthropic = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 256,
            "stream": true,
            "messages": [{"role": "user", "content": "look"}],
            "tools": [{
                "name": "lookup",
                "description": "lookup",
                "input_schema": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(anthropic.status, 200, "body: {}", anthropic.body);
    let events = named_sse_events(&anthropic.body);
    let mut anthropic_name = None;
    let mut partials = String::new();
    let mut stop_reason = None;
    for (name, data) in &events {
        if name == "content_block_start" && data["content_block"]["type"] == "tool_use" {
            anthropic_name = data["content_block"]["name"].as_str().map(str::to_owned);
        }
        if name == "content_block_delta" && data["delta"]["type"] == "input_json_delta" {
            if let Some(part) = data["delta"]["partial_json"].as_str() {
                partials.push_str(part);
            }
        }
        if name == "message_delta" {
            stop_reason = data["delta"]["stop_reason"].as_str().map(str::to_owned);
        }
    }
    assert_eq!(anthropic_name.as_deref(), Some("lookup"));
    assert_eq!(
        serde_json::from_str::<Value>(&partials).unwrap(),
        json!({"q":"x"})
    );
    assert_eq!(stop_reason.as_deref(), Some("tool_use"));
    assert!(!anthropic.body.contains("<tool_call>"));

    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "look",
            "max_output_tokens": 256,
            "stream": true,
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }]
        })
        .to_string(),
    )
    .await;
    assert_eq!(responses.status, 200, "body: {}", responses.body);
    let events = named_sse_events(&responses.body);
    let mut responses_name = None;
    let mut deltas = String::new();
    let mut completed = None;
    for (name, data) in &events {
        if name == "response.output_item.added" && data["item"]["type"] == "function_call" {
            responses_name = data["item"]["name"].as_str().map(str::to_owned);
        }
        if name == "response.function_call_arguments.delta" {
            if let Some(delta) = data["delta"].as_str() {
                deltas.push_str(delta);
            }
        }
        if name == "response.completed" {
            completed = Some(data["response"].clone());
        }
    }
    assert_eq!(responses_name.as_deref(), Some("lookup"));
    assert_eq!(
        serde_json::from_str::<Value>(&deltas).unwrap(),
        json!({"q":"x"})
    );
    let completed = completed.expect("response.completed");
    assert!(completed["output"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["type"] == "function_call"));
    assert!(!responses.body.contains("<tool_call>"));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_count_tokens_uses_injected_tokenizer() {
    let fixture = Fixture::new("count-tokenizer", "World", 2);
    let tokenizer = Arc::new(Tokenizer::from_dir(&fixture.tokenizer_dir).expect("tokenizer"));
    let engine = Arc::new(TestEngine::start(&fixture));
    let state = build_state(Arc::clone(&engine), false).with_tokenizer(Arc::clone(&tokenizer));
    let server = serve_test_state(fixture, engine, state).await;
    let prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    let expected = tokenizer.encode(prompt, true).unwrap().len() as u64;
    let response = http_call(
        server.addr,
        "POST",
        "/v1/messages/count_tokens",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status, 200, "body: {}", response.body);
    assert_eq!(response.json()["input_tokens"], expected);
    assert!(expected > 0);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_openai_seed_logprobs_stop_and_request_headers() {
    let server = TestServer::start("World", 2, false).await;
    let response = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "seed": 42,
            "stop": "or"
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status, 200, "body: {}", response.body);
    let body = response.json();
    assert_eq!(body["choices"][0]["message"]["content"], "W");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(response.header("x-request-id"), body["id"].as_str());
    assert_eq!(response.header("x-session-id"), body["id"].as_str());
    assert!(
        server.engine.seen_seeds.lock().unwrap().contains(&Some(42)),
        "seed was not forwarded into EngineRequest: {:?}",
        server.engine.seen_seeds.lock().unwrap()
    );

    // Per-token logprobs are refused with a typed unsupported error because
    // the engine event stream cannot carry them.
    let logprobs = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "logprobs": true,
            "top_logprobs": 2
        })
        .to_string(),
    )
    .await;
    assert_eq!(logprobs.status, 400, "body: {}", logprobs.body);
    let error = logprobs.json();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["param"], "logprobs");
    assert_eq!(error["error"]["code"], "unsupported_parameter");

    // SSE stop string split across token chunks, with session headers.
    let response = http_call(
        server.addr,
        "POST",
        "/v1/chat/completions",
        None,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "stream": true,
            "stop": ["or"],
            "stream_options": {"include_usage": true}
        })
        .to_string(),
    )
    .await;
    assert_eq!(response.status, 200, "body: {}", response.body);
    let (chunks, done) = openai_sse_chunks(&response.body);
    assert!(done);
    let mut content = String::new();
    let mut finish = None;
    for chunk in &chunks {
        if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(text);
        }
        if let Some(reason) = chunk["choices"][0]["finish_reason"].as_str() {
            finish = Some(reason.to_string());
        }
    }
    assert_eq!(content, "W");
    assert_eq!(finish.as_deref(), Some("stop"));
    let request_id = response.header("x-request-id").expect("x-request-id");
    assert!(request_id.starts_with("chatcmpl-"), "id: {request_id}");
    assert_eq!(response.header("x-session-id"), Some(request_id));

    // Invalid seed / stop forms are 400 invalid_request_error.
    for (raw, needle) in [
        (
            json!({"model": MODEL, "messages": [{"role":"user","content":"hi"}], "seed": true}).to_string(),
            "seed",
        ),
        (
            json!({"model": MODEL, "messages": [{"role":"user","content":"hi"}], "seed": 1.5}).to_string(),
            "seed",
        ),
        (
            json!({"model": MODEL, "messages": [{"role":"user","content":"hi"}], "stop": 5}).to_string(),
            "stop",
        ),
        (
            json!({"model": MODEL, "messages": [{"role":"user","content":"hi"}], "stop": ["a","b","c","d","e"]}).to_string(),
            "stop",
        ),
    ] {
        let response = http_call(
            server.addr,
            "POST",
            "/v1/chat/completions",
            None,
            &raw,
        )
        .await;
        assert_eq!(response.status, 400, "raw {raw}: {}", response.body);
        let body = response.json();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains(needle));
        assert!(response.header("x-request-id").is_some());
        assert_eq!(
            response.header("x-request-id"),
            response.header("x-session-id")
        );
    }

    // Anthropic success carries request-id + x-request-id + x-session-id.
    let anthropic = http_call(
        server.addr,
        "POST",
        "/v1/messages",
        None,
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string(),
    )
    .await;
    assert_eq!(anthropic.status, 200, "body: {}", anthropic.body);
    let body = anthropic.json();
    let id = body["id"].as_str().unwrap();
    assert_eq!(anthropic.header("request-id"), Some(id));
    assert_eq!(anthropic.header("x-request-id"), Some(id));
    assert_eq!(anthropic.header("x-session-id"), Some(id));

    // Responses success carries x-request-id/x-session-id equal to resp id.
    let responses = http_call(
        server.addr,
        "POST",
        "/v1/responses",
        None,
        &json!({
            "model": MODEL,
            "input": "hi",
            "max_output_tokens": 64
        })
        .to_string(),
    )
    .await;
    assert_eq!(responses.status, 200, "body: {}", responses.body);
    let body = responses.json();
    let id = body["id"].as_str().unwrap();
    assert!(id.starts_with("resp_"));
    assert_eq!(responses.header("x-request-id"), Some(id));
    assert_eq!(responses.header("x-session-id"), Some(id));

    // Error responses still get correlated request/session headers.
    let error = http_call(server.addr, "POST", "/v1/chat/completions", None, "{").await;
    assert_eq!(error.status, 400);
    let request_id = error.header("x-request-id").expect("error x-request-id");
    assert!(request_id.starts_with("req_"), "id: {request_id}");
    assert_eq!(error.header("x-session-id"), Some(request_id));

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_legacy_routes_contracts() {
    let fixture = Fixture::new("legacy", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let metadata = ModelMetadata::local_serve(1024, "llama", Some("f32".to_owned()));
    let state = build_state(Arc::clone(&engine), true)
        .with_model_metadata_entry(MODEL, metadata)
        .with_web_api(TestWebApi);
    let server = serve_test_state(fixture, engine, state).await;

    // API routes stay behind auth middleware.
    for (method, path, body) in [
        ("GET", "/v1/telemetry", ""),
        ("GET", "/slots", ""),
        ("GET", "/props", ""),
        ("POST", "/v1/load", "{}"),
        ("POST", "/v1/vram", r#"{"reserve_mib":0}"#),
        ("POST", "/completion", r#"{"prompt":"hi","n_predict":2}"#),
        ("GET", "/metrics/prometheus", ""),
        ("POST", "/v1/v1/messages", "{}"),
    ] {
        let response = http_call(server.addr, method, path, None, body).await;
        assert_eq!(response.status, 401, "{method} {path}");
    }

    // Telemetry, props, slots, status with the local model + metadata/providers.
    let telemetry = http_call(server.addr, "GET", "/v1/telemetry", Some(API_KEY), "").await;
    assert_eq!(telemetry.status, 200, "body: {}", telemetry.body);
    let body = telemetry.json();
    assert_eq!(body["source"], "server-v1");
    assert_eq!(body["service"], "bitinf");
    assert_eq!(body["model"]["id"], MODEL);
    assert_eq!(body["loaded"], true);
    assert_eq!(body["work"]["slots"][0]["id"], 0);
    assert_eq!(body["work"]["slots"][0]["n_ctx"], 1024);
    assert_eq!(body["monitor"]["recent"].as_array().unwrap().len(), 1);
    assert_eq!(body["schema_version"], 1);
    assert_eq!(body["sampled_at"], 1_700_000_001.5);
    assert_eq!(body["rates"]["answer_tok_s"], 20.0);
    assert_eq!(body["rates"]["output_tokens_per_second"], 20.0);
    assert_eq!(body["devices"][0]["index"], 0);
    assert_eq!(body["devices"][0]["name"], "Fake GPU");
    assert_eq!(body["devices"][0]["mem_used"], 1.0);
    assert_eq!(body["devices"][0]["mem_total"], 8.0);
    assert_eq!(body["devices"][0]["util"], 50.0);
    assert_eq!(body["ram"]["used"], 4.0);
    assert_eq!(body["ram"]["total"], 8.0);
    assert_eq!(body["activity"]["state"], "Idle");
    assert_eq!(body["activity"]["state_raw"], "idle");
    assert_eq!(body["activity"]["active"], false);
    assert_eq!(body["activity"]["recent"], 1);
    assert_eq!(body["quality"]["request_correlation"], "reported");
    assert_eq!(body["quality"]["per_device"], "measured");
    assert_eq!(body["totals"]["requests"], 1.0);
    assert_eq!(body["totals"]["prompt_tokens"], 10.0);
    assert_eq!(body["totals"]["output_tokens"], 5.0);
    assert_eq!(body["totals"]["reused_tokens"], 2.0);
    assert_eq!(body["totals"]["since"], Value::Null);
    assert_eq!(body["model"]["context"], 1024);
    assert_eq!(body["model"]["vision"], false);
    assert_eq!(body["topology"]["mode"], Value::Null);
    assert_eq!(body["topology"]["stages"], json!([]));
    assert_eq!(body["work"]["slots_requested"], Value::Null);
    assert_eq!(body["work"]["slots_effective"], 1);
    assert_eq!(body["work"]["active"], 0);
    assert_eq!(body["work"]["occupied_slots"], 0);
    assert_eq!(body["work"]["queued"], 0);
    assert_eq!(body["work"]["requests"], json!([]));
    assert_eq!(body["recent"].as_array().unwrap().len(), 1);
    assert_eq!(body["recent"][0]["finish"], "Done");
    assert_eq!(body["recent"][0]["time"], 1_700_000_001.0);
    assert_eq!(body["recent"][0]["duration_s"], 0.25);
    assert_eq!(body["recent"][0]["prompt_tokens"], 10.0);
    assert_eq!(body["recent"][0]["reused"], 2.0);
    assert_eq!(body["recent"][0]["output_tokens"], 5.0);
    assert_eq!(body["recent"][0]["tps"], 20.0);
    assert_eq!(body["recent"][0]["prompt_ms"], Value::Null);
    assert_eq!(body["recent"][0]["decode_ms"], Value::Null);
    assert_eq!(body["recent"][0]["first_engine_token_s"], Value::Null);
    assert_eq!(body["quality"]["batch_window_source"], Value::Null);
    assert_eq!(body["quality"]["stage_in_flight"], "unavailable");
    assert_eq!(body["quality"]["stage_in_flight_source"], Value::Null);
    assert_eq!(body["activity"]["progress_done"], Value::Null);
    assert_eq!(body["activity"]["progress_total"], Value::Null);
    assert_eq!(body["activity"]["speed_note"], Value::Null);

    // GET /v1/vram without an explicit provider derives read-only figures
    // from the monitor GPU readings (1 GiB used of 8 GiB).
    let vram_query = http_call(server.addr, "GET", "/v1/vram?device=0", Some(API_KEY), "").await;
    assert_eq!(vram_query.status, 200, "body: {}", vram_query.body);
    let body = vram_query.json();
    assert_eq!(body["vram_free_mib"], 7168);
    assert_eq!(body["expert_slots"], 2);
    assert_eq!(body["expert_cache_mib"], 64);

    let props = http_call(
        server.addr,
        "GET",
        "/props?model=unknown",
        Some(API_KEY),
        "",
    )
    .await;
    assert_eq!(props.status, 200, "body: {}", props.body);
    let body = props.json();
    assert_eq!(body["default_generation_settings"]["n_ctx"], 1024);
    assert_eq!(
        body["default_generation_settings"]["params"]["n_predict"],
        -1
    );
    assert_eq!(body["total_slots"], 1);
    assert_eq!(body["model_alias"], MODEL);
    assert_eq!(body["modalities"]["vision"], false);
    assert_eq!(body["is_sleeping"], false);

    let props_missing = http_call(
        server.addr,
        "GET",
        "/props?model=missing",
        Some(API_KEY),
        "",
    )
    .await;
    assert_eq!(props_missing.status, 404);
    assert_eq!(props_missing.json()["error"]["code"], "model_not_found");

    let slots = http_call(server.addr, "GET", "/slots", Some(API_KEY), "").await;
    assert_eq!(slots.status, 200, "body: {}", slots.body);
    let body = slots.json();
    assert_eq!(body.as_array().unwrap().len(), 1);
    assert_eq!(body[0]["id"], 0);
    assert_eq!(body[0]["n_ctx"], 1024);
    assert_eq!(body[0]["is_processing"], false);
    assert_eq!(body[0]["n_prompt_tokens"], 0);

    let status = http_call(server.addr, "GET", "/status", Some(API_KEY), "").await;
    assert_eq!(status.status, 200, "body: {}", status.body);
    let body = status.json();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["loaded"], true);
    assert_eq!(body["busy"], false);
    assert_eq!(body["queued"], 0);
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["max_context"], 1024);
    assert_eq!(body["architecture"], "llama");
    assert_eq!(body["quantization"], "f32");

    // /v1/load is idempotent while loaded; legacy /v1/unload unloads.
    let load = http_call(server.addr, "POST", "/v1/load", Some(API_KEY), "{}").await;
    assert_eq!(load.status, 200, "body: {}", load.body);
    assert_eq!(load.json()["status"], "loaded");

    // Slot save/restore, VRAM, completion typed availability/validation.
    let slot_save = http_call(
        server.addr,
        "POST",
        "/slots/0?action=save",
        Some(API_KEY),
        r#"{"filename":"chat.bin"}"#,
    )
    .await;
    assert_eq!(slot_save.status, 501, "body: {}", slot_save.body);
    assert_eq!(
        slot_save.json()["error"]["code"],
        "slot_save_restore_unavailable"
    );
    for (path, raw, expected) in [
        ("/slots/1?action=save", r#"{"filename":"chat.bin"}"#, 400),
        ("/slots/0?action=bad", r#"{"filename":"chat.bin"}"#, 400),
        ("/slots/0?action=save", r#"{"filename":"../x"}"#, 400),
    ] {
        let response = http_call(server.addr, "POST", path, Some(API_KEY), raw).await;
        assert_eq!(response.status, expected, "{path} {raw}: {}", response.body);
        assert_eq!(response.json()["error"]["type"], "invalid_request_error");
    }

    let vram = http_call(
        server.addr,
        "POST",
        "/v1/vram",
        Some(API_KEY),
        r#"{"reserve_mib":512}"#,
    )
    .await;
    assert_eq!(vram.status, 400, "body: {}", vram.body);
    assert_eq!(vram.json()["error"]["type"], "invalid_request_error");
    for raw in [
        r#"{"reserve_mib":-1}"#,
        r#"{"reserve_mib":1.5}"#,
        r#"{"device":0}"#,
    ] {
        let response = http_call(server.addr, "POST", "/v1/vram", Some(API_KEY), raw).await;
        assert_eq!(response.status, 400, "raw {raw}: {}", response.body);
    }

    let completion = http_call(
        server.addr,
        "POST",
        "/completion",
        Some(API_KEY),
        r#"{"prompt":"hi\n","n_predict":16,"temperature":0,"seed":7}"#,
    )
    .await;
    assert_eq!(completion.status, 404, "body: {}", completion.body);
    assert!(completion.json()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("hy4-flash"));

    let streamed_completion = http_call(
        server.addr,
        "POST",
        "/completion",
        Some(API_KEY),
        r#"{"prompt":"hi","n_predict":2,"stream":true}"#,
    )
    .await;
    assert_eq!(streamed_completion.status, 404);
    assert_eq!(
        streamed_completion.json()["error"]["code"],
        "model_not_found"
    );
    assert!(streamed_completion.json()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("hy4-flash"));
    let bad_completion = http_call(
        server.addr,
        "POST",
        "/completion",
        Some(API_KEY),
        r#"{"prompt":"","n_predict":2}"#,
    )
    .await;
    assert_eq!(bad_completion.status, 400);

    // Prometheus legacy route; aliases for Anthropic messages/count_tokens.
    let prometheus = http_call(server.addr, "GET", "/metrics/prometheus", Some(API_KEY), "").await;
    assert_eq!(prometheus.status, 200, "body: {}", prometheus.body);
    assert_eq!(
        prometheus.header("content-type"),
        Some("text/plain; version=0.0.4; charset=utf-8")
    );
    assert!(prometheus.body.contains("bitinf_uptime_seconds"));

    let alias_messages = http_call(
        server.addr,
        "POST",
        "/v1/v1/messages",
        Some(API_KEY),
        &json!({"model":MODEL,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]})
            .to_string(),
    )
    .await;
    assert_eq!(alias_messages.status, 200, "body: {}", alias_messages.body);
    assert_eq!(alias_messages.json()["type"], "message");
    assert_eq!(alias_messages.json()["content"][0]["text"], "World");
    let alias_count = http_call(
        server.addr,
        "POST",
        "/v1/v1/messages/count_tokens",
        Some(API_KEY),
        &json!({"model":MODEL,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]})
            .to_string(),
    )
    .await;
    assert_eq!(alias_count.status, 200, "body: {}", alias_count.body);
    assert!(alias_count.json()["input_tokens"].as_u64().unwrap() > 0);

    // Image files are public like reference; enabled provider -> typed 501,
    // malformed/unknown name -> 404.
    let image_file = http_call(
        server.addr,
        "GET",
        "/v1/images/files/0123456789abcdef0123456789abcdef",
        None,
        "",
    )
    .await;
    assert_eq!(image_file.status, 501, "body: {}", image_file.body);
    assert_eq!(
        image_file.json()["error"]["code"],
        "image_files_unavailable"
    );
    let bad_image_file = http_call(server.addr, "GET", "/v1/images/files/nope", None, "").await;
    assert_eq!(bad_image_file.status, 404);

    let unload = http_call(server.addr, "POST", "/v1/unload", Some(API_KEY), "{}").await;
    assert_eq!(unload.status, 200, "body: {}", unload.body);
    assert_eq!(unload.json()["status"], "unloaded");
    let load_after = http_call(server.addr, "POST", "/v1/load", Some(API_KEY), "{}").await;
    assert_eq!(load_after.status, 409, "body: {}", load_after.body);
    assert_eq!(load_after.json()["error"]["type"], "model_busy");
    let slots_after = http_call(server.addr, "GET", "/slots", Some(API_KEY), "").await;
    assert_eq!(slots_after.status, 200);
    assert_eq!(slots_after.json(), json!([]));

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_legacy_completion_streams_and_honors_stop() {
    let fixture = Fixture::new("legacy-completion", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let mut state = build_state(Arc::clone(&engine), false);
    state.model = "hy4-flash".to_owned();
    let server = serve_test_state(fixture, engine, state).await;

    let completion = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":16,"temperature":0,"seed":7}"#,
    )
    .await;
    assert_eq!(completion.status, 200, "body: {}", completion.body);
    let body = completion.json();
    assert_eq!(body["content"], "World");
    assert_eq!(body["model"], "hy4-flash");
    assert_eq!(body["tokens_predicted"], 2);
    assert_eq!(body["tokens_evaluated"], 3);
    assert_eq!(body["stop_type"], "eos");

    let stopped = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":16,"stop":"or"}"#,
    )
    .await;
    assert_eq!(stopped.status, 200, "body: {}", stopped.body);
    assert_eq!(stopped.json()["content"], "W");
    assert_eq!(stopped.json()["stop_type"], "eos");

    let streamed = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":16,"stream":true}"#,
    )
    .await;
    assert_eq!(streamed.status, 200, "body: {}", streamed.body);
    assert_eq!(streamed.header("content-type"), Some("text/event-stream"));
    let (chunks, done) = openai_sse_chunks(&streamed.body);
    assert!(
        !done,
        "llama.cpp completion streams end with stop=true, not [DONE]"
    );
    assert!(chunks.len() >= 2, "chunks: {chunks:?}");
    let mut content = String::new();
    for chunk in &chunks[..chunks.len() - 1] {
        assert_eq!(chunk["stop"], false);
        content.push_str(chunk["content"].as_str().unwrap_or(""));
    }
    assert_eq!(content, "World");
    let last = chunks.last().unwrap();
    assert_eq!(last["stop"], true);
    assert_eq!(last["stop_type"], "eos");
    assert_eq!(last["content"], "");
    assert_eq!(last["tokens_predicted"], 2);
    assert_eq!(last["tokens_evaluated"], 3);
    assert_eq!(last["usage"]["prompt_tokens"], 3);
    assert_eq!(last["usage"]["completion_tokens"], 2);
    assert_eq!(last["usage"]["total_tokens"], 5);

    let streamed_stop = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":16,"stream":true,"stop":["or"]}"#,
    )
    .await;
    assert_eq!(streamed_stop.status, 200, "body: {}", streamed_stop.body);
    let (chunks, _) = openai_sse_chunks(&streamed_stop.body);
    let content: String = chunks
        .iter()
        .filter(|chunk| chunk["stop"] == false)
        .filter_map(|chunk| chunk["content"].as_str())
        .collect();
    assert_eq!(content, "W");
    assert_eq!(chunks.last().unwrap()["stop"], true);
    assert_eq!(chunks.last().unwrap()["stop_type"], "eos");

    let bad_stream = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":2,"stream":"yes"}"#,
    )
    .await;
    assert_eq!(bad_stream.status, 400);
    let bad_stop = http_call(
        server.addr,
        "POST",
        "/completion",
        None,
        r#"{"prompt":"hi\n","n_predict":2,"stop":5}"#,
    )
    .await;
    assert_eq!(bad_stop.status, 400);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_legacy_files_vram_and_slots_providers() {
    let fixture = Fixture::new("legacy-providers", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    static NEXT_PROVIDER_DIR: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "bitinf-legacy-providers-{}-{}",
        std::process::id(),
        NEXT_PROVIDER_DIR.fetch_add(1, Ordering::SeqCst)
    ));
    let image_dir = root.join("images");
    let slot_dir = root.join("slots");
    fs::create_dir_all(&image_dir).unwrap();
    fs::create_dir_all(&slot_dir).unwrap();
    let image_name = "0123456789abcdef0123456789abcdef.png";
    fs::write(image_dir.join(image_name), b"PNGDATA").unwrap();

    let fake_vram = FakeVramProvider::default();
    let state = build_state(Arc::clone(&engine), false)
        .with_model_metadata_entry(MODEL, ModelMetadata::local_serve(1024, "llama", None))
        .with_vram_provider(Arc::new(fake_vram.clone()))
        .with_image_files_dir(&image_dir)
        .with_slot_directory(&slot_dir);
    let server = serve_test_state(fixture, engine, state).await;

    // Image file provider: safe name, bytes, and reference headers.
    let image = http_call(
        server.addr,
        "GET",
        &format!("/v1/images/files/{image_name}"),
        None,
        "",
    )
    .await;
    assert_eq!(image.status, 200, "body: {}", image.body);
    assert_eq!(image.header("content-type"), Some("image/png"));
    assert_eq!(
        image.header("cache-control"),
        Some("private, max-age=86400")
    );
    assert_eq!(image.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(
        image.header("cross-origin-resource-policy"),
        Some("same-origin")
    );
    assert_eq!(image.body, "PNGDATA");
    for bad in [
        "/v1/images/files/0123456789abcdef0123456789abcdef",
        "/v1/images/files/0123456789ABCDEF0123456789ABCDEF.png",
        "/v1/images/files/0123456789abcdef0123456789abcdef.png.bak",
        "/v1/images/files/nope.png",
    ] {
        let response = http_call(server.addr, "GET", bad, None, "").await;
        assert_eq!(response.status, 404, "{bad}: {}", response.body);
        assert_eq!(response.json()["error"]["code"], "not_found");
    }

    // VRAM provider: query and control.
    let queried = http_call(server.addr, "GET", "/v1/vram?device=0", None, "").await;
    assert_eq!(queried.status, 200, "body: {}", queried.body);
    let body = queried.json();
    assert_eq!(body["reserve_mib"], 1024);
    assert_eq!(body["vram_free_mib"], 2048);
    assert_eq!(body["expert_slots"], 6);
    assert_eq!(body["expert_cache_mib"], 512);
    assert_eq!(body["per_device"]["0"]["mapped_mib"], 1024);
    assert_eq!(body["per_device"]["0"]["free_mib"], 2048);
    assert_eq!(fake_vram.queries.lock().unwrap().as_slice(), &[Some(0)]);

    let controlled = http_call(
        server.addr,
        "POST",
        "/v1/vram",
        None,
        r#"{"reserve_mib":512,"device":1}"#,
    )
    .await;
    assert_eq!(controlled.status, 200, "body: {}", controlled.body);
    let body = controlled.json();
    assert_eq!(body["reserve_mib"], 512);
    assert_eq!(body["vram_free_mib"], 3584);
    assert_eq!(
        *fake_vram.last_control.lock().unwrap(),
        Some((Some(512), Some(1)))
    );
    let reset = http_call(
        server.addr,
        "POST",
        "/v1/vram",
        None,
        r#"{"reserve_mib":null}"#,
    )
    .await;
    assert_eq!(reset.status, 200, "body: {}", reset.body);
    assert_eq!(reset.json()["vram_free_mib"], 3072);
    assert_eq!(*fake_vram.last_control.lock().unwrap(), Some((None, None)));
    assert_eq!(
        http_call(server.addr, "GET", "/v1/vram?device=bad", None, "")
            .await
            .status,
        400
    );
    assert_eq!(
        http_call(server.addr, "POST", "/v1/vram", None, r#"{"device":0}"#,)
            .await
            .status,
        400
    );

    // JSON-file slot provider: save/restore and typed not-found.
    let saved = http_call(
        server.addr,
        "POST",
        "/slots/0?action=save",
        None,
        r#"{"filename":"chat.json"}"#,
    )
    .await;
    assert_eq!(saved.status, 200, "body: {}", saved.body);
    let saved_body = saved.json();
    assert_eq!(saved_body["id_slot"], 0);
    assert_eq!(saved_body["filename"], "chat.json");
    assert_eq!(saved_body["n_saved"], 0);
    let n_written = saved_body["n_written"].as_u64().unwrap();
    assert!(n_written > 0);
    assert!(saved_body["timings"]["save_ms"].is_number());
    let saved_disk: Value =
        serde_json::from_slice(&fs::read(slot_dir.join("chat.json")).unwrap()).unwrap();
    assert_eq!(saved_disk["id_slot"], 0);
    assert_eq!(saved_disk["filename"], "chat.json");
    assert_eq!(saved_disk["model"], MODEL);
    assert!(saved_disk["status"]["context_length"].is_number());

    let restored = http_call(
        server.addr,
        "POST",
        "/slots/0?action=restore",
        None,
        r#"{"filename":"chat.json"}"#,
    )
    .await;
    assert_eq!(restored.status, 200, "body: {}", restored.body);
    let restored_body = restored.json();
    assert_eq!(restored_body["id_slot"], 0);
    assert_eq!(restored_body["filename"], "chat.json");
    assert_eq!(restored_body["n_restored"], 0);
    assert_eq!(restored_body["n_read"], n_written);
    assert!(restored_body["timings"]["restore_ms"].is_number());
    assert!(restored_body.get("snapshot").is_none());

    let missing = http_call(
        server.addr,
        "POST",
        "/slots/0?action=restore",
        None,
        r#"{"filename":"missing.json"}"#,
    )
    .await;
    assert_eq!(missing.status, 404, "body: {}", missing.body);
    assert_eq!(missing.json()["error"]["code"], "not_found");
    assert!(missing.json()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("no saved session"));

    let bad_slot = http_call(
        server.addr,
        "POST",
        "/slots/1?action=save",
        None,
        r#"{"filename":"chat.json"}"#,
    )
    .await;
    assert_eq!(bad_slot.status, 400);

    server.stop().await;
    let _ = fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_model_legacy_config_envelope_and_props_defaults() {
    let fixture = Fixture::new("legacy-config", "World", 2);
    let engine = Arc::new(TestEngine::start(&fixture));
    let state = build_state(Arc::clone(&engine), false)
        .with_model_metadata_entry(MODEL, ModelMetadata::local_serve(1024, "llama", None))
        .with_web_api(LegacyConfigProvider);
    let server = serve_test_state(fixture, engine, state).await;

    // Provider default config/update returns 503 runtime_config_unavailable;
    // the legacy /config wrapper maps it to reference's 404 envelope.
    let get_config = http_call(server.addr, "GET", "/config", None, "").await;
    assert_eq!(get_config.status, 404, "body: {}", get_config.body);
    assert_eq!(
        get_config.json(),
        json!({"error": {"message": "this server was started without a run config"}})
    );
    let post_config = http_call(
        server.addr,
        "POST",
        "/config",
        None,
        r#"{"set":{"temperature":0.5}}"#,
    )
    .await;
    assert_eq!(post_config.status, 404, "body: {}", post_config.body);
    assert_eq!(
        post_config.json()["error"]["message"],
        "this server was started without a run config"
    );
    let bad_config = http_call(server.addr, "POST", "/config", None, "{").await;
    assert_eq!(bad_config.status, 400);
    assert_eq!(bad_config.json()["error"]["type"], "invalid_request_error");
    let empty_config = http_call(server.addr, "POST", "/config", None, r#"{"set":{}}"#).await;
    assert_eq!(empty_config.status, 400);

    // /props carries the shared defaults and reference's template capability keys.
    let props = http_call(server.addr, "GET", "/props", None, "").await;
    assert_eq!(props.status, 200, "body: {}", props.body);
    let body = props.json();
    assert_eq!(body["default_generation_settings"]["n_ctx"], 1024);
    let params = &body["default_generation_settings"]["params"];
    assert_eq!(params["temperature"], 0.7);
    assert_eq!(params["top_p"], 0.9);
    assert_eq!(params["repeat_penalty"], 1.1);
    assert_eq!(params["repeat_last_n"], 64);
    assert_eq!(params["n_predict"], 128);
    assert_eq!(params["seed"], 7);
    assert!(body["chat_template"]
        .as_str()
        .unwrap()
        .contains("<|im_start|>"));
    assert_eq!(body["chat_template_caps"]["supports_tools"], true);
    assert_eq!(body["chat_template_caps"]["supports_tool_calls"], true);
    assert_eq!(body["chat_template_caps"]["supports_system_role"], true);
    assert_eq!(
        body["chat_template_caps"]["supports_parallel_tool_calls"],
        true
    );
    assert_eq!(
        body["chat_template_caps"]["supports_preserve_reasoning"],
        false
    );

    server.stop().await;
}
