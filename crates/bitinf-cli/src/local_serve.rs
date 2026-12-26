//! Local GGUF serving path for `bitinf serve --model PATH --tokenizer-dir DIR`.
//!
//! [`LocalEngine`] owns a worker thread holding a
//! [`bitinf_engine::model_inference::ModelInferenceEngine`] and a
//! [`LocalServeAssets`] pack (tokenizer, chat template and control-token
//! literal marks). Requests arrive as [`EngineRequest`]s; the worker renders
//! and tokenizes messages through `LocalServeAssets::render_and_encode_with`
//! (protecting control-token text in messages, applying family thinking/env
//! defaults and the Inkling generation opener), or uses `request.prompt` when
//! there are no messages. When no model template exists the embedded default
//! template is used with thinking disabled, preserving the old ChatML
//! fallback shape. Generation then samples with the requested
//! max-new/temperature, detokenizes incrementally and forwards [`EngineEvent`]s
//! (including cooperative cancellation through [`CancelFlag`]). The worker is
//! stopped by [`LocalEngine::shutdown`], which `LocalLifecycle` also uses for
//! `POST /v1/models/unload`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use bitinf_control::gguf::GgufFile;
use bitinf_control::tokenizer::Tokenizer;
use bitinf_engine::inference::CancelFlag;
use bitinf_engine::model_inference::{
    resolve_pack_directory, ModelFinishReason, ModelGenerateParams, ModelInferenceEngine,
    ModelInferenceError,
};
use bitinf_engine::sampler::SamplerConfig;
use bitinf_serve::engine_bridge::{EngineEvent, EngineRequest};
use bitinf_serve::engine_service::{CancellationToken, EngineServiceError, IncrementalDetokenizer};
use bitinf_serve::lifecycle_routes::{EngineStatus, LifecycleController, LifecycleError};
use bitinf_serve::server::streaming_bridge::EngineEventStream;
use bitinf_serve::template::{ChatTemplate, ChatTemplateFallback, LocalServeAssets, RenderOptions};
use serde_json::json;
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};

/// New-token cap used when the request does not set `max_tokens`/`max_new_tokens`.
const DEFAULT_MAX_NEW_TOKENS: usize = 512;

/// Snapshot of the local engine worker state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalEngineStatus {
    pub loaded: bool,
    pub busy: bool,
    pub queued: usize,
}

struct LocalShared {
    loaded: AtomicBool,
    busy: AtomicBool,
    queued: AtomicUsize,
}

#[allow(clippy::large_enum_variant)]
enum LocalJob {
    Generate {
        request: EngineRequest,
        cancel: Option<CancelFlag>,
        events: UnboundedSender<Result<EngineEvent, EngineServiceError>>,
        /// Dropped when the turn finishes so the cancellation watcher stops.
        done: Option<tokio::sync::oneshot::Sender<()>>,
    },
    Shutdown {
        reply: SyncSender<Result<(), String>>,
    },
}

/// Worker-thread-backed local inference engine.
pub struct LocalEngine {
    jobs: Mutex<Option<Sender<LocalJob>>>,
    join: Mutex<Option<JoinHandle<()>>>,
    shared: Arc<LocalShared>,
}

impl LocalEngine {
    /// Load the tokenizer and GGUF model on a worker thread.
    ///
    /// Startup errors are returned as readable strings; the worker thread is
    /// joined before returning the error.
    pub fn start(
        model_path: impl AsRef<Path>,
        tokenizer_dir: impl AsRef<Path>,
    ) -> Result<Self, String> {
        Self::start_with_pack(model_path, tokenizer_dir, None)
    }

    /// Load the tokenizer and model on a worker thread, using the pack-backed
    /// engine path when `pack` is given or auto-detected for the model path.
    ///
    /// `pack` is an explicit pack directory; `None` lets the engine detect a
    /// `packs/<lowercase-name>` directory near `model_path`.
    pub fn start_with_pack(
        model_path: impl AsRef<Path>,
        tokenizer_dir: impl AsRef<Path>,
        pack: Option<&Path>,
    ) -> Result<Self, String> {
        let model_path = model_path.as_ref().to_path_buf();
        let tokenizer_dir = tokenizer_dir.as_ref().to_path_buf();
        let pack = pack.map(Path::to_path_buf);
        let shared = Arc::new(LocalShared {
            loaded: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            queued: AtomicUsize::new(0),
        });
        let (jobs, receiver) = mpsc::channel();
        let (started, startup) = sync_channel(1);
        let worker_shared = Arc::clone(&shared);
        let join = std::thread::Builder::new()
            .name("bitinf-local-engine".to_string())
            .spawn(move || {
                worker_main(
                    model_path,
                    tokenizer_dir,
                    pack,
                    receiver,
                    started,
                    worker_shared,
                )
            })
            .map_err(|error| format!("could not spawn local engine worker thread: {error}"))?;
        match startup.recv() {
            Ok(Ok(())) => {
                shared.loaded.store(true, Ordering::SeqCst);
                Ok(Self {
                    jobs: Mutex::new(Some(jobs)),
                    join: Mutex::new(Some(join)),
                    shared,
                })
            }
            Ok(Err(message)) => {
                let _ = join.join();
                Err(message)
            }
            Err(_) => {
                let _ = join.join();
                Err("local engine worker exited before reporting startup".to_string())
            }
        }
    }

    /// Current loaded/busy/queued status.
    pub fn status(&self) -> LocalEngineStatus {
        LocalEngineStatus {
            loaded: self.shared.loaded.load(Ordering::SeqCst),
            busy: self.shared.busy.load(Ordering::SeqCst),
            queued: self.shared.queued.load(Ordering::SeqCst),
        }
    }

    /// Stop the worker, dropping the loaded model and joining the thread.
    ///
    /// Idempotent: calling it after the worker already stopped is `Ok(())`.
    pub fn shutdown(&self) -> Result<(), String> {
        let sender = self
            .jobs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let mut result = Ok(());
        if let Some(sender) = sender {
            let (reply, response) = sync_channel(1);
            match sender.send(LocalJob::Shutdown { reply }) {
                Ok(()) => {
                    result = response.recv().unwrap_or_else(|_| {
                        Err("local engine worker exited before replying".to_string())
                    });
                }
                Err(_) => {
                    // The worker already stopped; nothing left to shut down.
                }
            }
        }
        let handle = self
            .join
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            if handle.join().is_err() && result.is_ok() {
                result = Err("local engine worker thread panicked".to_string());
            }
        }
        self.shared.loaded.store(false, Ordering::SeqCst);
        self.shared.busy.store(false, Ordering::SeqCst);
        result
    }

    /// Start one streaming generation turn for `request`.
    ///
    /// The returned stream yields `Token` events incrementally and ends with a
    /// `Done` event or an in-band `Error` event. Dropping the stream cancels
    /// the turn through its [`CancellationToken`] when a Tokio runtime is
    /// available to run the cancellation watcher.
    pub fn complete_stream(
        self: &Arc<Self>,
        request: EngineRequest,
        cancel: CancellationToken,
    ) -> EngineEventStream {
        let (events, receiver) = unbounded_channel();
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
        let job = LocalJob::Generate {
            request,
            cancel: Some(cancel_flag),
            events: events.clone(),
            done: Some(done_tx),
        };
        if let Err(error) = self.enqueue(job) {
            let _ = events.send(Ok(EngineEvent::Error {
                message: format!("local engine is not running: {error}"),
                code: None,
            }));
        }
        EngineEventStream::from_receiver(receiver, cancel)
    }

    fn enqueue(&self, job: LocalJob) -> Result<(), String> {
        let sender = self
            .jobs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let Some(sender) = sender else {
            return Err("local engine has been unloaded".to_string());
        };
        self.shared.queued.fetch_add(1, Ordering::SeqCst);
        match sender.send(job) {
            Ok(()) => Ok(()),
            Err(_) => {
                self.shared.queued.fetch_sub(1, Ordering::SeqCst);
                Err("local engine worker has stopped".to_string())
            }
        }
    }
}

impl Drop for LocalEngine {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

/// Lifecycle controller for the local engine: reports real loaded/busy/queued
/// state and stops the worker on `unload`.
pub struct LocalLifecycle {
    engine: Arc<LocalEngine>,
    model: String,
}

impl LocalLifecycle {
    pub fn new(engine: Arc<LocalEngine>, model: impl Into<String>) -> Self {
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
        let status = self.engine.status();
        EngineStatus {
            loaded: status.loaded,
            busy: status.busy,
            queued: u32::try_from(status.queued).unwrap_or(u32::MAX),
            model: Some(self.model.clone()),
            engine: Some("bitinf-local".to_string()),
        }
    }
}

impl LifecycleController for LocalLifecycle {
    fn status(&self) -> Result<EngineStatus, LifecycleError> {
        Ok(self.snapshot())
    }

    fn load(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        if self.engine.status().loaded {
            return Ok(self.snapshot());
        }
        Err(LifecycleError::conflict(
            "local engine was stopped by unload and cannot be started again in place; restart bitinf serve",
        ))
    }

    fn unload(&self, model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
        self.check_model(model)?;
        let status = self.engine.status();
        if !status.loaded {
            return Ok(self.snapshot());
        }
        if status.busy || status.queued > 0 {
            return Err(LifecycleError::conflict("a request is running or queued"));
        }
        self.engine.shutdown().map_err(|error| {
            LifecycleError::internal(format!("local engine could not unload: {error}"))
        })?;
        Ok(self.snapshot())
    }
}

fn worker_main(
    model_path: PathBuf,
    tokenizer_dir: PathBuf,
    pack: Option<PathBuf>,
    receiver: Receiver<LocalJob>,
    started: SyncSender<Result<(), String>>,
    shared: Arc<LocalShared>,
) {
    let mut assets = match LocalServeAssets::load(&tokenizer_dir) {
        Ok(assets) => assets,
        Err(error) => {
            let _ = started.send(Err(format!(
                "could not load tokenizer {}: {error}",
                tokenizer_dir.display()
            )));
            return;
        }
    };
    let tokenizer = Arc::clone(&assets.tokenizer);
    let resolved_pack = match resolve_pack_directory(&model_path, pack.as_deref()) {
        Ok(found) => found,
        Err(error) => {
            eprintln!("bitinf serve: pack detection failed: {error}");
            None
        }
    };
    eprintln!(
        "bitinf serve: loading model {} (pack={})",
        model_path.display(),
        resolved_pack
            .as_deref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "none".to_string())
    );
    let mut engine = match ModelInferenceEngine::load_with_pack(&model_path, pack.as_deref()) {
        Ok(engine) => {
            eprintln!("bitinf serve: model and pack loaded, engine ready");
            engine
        }
        Err(error) => {
            let _ = started.send(Err(format!(
                "could not load GGUF model {}: {error}",
                model_path.display()
            )));
            return;
        }
    };
    // Metadata reads are best-effort header parses; the model already loaded.
    let gguf = GgufFile::from_path(&model_path).ok();
    match load_chat_template(&tokenizer_dir, gguf.as_ref()) {
        Ok(Some(template)) => {
            assets.template = template;
            assets.uses_model_template = true;
        }
        Ok(None) => {}
        Err(message) => {
            let _ = started.send(Err(message));
            return;
        }
    }
    let assets = Arc::new(assets);
    let stop_token_ids = load_stop_token_ids(
        tokenizer.as_ref(),
        &tokenizer_dir,
        gguf.as_ref(),
        engine.vocab_size(),
    );
    if started.send(Ok(())).is_err() {
        return;
    }
    while let Ok(job) = receiver.recv() {
        match job {
            LocalJob::Generate {
                request,
                cancel,
                events,
                done,
            } => {
                shared.queued.fetch_sub(1, Ordering::SeqCst);
                shared.busy.store(true, Ordering::SeqCst);
                run_generation(
                    &mut engine,
                    assets.as_ref(),
                    &stop_token_ids,
                    &request,
                    cancel,
                    &events,
                );
                shared.busy.store(false, Ordering::SeqCst);
                drop(done);
            }
            LocalJob::Shutdown { reply } => {
                let _ = reply.send(Ok(()));
                break;
            }
        }
    }
    shared.busy.store(false, Ordering::SeqCst);
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    engine: &mut ModelInferenceEngine,
    assets: &LocalServeAssets,
    stop_token_ids: &[u32],
    request: &EngineRequest,
    cancel: Option<CancelFlag>,
    events: &UnboundedSender<Result<EngineEvent, EngineServiceError>>,
) {
    let mut emit = |event: EngineEvent| {
        let _ = events.send(Ok(event));
    };
    if let Err(error) = generate_local(engine, assets, stop_token_ids, request, cancel, &mut emit) {
        emit(EngineEvent::Error {
            message: format!("local engine failed: {error}"),
            code: None,
        });
    }
}

/// Render and tokenize `request`, run the model and emit bridge events.
fn generate_local<F: FnMut(EngineEvent)>(
    engine: &mut ModelInferenceEngine,
    assets: &LocalServeAssets,
    stop_token_ids: &[u32],
    request: &EngineRequest,
    cancel: Option<CancelFlag>,
    emit: &mut F,
) -> Result<(), String> {
    let (_prompt, prompt_ids) = render_request_with_assets(request, assets)?;
    if prompt_ids.is_empty() {
        return Err("prompt tokenized to zero tokens".to_string());
    }
    let context = engine.context_length();
    if prompt_ids.len() >= context {
        return Err(format!(
            "prompt is too long: {} tokens for a {}-token context",
            prompt_ids.len(),
            context
        ));
    }
    let remaining = context - prompt_ids.len();
    let max_new_tokens = match request.max_new_tokens {
        Some(limit) if limit < 0 => remaining,
        Some(limit) => (limit as usize).clamp(1, remaining),
        None => DEFAULT_MAX_NEW_TOKENS.min(remaining),
    };
    let params = ModelGenerateParams {
        max_new_tokens,
        stop_token_ids: stop_token_ids.to_vec(),
        stop_strings: Vec::new(),
        sampling: sampler_config_from_request(request),
        cancel: cancel.clone(),
        max_context_tokens: Some(context),
    };

    let mut detokenizer = IncrementalDetokenizer::new(Arc::clone(&assets.tokenizer));
    let mut emitted_bytes = 0usize;
    let cancel_for_callback = cancel.clone();
    let result = engine.generate_from_token_ids(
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
                emit(EngineEvent::Token {
                    text: delta.to_owned(),
                });
            }
            !cancel_for_callback
                .as_ref()
                .is_some_and(CancelFlag::is_cancelled)
        },
    );
    let output = result.map_err(|error| format!("generation failed: {error}"))?;
    // On non-stop-string finishes the engine flushes held-back text into
    // `output.text` without passing it to the callback, so forward that tail.
    if let Some(tail) = output.text.get(emitted_bytes..) {
        if !tail.is_empty() {
            emit(EngineEvent::Token {
                text: tail.to_owned(),
            });
        }
    }
    let finish = match output.finish_reason {
        ModelFinishReason::StopToken { .. } | ModelFinishReason::StopString { .. } => "stop",
        ModelFinishReason::MaxNew | ModelFinishReason::ContextLength => "length",
        ModelFinishReason::Cancelled => "cancel",
    };
    emit(EngineEvent::Done {
        finish: finish.to_string(),
        prompt_tokens: output.prompt_tokens as u64,
        completion_tokens: output.generated_tokens as u64,
        cached_tokens: 0,
        reasoning_tokens: 0,
    });
    Ok(())
}

/// Render and tokenize an engine request through the loaded
/// [`LocalServeAssets`]: literal tags are protected, control-token literals
/// stay plain text, family defaults/env and Inkling's generation opener are
/// applied. A request without messages uses its raw prompt.
fn render_request_with_assets(
    request: &EngineRequest,
    assets: &LocalServeAssets,
) -> Result<(String, Vec<u32>), String> {
    if request.messages.is_empty() {
        if request.prompt.is_empty() {
            return Err("request has no messages and an empty prompt".to_string());
        }
        let ids = assets
            .tokenizer
            .encode(&request.prompt, true)
            .map_err(|error| format!("prompt tokenization failed: {error}"))?;
        return Ok((request.prompt.clone(), ids));
    }
    let messages: Vec<serde_json::Value> = request
        .messages
        .iter()
        .map(|message| {
            let mut value = json!({"role": message.role, "content": message.content});
            if let Some(tool_call_id) = &message.tool_call_id {
                value["tool_call_id"] = json!(tool_call_id);
            }
            if let Some(tool_calls) = &message.tool_calls {
                value["tool_calls"] = tool_calls.clone();
            }
            if let Some(reasoning_content) = &message.reasoning_content {
                value["reasoning_content"] = json!(reasoning_content);
            }
            value
        })
        .collect();
    let mut openai = json!({"messages": messages});
    if let Some(tools) = &request.tools {
        openai["tools"] = tools.clone();
    }
    if let Some(kwargs) = &request.chat_template_kwargs {
        openai["chat_template_kwargs"] = kwargs.clone();
    }
    if let Some(effort) = &request.reasoning_effort {
        openai["reasoning_effort"] = effort.clone();
    }
    if let Some(reasoning) = &request.reasoning {
        openai["reasoning"] = reasoning.clone();
    }
    let options = local_render_options(request);
    assets
        .render_and_encode_with(&openai, Some(&options))
        .map_err(|error| format!("chat template rendering failed: {error}"))
}

/// Local serve render options: thinking is off by default even when the
/// tokenizer ships its own chat template. Request-level `chat_template_kwargs`,
/// `reasoning_effort` or `reasoning.effort` can explicitly turn it back on.
fn local_render_options(request: &EngineRequest) -> RenderOptions {
    let mut options = RenderOptions {
        enable_thinking: Some(false),
        ..RenderOptions::default()
    };
    let mut explicit_enable: Option<bool> = None;
    let mut effort: Option<String> = None;

    if let Some(kwargs) = request
        .chat_template_kwargs
        .as_ref()
        .and_then(serde_json::Value::as_object)
    {
        if let Some(value) = kwargs
            .get("enable_thinking")
            .and_then(serde_json::Value::as_bool)
        {
            explicit_enable = Some(value);
        }
        if let Some(value) = kwargs
            .get("reasoning_effort")
            .or_else(|| kwargs.get("thinking_mode"))
            .and_then(serde_json::Value::as_str)
        {
            effort = Some(value.to_string());
        }
        if let Some(value) = kwargs
            .get("preserve_thinking")
            .and_then(serde_json::Value::as_bool)
        {
            options.preserve_thinking = Some(value);
        }
    }
    if let Some(value) = &request.reasoning_effort {
        match value {
            serde_json::Value::Bool(enabled) => explicit_enable = Some(*enabled),
            serde_json::Value::String(text) if !text.trim().is_empty() => {
                effort = Some(text.clone());
            }
            _ => {}
        }
    }
    if let Some(reasoning) = request
        .reasoning
        .as_ref()
        .and_then(serde_json::Value::as_object)
    {
        match reasoning.get("effort") {
            Some(serde_json::Value::Bool(enabled)) => explicit_enable = Some(*enabled),
            Some(serde_json::Value::String(text)) if !text.trim().is_empty() => {
                effort = Some(text.clone());
            }
            _ => {}
        }
    }

    let effort_is_off = effort
        .as_deref()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "off" | "none" | "no_think" | "disabled"
            )
        })
        .unwrap_or(false);
    if explicit_enable.is_none() {
        explicit_enable = if effort.is_some() {
            Some(!effort_is_off)
        } else {
            Some(false)
        };
    }
    options.enable_thinking = explicit_enable;
    if explicit_enable == Some(false) || effort_is_off {
        options.reasoning_effort = None;
    } else {
        options.reasoning_effort = effort;
    }
    options
}

/// Prompt text: a model-specific chat template when one was loaded, else the
/// ChatML fallback, or `request.prompt` when the request carries no messages.
#[allow(dead_code)]
fn render_prompt(
    request: &EngineRequest,
    template: Option<&ChatTemplate>,
) -> Result<String, String> {
    if request.messages.is_empty() {
        if request.prompt.is_empty() {
            return Err("request has no messages and an empty prompt".to_string());
        }
        return Ok(request.prompt.clone());
    }
    let messages: Vec<serde_json::Value> = request
        .messages
        .iter()
        .map(|message| json!({"role": message.role, "content": message.content}))
        .collect();
    let options = local_render_options(request);
    match template {
        Some(template) => template
            .render(&messages, None, &options)
            .map_err(|error| format!("chat template rendering failed: {error}")),
        None => ChatTemplateFallback
            .render(&messages, None, &options)
            .map_err(|error| format!("chat template rendering failed: {error}")),
    }
}

/// Pick the chat template: tokenizer-dir `chat_template.jinja`, then
/// `tokenizer_config.json`'s `chat_template`, then GGUF
/// `tokenizer.chat_template`. `None` means no template is available and the
/// ChatML fallback applies.
fn load_chat_template(
    tokenizer_dir: &Path,
    gguf: Option<&GgufFile>,
) -> Result<Option<ChatTemplate>, String> {
    let mut source: Option<String> = None;
    if let Ok(text) = std::fs::read_to_string(tokenizer_dir.join("chat_template.jinja")) {
        if !text.trim().is_empty() {
            source = Some(text);
        }
    }
    if source.is_none() {
        if let Ok(text) = std::fs::read_to_string(tokenizer_dir.join("tokenizer_config.json")) {
            if let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(template) = config.get("chat_template").and_then(|v| v.as_str()) {
                    if !template.trim().is_empty() {
                        source = Some(template.to_string());
                    }
                }
            }
        }
    }
    if source.is_none() {
        if let Some(template) = gguf.and_then(GgufFile::chat_template) {
            if !template.trim().is_empty() {
                source = Some(template.to_string());
            }
        }
    }
    let Some(source) = source else {
        return Ok(None);
    };
    ChatTemplate::from_source(source)
        .map(Some)
        .map_err(|error| format!("could not load chat template: {error}"))
}

/// Stop token ids from GGUF `tokenizer.ggml.eos_token_id` /
/// `tokenizer.ggml.eot_token_id`, tokenizer `special_ids`, and
/// `tokenizer_config.json`'s `eos_token`, filtered to the model vocabulary.
fn load_stop_token_ids(
    tokenizer: &Tokenizer,
    tokenizer_dir: &Path,
    gguf: Option<&GgufFile>,
    vocab_size: usize,
) -> Vec<u32> {
    let mut ids = std::collections::BTreeSet::new();
    if let Some(gguf) = gguf {
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(id) = gguf.get_u64(key).and_then(|id| u32::try_from(id).ok()) {
                ids.insert(id);
            }
        }
    }
    for (key, id) in tokenizer.special_ids() {
        let lower = key.to_ascii_lowercase();
        if lower.contains("eos") || lower.contains("eot") {
            ids.insert(*id);
        }
    }
    if let Ok(text) = std::fs::read_to_string(tokenizer_dir.join("tokenizer_config.json")) {
        if let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(eos) = config.get("eos_token") {
                let content = eos
                    .as_str()
                    .or_else(|| eos.get("content").and_then(|v| v.as_str()));
                if let Some(content) = content {
                    if let Some(id) = tokenizer.token_id(content) {
                        ids.insert(id);
                    }
                }
            }
        }
    }
    ids.into_iter()
        .filter(|id| (*id as usize) < vocab_size)
        .collect()
}

/// Map the sampling fields carried by [`EngineRequest`] onto the local
/// sampler configuration. Out-of-range or non-finite values fall back to the
/// sampler defaults for that field.
fn sampler_config_from_request(request: &EngineRequest) -> SamplerConfig {
    let mut sampling = SamplerConfig::default();
    if let Some(temperature) = request.temperature {
        if temperature.is_finite() && temperature > 0.0 {
            sampling.temperature = temperature as f32;
        }
    }
    if let Some(top_p) = request.top_p {
        if top_p.is_finite() {
            sampling.top_p = top_p.clamp(f32::MIN_POSITIVE as f64, 1.0) as f32;
        }
    }
    if let Some(top_k) = request.top_k {
        if top_k > 0 {
            sampling.top_k = usize::try_from(top_k).unwrap_or(usize::MAX);
        }
    }
    if let Some(min_p) = request.min_p {
        if min_p.is_finite() {
            sampling.min_p = min_p.clamp(0.0, 1.0) as f32;
        }
    }
    if let Some(repetition_penalty) = request.repetition_penalty {
        if repetition_penalty.is_finite() && repetition_penalty > 0.0 {
            sampling.penalty_repeat = repetition_penalty as f32;
        }
    }
    if let Some(frequency_penalty) = request.frequency_penalty {
        if frequency_penalty.is_finite() {
            sampling.penalty_freq = frequency_penalty as f32;
        }
    }
    if let Some(presence_penalty) = request.presence_penalty {
        if presence_penalty.is_finite() {
            sampling.penalty_present = presence_penalty as f32;
        }
    }
    if let Some(seed) = request.seed {
        sampling.seed = seed;
    }
    sampling
}

#[cfg(test)]
pub(crate) mod test_fixture {
    //! Tiny synthetic GGUF + tokenizer fixture shared by local serve tests.
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

    /// GPT-2 byte-level tokens covering the ChatML fallback prompt characters
    /// (`<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
    /// Id 3 is `o`, the token the tiny model always predicts.
    pub(crate) const TINY_TOKENS: [&str; 22] = [
        "h", "e", "l", "o", "x", "?", "<", "|", "i", "m", "_", "s", "t", "a", "r", ">", "u", "n",
        "d", "Ċ", "k", "/",
    ];

    pub(crate) struct TinyModel {
        pub(crate) dir: PathBuf,
        pub(crate) gguf_path: PathBuf,
        pub(crate) tokenizer_dir: PathBuf,
    }

    impl TinyModel {
        pub(crate) fn new(tag: &str) -> Self {
            Self::build(tag, false, None, None, None)
        }

        /// Advancing model: prompt `hello` emits `x` (token 4), then the EOS
        /// token id 5 (`?`) from GGUF metadata stops generation.
        pub(crate) fn new_advancing(tag: &str) -> Self {
            Self::build(tag, true, Some(5), None, None)
        }

        pub(crate) fn new_with_jinja_template(tag: &str, template: &str) -> Self {
            Self::build(tag, false, None, Some(template), None)
        }

        pub(crate) fn new_with_gguf_template(tag: &str, template: &str) -> Self {
            Self::build(tag, false, None, None, Some(template))
        }

        fn build(
            tag: &str,
            advance: bool,
            eos_token_id: Option<u32>,
            jinja_template: Option<&str>,
            gguf_template: Option<&str>,
        ) -> Self {
            let unique = NEXT_FIXTURE.fetch_add(1, Ordering::SeqCst);
            let dir = std::env::temp_dir().join(format!(
                "bitinf-local-serve-{tag}-{}-{unique}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create fixture dir");
            let gguf_path = dir.join("tiny.gguf");
            fs::write(
                &gguf_path,
                tiny_gguf_bytes(advance, eos_token_id, gguf_template),
            )
            .expect("write tiny gguf");
            let tokenizer_dir = dir.join("tokenizer");
            fs::create_dir_all(&tokenizer_dir).expect("create tokenizer dir");
            let vocab: serde_json::Map<String, serde_json::Value> = TINY_TOKENS
                .iter()
                .enumerate()
                .map(|(id, token)| (token.to_string(), serde_json::json!(id)))
                .collect();
            fs::write(
                tokenizer_dir.join("vocab.json"),
                serde_json::to_string(&vocab).expect("serialize vocab"),
            )
            .expect("write vocab");
            fs::write(tokenizer_dir.join("merges.txt"), "").expect("write merges");
            fs::write(
                tokenizer_dir.join("token_type.json"),
                serde_json::to_string(&vec![0_i64; TINY_TOKENS.len()]).expect("serialize types"),
            )
            .expect("write token types");
            if let Some(template) = jinja_template {
                fs::write(tokenizer_dir.join("chat_template.jinja"), template)
                    .expect("write chat template");
            }
            Self {
                dir,
                gguf_path,
                tokenizer_dir,
            }
        }
    }

    impl Drop for TinyModel {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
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

    /// One-layer Llama GGUF with d_model 6, 2 heads, context 128 and a 22-token
    /// vocabulary. In the default layout every embedding row is
    /// `[1,0,0,0,0,0]` and the LM head only scores token id 3 (`o`), so greedy
    /// sampling always emits `o`. In the advancing layout the six one-hot
    /// embeddings make the LM head predict `(token + 1) mod 6`, so `hello`
    /// (last token 3) emits token 4 (`x`) next.
    fn tiny_gguf_bytes(
        advance: bool,
        eos_token_id: Option<u32>,
        template: Option<&str>,
    ) -> Vec<u8> {
        let vocab = TINY_TOKENS.len();
        let d_model = 6usize;
        let zeros = vec![0.0f32; d_model * d_model];
        let ones = vec![1.0f32; d_model];
        let mut embeddings = vec![0.0f32; vocab * d_model];
        let mut output = vec![0.0f32; vocab * d_model];
        if advance {
            for index in 0..d_model {
                embeddings[index * d_model + index] = 1.0;
                output[index * d_model + (index + d_model - 1) % d_model] = 1.0;
            }
        } else {
            for row in 0..vocab {
                embeddings[row * d_model] = 1.0;
            }
            output[3 * d_model] = 1.0;
        }
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "llama")
            .metadata_str("general.name", "tiny local serve fixture")
            .metadata_u32("llama.embedding_length", d_model as u32)
            .metadata_u32("llama.block_count", 1)
            .metadata_u32("llama.context_length", 128)
            .metadata_u32("llama.attention.head_count", 2)
            .metadata_u32("llama.attention.head_count_kv", 2)
            .metadata_u32("llama.attention.key_length", 3)
            .metadata_u32("llama.attention.value_length", 3)
            .metadata_u32("llama.rope.dimension_count", 2)
            .metadata_f32("llama.rope.freq_base", 10_000.0)
            .metadata_u32("llama.feed_forward_length", d_model as u32)
            .metadata_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_u32("llama.vocab_size", vocab as u32)
            .metadata_string_array("tokenizer.ggml.tokens", &TINY_TOKENS);
        if let Some(eos) = eos_token_id {
            builder = builder.metadata_u32("tokenizer.ggml.eos_token_id", eos);
        }
        if let Some(template) = template {
            builder = builder.metadata_str("tokenizer.chat_template", template);
        }
        builder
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
            .build()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use bitinf_serve::engine_bridge::EngineMessage;

    #[test]
    fn renders_chat_messages_with_chatml_fallback() {
        let request = EngineRequest {
            messages: vec![EngineMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            ..EngineRequest::default()
        };
        let rendered = render_prompt(&request, None).expect("render chat messages");
        assert_eq!(
            rendered,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn uses_request_prompt_when_no_messages() {
        let request = EngineRequest {
            prompt: "hello".to_string(),
            ..EngineRequest::default()
        };
        assert_eq!(render_prompt(&request, None).expect("prompt"), "hello");
        let empty = EngineRequest::default();
        assert!(render_prompt(&empty, None).is_err());
    }

    async fn collect(stream: &mut EngineEventStream) -> Vec<EngineEvent> {
        let mut events = Vec::new();
        while let Some(item) = stream.recv().await {
            events.push(item.expect("local engine event"));
        }
        events
    }

    fn token_text(events: &[EngineEvent]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                EngineEvent::Token { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn sampler_config_maps_request_fields() {
        let defaults = sampler_config_from_request(&EngineRequest::default());
        assert_eq!(defaults.temperature, 0.0);
        assert_eq!(defaults.top_p, 1.0);
        assert_eq!(defaults.top_k, 0);
        assert_eq!(defaults.min_p, 0.0);
        assert_eq!(defaults.penalty_repeat, 1.0);
        assert_eq!(defaults.penalty_freq, 0.0);
        assert_eq!(defaults.penalty_present, 0.0);
        assert_eq!(defaults.seed, 0);

        let request = EngineRequest {
            temperature: Some(0.7),
            top_p: Some(0.85),
            top_k: Some(40),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            frequency_penalty: Some(0.2),
            presence_penalty: Some(-0.1),
            seed: Some(42),
            ..EngineRequest::default()
        };
        let sampling = sampler_config_from_request(&request);
        assert_eq!(sampling.temperature, 0.7);
        assert_eq!(sampling.top_p, 0.85);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.min_p, 0.05);
        assert_eq!(sampling.penalty_repeat, 1.1);
        assert_eq!(sampling.penalty_freq, 0.2);
        assert_eq!(sampling.penalty_present, -0.1);
        assert_eq!(sampling.seed, 42);

        // Non-finite/non-positive values keep the sampler defaults.
        let odd = EngineRequest {
            temperature: Some(-1.0),
            top_p: Some(f64::NAN),
            top_k: Some(-3),
            min_p: Some(f64::INFINITY),
            repetition_penalty: Some(0.0),
            frequency_penalty: Some(f64::NAN),
            presence_penalty: Some(f64::NAN),
            seed: None,
            ..EngineRequest::default()
        };
        let sampling = sampler_config_from_request(&odd);
        assert_eq!(sampling.temperature, 0.0);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.top_k, 0);
        assert_eq!(sampling.min_p, 0.0);
        assert_eq!(sampling.penalty_repeat, 1.0);
        assert_eq!(sampling.penalty_freq, 0.0);
        assert_eq!(sampling.penalty_present, 0.0);
    }

    #[tokio::test]
    async fn stop_token_from_gguf_metadata_ends_generation() {
        let fixture = test_fixture::TinyModel::new_advancing("stop");
        let engine = Arc::new(
            LocalEngine::start(&fixture.gguf_path, &fixture.tokenizer_dir)
                .expect("start local engine"),
        );
        let request = EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        };
        let mut stream = engine.complete_stream(request, CancellationToken::new());
        let events = collect(&mut stream).await;
        // Token 4 (`x`) is emitted, then GGUF eos id 5 (`?`) stops without
        // being emitted or counted.
        assert_eq!(token_text(&events), "x");
        assert!(matches!(
            events.last(),
            Some(EngineEvent::Done {
                finish,
                prompt_tokens: 5,
                completion_tokens: 1,
                ..
            }) if finish == "stop"
        ));
        engine.shutdown().expect("shutdown");
    }

    #[tokio::test]
    async fn model_chat_template_from_tokenizer_dir_and_gguf_metadata_is_used() {
        // Renders `user\nhi\nassistant` (17 tokens) instead of the ChatML
        // fallback prompt (the template source's trailing newline is trimmed).
        let template =
            "{% for m in messages %}{{ m.role }}\n{{ m.content }}\n{% endfor %}assistant\n";
        for fixture in [
            test_fixture::TinyModel::new_with_jinja_template("jinja", template),
            test_fixture::TinyModel::new_with_gguf_template("gguf", template),
        ] {
            let engine = Arc::new(
                LocalEngine::start(&fixture.gguf_path, &fixture.tokenizer_dir)
                    .expect("start local engine"),
            );
            let request = EngineRequest {
                messages: vec![EngineMessage {
                    role: "user".to_string(),
                    content: "hi".to_string(),
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                }],
                max_new_tokens: Some(2),
                ..EngineRequest::default()
            };
            let mut stream = engine.complete_stream(request, CancellationToken::new());
            let events = collect(&mut stream).await;
            assert_eq!(token_text(&events), "oo");
            assert!(
                matches!(
                    events.last(),
                    Some(EngineEvent::Done {
                        prompt_tokens: 17,
                        completion_tokens: 2,
                        ..
                    })
                ),
                "expected the custom template to render 17 prompt tokens: {events:?}"
            );
            engine.shutdown().expect("shutdown");
        }
    }

    #[tokio::test]
    async fn local_engine_streams_tokens_from_tiny_gguf() {
        let fixture = test_fixture::TinyModel::new("stream");
        let engine = Arc::new(
            LocalEngine::start(&fixture.gguf_path, &fixture.tokenizer_dir)
                .expect("start local engine"),
        );
        assert!(engine.status().loaded);

        let request = EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(3),
            ..EngineRequest::default()
        };
        let mut stream = engine.complete_stream(request, CancellationToken::new());
        let events = collect(&mut stream).await;
        assert_eq!(token_text(&events), "ooo");
        assert!(matches!(
            events.last(),
            Some(EngineEvent::Done {
                finish,
                prompt_tokens: 5,
                completion_tokens: 3,
                ..
            }) if finish == "length"
        ));
        let status = engine.status();
        assert!(status.loaded);
        assert!(!status.busy);
        assert_eq!(status.queued, 0);

        engine.shutdown().expect("shutdown local engine");
        assert!(!engine.status().loaded);
        // Asking a stopped engine yields an in-band error event.
        let after = EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        };
        let mut stream = engine.complete_stream(after, CancellationToken::new());
        let events = collect(&mut stream).await;
        assert!(matches!(
            events.last(),
            Some(EngineEvent::Error { message, .. }) if message.contains("local engine is not running")
        ));
    }

    #[test]
    fn startup_errors_are_readable() {
        let fixture = test_fixture::TinyModel::new("errors");
        let missing_model = fixture.dir.join("missing.gguf");
        let error = LocalEngine::start(&missing_model, &fixture.tokenizer_dir)
            .err()
            .expect("missing model is an error");
        assert!(
            error.contains("could not load GGUF model") && error.contains("missing.gguf"),
            "unexpected error: {error}"
        );
        let missing_tokenizer = fixture.dir.join("missing-tokenizer");
        let error = LocalEngine::start(&fixture.gguf_path, &missing_tokenizer)
            .err()
            .expect("missing tokenizer is an error");
        assert!(
            error.contains("could not load tokenizer"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn local_lifecycle_reports_status_busy_and_unloads() {
        let fixture = test_fixture::TinyModel::new("lifecycle");
        let engine = Arc::new(
            LocalEngine::start(&fixture.gguf_path, &fixture.tokenizer_dir)
                .expect("start local engine"),
        );
        let lifecycle = LocalLifecycle::new(Arc::clone(&engine), "unknown");

        let status = lifecycle.status().expect("status");
        assert!(status.loaded);
        assert!(!status.busy);
        assert_eq!(status.queued, 0);
        assert_eq!(status.engine.as_deref(), Some("bitinf-local"));

        assert!(lifecycle.load(Some("other")).is_err());
        assert!(
            lifecycle
                .load(Some("unknown"))
                .expect("idempotent load")
                .loaded
        );
        let unloaded = lifecycle.unload(None).expect("unload stops worker");
        assert!(!unloaded.loaded);
        assert!(!engine.status().loaded);
        // Unload is idempotent; reload in place is a typed conflict.
        assert!(!lifecycle.unload(None).expect("second unload").loaded);
        assert!(lifecycle.load(None).is_err());
        assert!(engine.shutdown().is_ok());
    }

    #[test]
    fn local_serve_protects_control_token_literals_from_messages() {
        let fixture = test_fixture::TinyModel::new("control-literal");
        let vocab_path = fixture.tokenizer_dir.join("vocab.json");
        let mut vocab: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&vocab_path).unwrap()).unwrap();
        vocab
            .as_object_mut()
            .unwrap()
            .insert("hello".to_string(), json!(22));
        std::fs::write(&vocab_path, serde_json::to_vec(&vocab).unwrap()).unwrap();
        let mut types = vec![0_i64; 22];
        types.push(3_i64);
        std::fs::write(
            fixture.tokenizer_dir.join("token_type.json"),
            serde_json::to_vec(&types).unwrap(),
        )
        .unwrap();

        let assets = LocalServeAssets::load(&fixture.tokenizer_dir).unwrap();
        assert_eq!(assets.control_tokens, ["hello"]);
        assert!(!assets.uses_model_template);
        let request = EngineRequest {
            messages: vec![EngineMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            ..EngineRequest::default()
        };
        let (prompt, ids) = render_request_with_assets(&request, &assets).unwrap();
        assert!(prompt.contains("user\nhi<|im_end|>"));
        assert!(
            !ids.contains(&22),
            "quoted control literal stays plain text"
        );
        assert!(ids.windows(2).any(|pair| pair == [0, 8]), "{ids:?}");
        assert_eq!(assets.tokenizer.decode(&ids).unwrap(), prompt);
    }

    #[test]
    fn custom_gguf_template_is_used_through_local_assets() {
        let fixture = test_fixture::TinyModel::new_with_gguf_template(
            "gguf-assets",
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        let gguf = GgufFile::from_path(&fixture.gguf_path).unwrap();
        let mut assets = LocalServeAssets::load(&fixture.tokenizer_dir).unwrap();
        let template = load_chat_template(&fixture.tokenizer_dir, Some(&gguf))
            .unwrap()
            .expect("GGUF template");
        assets.template = template;
        assets.uses_model_template = true;
        let request = EngineRequest {
            messages: vec![EngineMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            ..EngineRequest::default()
        };
        let (prompt, ids) = render_request_with_assets(&request, &assets).unwrap();
        assert_eq!(prompt, "hi");
        assert_eq!(ids, [0, 8]);
    }

    #[test]
    fn model_template_defaults_thinking_off_and_request_can_enable_it() {
        let template = "{% if enable_thinking is defined and enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking is defined and enable_thinking %}</think>{% endif %}";
        let fixture =
            test_fixture::TinyModel::new_with_jinja_template("thinking-default", template);
        let assets = LocalServeAssets::load(&fixture.tokenizer_dir).unwrap();
        assert!(assets.uses_model_template);

        let request = EngineRequest {
            messages: vec![EngineMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            ..EngineRequest::default()
        };
        let (prompt, _) = render_request_with_assets(&request, &assets).unwrap();
        assert_eq!(prompt, "hi", "default must not emit thinking markup");

        let enabled = EngineRequest {
            chat_template_kwargs: Some(json!({"enable_thinking": true})),
            ..request.clone()
        };
        let (prompt, _) = render_request_with_assets(&enabled, &assets).unwrap();
        assert_eq!(prompt, "<think>hi</think>");

        let disabled = EngineRequest {
            chat_template_kwargs: Some(json!({"enable_thinking": false})),
            ..request.clone()
        };
        let (prompt, _) = render_request_with_assets(&disabled, &assets).unwrap();
        assert_eq!(prompt, "hi");

        let effort = EngineRequest {
            reasoning_effort: Some(json!("high")),
            ..request
        };
        let (prompt, _) = render_request_with_assets(&effort, &assets).unwrap();
        assert_eq!(prompt, "<think>hi</think>");
    }

    #[test]
    fn local_assets_apply_inkling_generation_opener_when_thinking_off() {
        let fixture = test_fixture::TinyModel::new_with_jinja_template(
            "inkling-opener",
            "<|content_invoke_tool_json|>{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        let assets = LocalServeAssets::load(&fixture.tokenizer_dir).unwrap();
        let messages = vec![json!({"role": "user", "content": "hi"})];
        let options = RenderOptions {
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let prompt = assets
            .template
            .render_for_generation(&messages, None, &options)
            .unwrap();
        assert_eq!(
            prompt,
            "<|content_invoke_tool_json|>hi<|message_model|><|content_text|>"
        );
    }

    #[test]
    fn stop_ids_merge_special_ids_and_tokenizer_config_eos() {
        let fixture = test_fixture::TinyModel::new("stop-ids");
        std::fs::write(
            fixture.tokenizer_dir.join("tokenizer.json"),
            r#"{"pre":"qwen35","special_ids":{"eos":4,"eot_token":5}}"#,
        )
        .unwrap();
        std::fs::write(
            fixture.tokenizer_dir.join("tokenizer_config.json"),
            r#"{"eos_token":{"content":"?"}}"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_dir(&fixture.tokenizer_dir).unwrap();
        let ids = load_stop_token_ids(&tokenizer, &fixture.tokenizer_dir, None, 22);
        assert_eq!(ids, [4, 5]);
    }

    #[test]
    fn whitespace_only_chat_template_falls_back_to_default_prompt() {
        let fixture = test_fixture::TinyModel::new_with_jinja_template("blank-template", "   \n");
        let assets = LocalServeAssets::load(&fixture.tokenizer_dir).unwrap();
        assert!(!assets.uses_model_template);
        let request = EngineRequest {
            messages: vec![EngineMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            ..EngineRequest::default()
        };
        let (prompt, ids) = render_request_with_assets(&request, &assets).unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(!ids.is_empty());
    }

    #[test]
    fn explicit_pack_directory_is_dispatched_before_gguf_loading() {
        let fixture = test_fixture::TinyModel::new("pack-dispatch");
        let pack = fixture.dir.join("custom-pack");
        fs::create_dir_all(&pack).expect("create fake pack");
        fs::write(pack.join("dense.bin"), b"not a real packed payload").expect("dense fixture");
        fs::write(pack.join("native_experts.txt"), b"not a real expert table")
            .expect("expert fixture");
        let error =
            LocalEngine::start_with_pack(&fixture.gguf_path, &fixture.tokenizer_dir, Some(&pack))
                .err()
                .expect("fake pack must not silently load as GGUF");
        assert!(
            error.contains("pack"),
            "expected a pack-related startup error, got: {error}"
        );
    }
}
